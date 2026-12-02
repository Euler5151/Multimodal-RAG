# -*- coding: utf-8 -*-
"""
多模态检索器

三路检索, 各走各的最佳路径, 最后合并:
┌─────────────────────────────────────────────────────────────┐
│  文字 chunk                                                    │
│  ├── BM25 + Vector 加权 HybridRetriever (和项目一一致)          │
│  ├── MultiQuery 多视角查询变体                                  │
│  └── LocalReranker 精排 → Top-3                              │
├─────────────────────────────────────────────────────────────┤
│  图片 / 视频                                                   │
│  ├── query 关键词检测是否有"图片/看看/视频"意图                 │
│  └── 相对 margin: 最佳媒体需明显近于最佳文本 → 取最接近的 1 个    │
└─────────────────────────────────────────────────────────────┘
"""

import os
import json
import pickle
from typing import List, Dict, Any, Optional, Set

import numpy as np
import faiss
from rank_bm25 import BM25Okapi

import jieba


def _tokenize_chinese(text: str) -> List[str]:
    return list(jieba.cut(text))


# ============================================================
# 加载已构建的知识库 (FAISS + metadata + text_chunks)
# ============================================================

class MultimodalKnowledgeBase:
    """从磁盘加载 index.faiss + metadata.json + text_chunks.pkl"""

    def __init__(self, load_dir: str):
        self.load_dir = os.path.abspath(load_dir)
        index_path = os.path.join(self.load_dir, "index.faiss")
        meta_path = os.path.join(self.load_dir, "metadata.json")
        chunks_path = os.path.join(self.load_dir, "text_chunks.pkl")

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"索引不存在: {index_path}, 请先运行 build")

        self.faiss_index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata: List[Dict[str, Any]] = json.load(f)

        self.text_metadata = [m for m in self.metadata if m["type"] == "text"]
        self.media_metadata = [m for m in self.metadata if m["type"] in ("image", "video")]

        # 文字 chunk 列表 (用于 BM25 构建)
        if os.path.exists(chunks_path):
            with open(chunks_path, "rb") as f:
                self.text_chunks: List[str] = pickle.load(f)
        else:
            self.text_chunks = [m["content"] for m in self.text_metadata]

        print(f"[MultimodalKB] 加载完成:")
        print(f"  向量库: {self.faiss_index.ntotal} 条, dim={self.faiss_index.d}")
        print(f"  文本: {len(self.text_metadata)}, 图片: {sum(1 for m in self.media_metadata if m['type']=='image')}, 视频: {sum(1 for m in self.media_metadata if m['type']=='video')}")


# ============================================================
# 文字侧: BM25 + Vector HybridRetriever (和项目一逻辑一致)
# ============================================================

class TextHybridRetriever:
    """
    BM25 + Vector 加权融合, 仅对 text 类型 chunk 生效

    为什么只对 text?
    - 图片/视频的 BM25 没法建 (没有可分词的内容)
    - 图文视频向量已在同一 FAISS index 里, 但 Hybrid 时只关心文字召回
    - 媒体走另一条路: L2 检索 + Media intent + 相对 margin 过滤
    """

    def __init__(self, text_chunks: List[str], embedding_func, alpha: float = 0.5):
        """
        参数:
            text_chunks: 所有 text 类型 chunk 的纯文本列表 (与 FAISS text 行顺序一一对应)
            embedding_func: 文本 embedding 函数, e.g. MultimodalEmbedder.encode_text
            alpha: BM25/Vector 融合权重, 0.0 纯 BM25, 1.0 纯 Vector
        """
        self.text_chunks = text_chunks
        self.embedding_func = embedding_func
        self.alpha = alpha

        # 建 BM25 索引
        tokenized = [_tokenize_chinese(c) for c in text_chunks]
        self.bm25 = BM25Okapi(tokenized)

        print(f"[TextHybrid] 初始化: chunks={len(text_chunks)}, alpha={alpha}")

    def search(self, query: str, faiss_index, text_indices_in_index: List[int], k: int = 10) -> List[Dict[str, Any]]:
        """
        混合检索

        参数:
            query: 查询
            faiss_index: 完整的 FAISS 索引 (包含所有模态)
            text_indices_in_index: text chunk 在完整 index 中的位置列表 (用于从完整结果里筛出文字)
            k: 召回数量

        返回:
            [{"content": str, "idx_in_full_index": int, "hybrid_score": float}, ...]
        """
        # BM25 (只在 text_chunks 上搜)
        bm25_tokens = _tokenize_chinese(query)
        bm25_scores = np.array(self.bm25.get_scores(bm25_tokens))
        if bm25_scores.max() > 0:
            bm25_norm = bm25_scores / bm25_scores.max()
        else:
            bm25_norm = bm25_scores

        # Vector (全索引搜, 但 text 行分数提取出来)
        query_vec = np.array([self.embedding_func(query)]).astype('float32')
        k_vec = min(faiss_index.ntotal, max(k * 5, 20))
        distances, indices = faiss_index.search(query_vec, k_vec)

        # 把 Vector 分数映射到 text_chunks 索引
        vector_scores_full = np.zeros(len(self.text_chunks))
        if len(distances) > 0:
            max_dist = distances[0].max() if distances[0].size > 0 else 1.0
            if max_dist > 0:
                for i, idx in enumerate(indices[0]):
                    if idx == -1:
                        continue
                    # idx 是在完整 FAISS 里的位置, 要找到它在 text_indices_in_index 里的映射
                    for ti, full_i in enumerate(text_indices_in_index):
                        if full_i == idx:
                            vector_scores_full[ti] = 1.0 - (distances[0][i] / max_dist)
                            break

        # 融合
        hybrid_scores = self.alpha * vector_scores_full + (1 - self.alpha) * bm25_norm
        top_indices = np.argsort(hybrid_scores)[::-1][:k]

        results = []
        for ti in top_indices:
            results.append({
                "content": self.text_chunks[ti],
                "idx_in_full_index": text_indices_in_index[ti],
                "hybrid_score": float(hybrid_scores[ti]),
            })
        return results


# ============================================================
# 媒体侧: Media intent 检测 + 相对 margin 过滤
# ============================================================

def detect_media_intent(query: str, image_keywords: List[str], video_keywords: List[str]) -> tuple:
    """检测 query 是否包含图片/视频意图, 返回 (want_image, want_video)"""
    q = query.lower()
    want_image = any(kw in q for kw in image_keywords)
    want_video = any(kw in q for kw in video_keywords)
    return want_image, want_video


def distance_to_similarity(distance: float) -> float:
    """L2 距离 → 余弦相似度 (向量已归一化: cos = 1 - d^2/2, 范围 [-1, 1])"""
    return 1 - distance ** 2 / 2


def search_media(
    query_vec: np.ndarray,
    faiss_index: faiss.IndexFlat,
    metadata: List[Dict[str, Any]],
    want_image: bool,
    want_video: bool,
    relative_margin: float = 0.05,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    媒体检索: 全 index 搜一遍, 找出图片 / 视频各自的最佳候选。

    使用相对 margin 判定是否返回:
        最佳媒体必须比最佳文本至少近 relative_margin, 即
        best_text_distance - best_media_distance >= relative_margin

    这样媒体只有在"明显比文本更贴近 query"时才会被带回, 不依赖固定 L2 阈值。

    返回:
        {"image": {...} or None, "video": {...} or None}
    """
    result: Dict[str, Optional[Dict[str, Any]]] = {"image": None, "video": None}

    if not want_image and not want_video:
        return result

    distances, indices = faiss_index.search(query_vec, faiss_index.ntotal)

    # 记录 text / image / video 各自最近的一个候选; FAISS 返回已按距离升序
    best: Dict[str, Optional[tuple]] = {"text": None, "image": None, "video": None}
    needed_types = {"text"}
    if want_image:
        needed_types.add("image")
    if want_video:
        needed_types.add("video")

    for idx, dist in zip(indices[0], distances[0]):
        if idx == -1:
            continue
        mtype = metadata[idx]["type"]
        if mtype in best and best[mtype] is None:
            best[mtype] = (float(dist), int(idx))

        if all(best[t] is not None for t in needed_types):
            break

    text_dist = best["text"][0] if best["text"] is not None else None

    for key, wanted in (("image", want_image), ("video", want_video)):
        if not wanted or best[key] is None:
            continue

        dist, idx = best[key]
        # 没有文本候选时 (纯媒体库), 不存在可比较的文本参照, 直接接受最佳媒体
        margin = None if text_dist is None else text_dist - dist
        if margin is None or margin >= relative_margin:
            result[key] = {
                **metadata[idx],
                "distance": dist,
                "similarity": distance_to_similarity(dist),
                "margin": margin,
                "text_distance": text_dist,
            }

    return result


# ============================================================
# Reranker (复用项目一的, 本地 bge-reranker-large)
# ============================================================

class LocalReranker:
    """本地 BAAI/bge-reranker-large 精排"""

    DEFAULT_REPO_ID = "BAAI/bge-reranker-large"
    LOCAL_CANDIDATES = [
        r"D:\M\models\BAAI\bge-reranker-large",
        r"D:\models\BAAI\bge-reranker-large",
        "./models/bge-reranker-large",
    ]

    def __init__(self, model_dir: str = None, top_k: int = 3):
        # 三级降级: 显式 → 本地常见路径 → HF repo id
        if not model_dir:
            for cand in self.LOCAL_CANDIDATES:
                if os.path.exists(cand):
                    model_dir = cand
                    print(f"[Reranker] 发现本地模型: {cand}")
                    break
        if not model_dir:
            model_dir = self.DEFAULT_REPO_ID

        self.top_k = top_k

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        print(f"[Reranker] 加载 {model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def rerank(self, query: str, docs: List[Dict[str, Any]], top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        if not docs:
            return []

        import torch
        pairs = [[query, d["content"]] for d in docs]
        with torch.no_grad():
            inputs = self.tokenizer(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            scores = self.model(**inputs).logits.squeeze(-1).cpu().tolist()
        if isinstance(scores, float):
            scores = [scores]

        scored = list(zip(docs, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        results = []
        for doc, score in scored:
            enriched = dict(doc)
            enriched["rerank_score"] = score
            results.append(enriched)

        if top_k is None:
            top_k = self.top_k
        return results[:top_k]


# ============================================================
# 多模态检索器统一入口
# ============================================================

class MultimodalRetriever:
    """
    整合文字侧 + 媒体侧 + Reranker 的完整检索流水线

    用法:
        retriever = MultimodalRetriever(kb, embedder, alpha=0.5)
        text_docs, media = retriever.search(query, final_k=3)
    """

    def __init__(
        self,
        kb: MultimodalKnowledgeBase,
        embedder,
        alpha: float = 0.5,
        reranker: Optional[LocalReranker] = None,
        image_keywords: List[str] = None,
        video_keywords: List[str] = None,
        relative_margin: float = 0.05,
    ):
        self.kb = kb
        self.embedder = embedder
        self.reranker = reranker
        self.relative_margin = relative_margin

        # 关键字词表
        self.image_keywords = image_keywords or ["图片", "海报", "照片", "看看", "长什么样", "图"]
        self.video_keywords = video_keywords or ["视频", "录像", "影片", "播放"]

        # 找出 text metadata 在完整 FAISS index 中的位置
        self.text_indices_in_full_index: List[int] = []
        for i, m in enumerate(kb.metadata):
            if m["type"] == "text":
                self.text_indices_in_full_index.append(i)

        # 构建文字侧 HybridRetriever
        self.text_hybrid = TextHybridRetriever(
            text_chunks=kb.text_chunks,
            embedding_func=embedder.encode_text,
            alpha=alpha,
        )

    def search(
        self,
        query: str,
        initial_k: int = 10,
        final_k: int = 3,
    ) -> Dict[str, Any]:
        """
        多模态完整检索

        返回:
            {
                "text_docs": [...],      # Rerank 后的文字 chunk 列表
                "media": {
                    "image": {...} or None,
                    "video": {...} or None,
                },
                "want_image": bool,
                "want_video": bool,
            }
        """
        print(f"\n[检索] query={query}")

        # ---- Query embedding ----
        query_vec = np.array([self.embedder.encode_text(query)]).astype('float32')

        # ---- Media intent ----
        want_image, want_video = detect_media_intent(query, self.image_keywords, self.video_keywords)
        print(f"  Media intent: want_image={want_image}, want_video={want_video}")

        # ---- 文字侧: Hybrid ----
        candidates = self.text_hybrid.search(
            query, self.kb.faiss_index, self.text_indices_in_full_index, k=initial_k
        )
        print(f"  Text Hybrid 粗召回: {len(candidates)} 个")

        # 补上 metadata (source, type 等)
        for c in candidates:
            full_idx = c["idx_in_full_index"]
            if 0 <= full_idx < len(self.kb.metadata):
                meta = self.kb.metadata[full_idx]
                c["source"] = meta.get("source", "未知")
                c["type"] = meta.get("type", "text")

        # Rerank
        if self.reranker and candidates:
            text_docs = self.reranker.rerank(query, candidates, top_k=final_k)
        else:
            text_docs = sorted(candidates, key=lambda d: d.get("hybrid_score", 0), reverse=True)[:final_k]

        print(f"  Rerank 后保留 {len(text_docs)} 个:")
        for d in text_docs:
            rs = d.get("rerank_score", d.get("hybrid_score", 0))
            print(f"    score={rs:.4f} | {d['content'][:50]}...")

        # ---- 媒体侧 ----
        media = search_media(
            query_vec, self.kb.faiss_index, self.kb.metadata,
            want_image, want_video, self.relative_margin,
        )
        for key in ("image", "video"):
            if media[key]:
                m = media[key]
                print(f"  [媒体] {key}: dist={m['distance']:.4f}, sim={m['similarity']:.4f}, margin={m['margin']}, content[:60]={m['content'][:60]}")

        return {
            "text_docs": text_docs,
            "media": media,
            "want_image": want_image,
            "want_video": want_video,
        }
