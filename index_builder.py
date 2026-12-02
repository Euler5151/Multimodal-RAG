# -*- coding: utf-8 -*-
"""
多模态知识库索引构建

来源: 3章/CASE-迪士尼RAG助手/4-disney_build_index.py 核心逻辑, 改成类结构.

三路入库:
1. DOCX 文档 - 解析段落 + 表格转 Markdown → 贪心切片 → 文本 embedding
2. 图片     - VL 生成中文 caption → caption 文本向量 与 图片向量 0.7/0.3 融合
3. 视频     - 多帧 embedding 取平均 → 与描述文本向量等权融合

持久化: FAISS index.faiss + metadata.json (每条含 type/source/content/path/url)
"""

import os
import json
import re
import glob
import numpy as np
import faiss
from typing import List, Dict, Any

from docx import Document as DocxDocument

from multimodal_embeddings import MultimodalEmbedder


# ============================================================
# DOCX 解析
# ============================================================

def parse_docx(file_path: str) -> str:
    """解析 DOCX 文件: 段落逐行 + 表格转 Markdown"""
    doc = DocxDocument(file_path)
    all_text = []

    for element in doc.element.body:
        if element.tag.endswith('p'):
            paragraph_text = ""
            for run in element.findall('.//w:t', {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}):
                paragraph_text += run.text if run.text else ""
            if paragraph_text.strip():
                all_text.append(paragraph_text.strip())

        elif element.tag.endswith('tbl'):
            table = [t for t in doc.tables if t._element is element][0]
            if table.rows:
                md_table = []
                header = [cell.text.strip() for cell in table.rows[0].cells]
                md_table.append("| " + " | ".join(header) + " |")
                md_table.append("|" + "---|" * len(header))
                for row in table.rows[1:]:
                    row_data = [cell.text.strip() for cell in row.cells]
                    md_table.append("| " + " | ".join(row_data) + " |")
                all_text.append("\n".join(md_table))

    return "\n".join(all_text)


# ============================================================
# 中文贪心切片 (和项目一 greedy 同源, 保持一致)
# ============================================================

def _split_long_paragraph(text: str, chunk_size: int) -> List[str]:
    sentences = [s for s in re.split(r'(?<=[。！？；!?;.])', text) if s.strip()]
    pieces, buf = [], ""
    for s in sentences:
        if len(buf) + len(s) <= chunk_size:
            buf += s
        else:
            if buf:
                pieces.append(buf)
            while len(s) > chunk_size:
                pieces.append(s[:chunk_size])
                s = s[chunk_size:]
            buf = s
    if buf:
        pieces.append(buf)
    return pieces


def greedy_split_text(text: str, chunk_size: int = 500, overlap: int = 50, min_chunk_len: int = 50) -> List[str]:
    """贪心合并 + overlap 携带完整尾部"""
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    units = []
    for p in paragraphs:
        if len(p) <= chunk_size:
            units.append(p)
        else:
            units.extend(_split_long_paragraph(p, chunk_size))

    def units_len(us: List[str]) -> int:
        return sum(len(u) for u in us) + max(len(us) - 1, 0)

    chunks, current = [], []
    for u in units:
        if units_len(current + [u]) <= chunk_size:
            current.append(u)
        elif units_len(current) < min_chunk_len:
            current.append(u)
        else:
            chunks.append("\n".join(current))
            carry = []
            for tail in reversed(current):
                if units_len([tail] + carry) <= overlap:
                    carry.insert(0, tail)
                else:
                    break
            current = carry + [u]
    if current:
        chunks.append("\n".join(current))
    return chunks


# ============================================================
# IndexBuilder: 统一入口
# ============================================================

class IndexBuilder:
    """
    多模态索引构建器

    用法:
        builder = IndexBuilder(kb_dir="data/knowledge_base", save_dir="data/vectors")
        builder.build()
    """

    def __init__(
        self,
        kb_dir: str = "data/knowledge_base",
        save_dir: str = "data/vectors",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        min_chunk_len: int = 50,
        video_knowledge: List[Dict[str, str]] = None,
    ):
        self.kb_dir = os.path.abspath(kb_dir)
        self.save_dir = os.path.abspath(save_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_len = min_chunk_len
        # 视频知识库: 默认只有一个测试视频, 可以在调用时覆盖
        self.video_knowledge = video_knowledge or [
            {
                "url": "https://dataset-1255932437.cos.ap-nanjing.myqcloud.com/mp4/car.mp4",
                "description": "汽车剐蹭视频",
            }
        ]

        self.embedder = MultimodalEmbedder()
        os.makedirs(self.save_dir, exist_ok=True)

    def build(self):
        """三路入库: DOCX → 图片 → 视频"""
        print(f"\n{'='*60}")
        print(f"多模态知识库构建")
        print(f"  知识目录: {self.kb_dir}")
        print(f"  输出目录: {self.save_dir}")
        print(f"  切分: chunk_size={self.chunk_size}, overlap={self.chunk_overlap}")
        print(f"{'='*60}")

        metadata_store: List[Dict[str, Any]] = []
        all_vectors: List[List[float]] = []
        doc_id = 0

        # ---------- 路 1: DOCX 文档 ----------
        print(f"\n[1/3] 处理 DOCX 文档...")
        for filename in sorted(os.listdir(self.kb_dir)):
            if filename.startswith('.') or os.path.isdir(os.path.join(self.kb_dir, filename)):
                continue
            if not filename.endswith(".docx"):
                continue

            file_path = os.path.join(self.kb_dir, filename)
            print(f"  DOCX: {filename}")

            full_text = parse_docx(file_path)
            chunks = greedy_split_text(full_text, self.chunk_size, self.chunk_overlap, self.min_chunk_len)
            print(f"    文本长度 {len(full_text)}, 切分为 {len(chunks)} 个 chunk")

            for chunk in chunks:
                vector = self.embedder.encode_text(chunk)
                metadata_store.append({
                    "id": doc_id,
                    "source": filename,
                    "type": "text",
                    "content": chunk,
                })
                all_vectors.append(vector)
                doc_id += 1

        # ---------- 路 2: 图片 ----------
        img_dir = os.path.join(self.kb_dir, "images")
        if os.path.isdir(img_dir):
            print(f"\n[2/3] 处理图片 (目录 {img_dir})...")
            for img_filename in sorted(os.listdir(img_dir)):
                if not img_filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
                    continue
                img_path = os.path.join(img_dir, img_filename)
                print(f"  图片: {img_filename}")

                vector, caption = self.embedder.encode_image(img_path, return_caption=True)

                metadata_store.append({
                    "id": doc_id,
                    "source": f"图片: {img_filename}",
                    "type": "image",
                    "path": img_path,
                    "content": f"[图片] {img_filename}：{caption}",
                })
                all_vectors.append(vector)
                doc_id += 1
        else:
            print(f"\n[2/3] 跳过图片 (目录不存在: {img_dir})")

        # ---------- 路 3: 视频 ----------
        if self.video_knowledge:
            print(f"\n[3/3] 处理视频 ({len(self.video_knowledge)} 条)...")
            for vinfo in self.video_knowledge:
                print(f"  视频: {vinfo['description']}")
                vector = self.embedder.encode_video(vinfo["url"], vinfo["description"])

                metadata_store.append({
                    "id": doc_id,
                    "source": f"视频: {vinfo['description']}",
                    "type": "video",
                    "url": vinfo["url"],
                    "description": vinfo["description"],
                    "content": f"[视频] {vinfo['description']}",
                })
                all_vectors.append(vector)
                doc_id += 1
        else:
            print(f"\n[3/3] 跳过视频 (未配置 video_knowledge)")

        # ---------- 持久化 ----------
        if all_vectors:
            vecs_arr = np.array(all_vectors).astype('float32')
            dim = vecs_arr.shape[1]

            index = faiss.IndexFlatL2(dim)
            index.add(vecs_arr)

            faiss.write_index(index, os.path.join(self.save_dir, "index.faiss"))
            with open(os.path.join(self.save_dir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(metadata_store, f, ensure_ascii=False, indent=2)

            # 额外保存 chunk_contents.pkl, 方便文字侧 Hybrid/BM25 构建
            import pickle
            text_chunks = [m["content"] for m in metadata_store if m["type"] == "text"]
            with open(os.path.join(self.save_dir, "text_chunks.pkl"), "wb") as f:
                pickle.dump(text_chunks, f)

            print(f"\n{'='*60}")
            print(f"索引构建完成!")
            print(f"  向量维度: {dim}")
            text_count = sum(1 for m in metadata_store if m["type"] == "text")
            img_count = sum(1 for m in metadata_store if m["type"] == "image")
            video_count = sum(1 for m in metadata_store if m["type"] == "video")
            print(f"  文本: {text_count}, 图片: {img_count}, 视频: {video_count}")
            print(f"  保存位置: {self.save_dir}")
        else:
            print("\n错误: 没有任何向量可以保存")


if __name__ == "__main__":
    import yaml
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    builder = IndexBuilder(
        kb_dir=cfg["paths"]["knowledge_base_dir"],
        save_dir=cfg["paths"]["vector_dir"],
        chunk_size=cfg["splitter"]["chunk_size"],
        chunk_overlap=cfg["splitter"]["chunk_overlap"],
        min_chunk_len=cfg["splitter"]["min_chunk_len"],
    )
    builder.build()
