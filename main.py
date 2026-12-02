# -*- coding: utf-8 -*-
"""
Multimodal-RAG 主入口

子命令:
    python main.py build            -- DOCX + 图片 + 视频 → FAISS 多模态索引
    python main.py query "问题文本"   -- 多模态问答 (文字走 Hybrid+Rerank, 媒体走 L2+关键词+相对 margin)
    python main.py chat             -- 交互式多轮

使用示例:
    python main.py build
    python main.py query "万圣节海报长什么样"
    python main.py query "门票多少钱"
"""

import os
import sys
import argparse
from typing import List

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="dashscope")


def _load_config():
    import yaml
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# Build
# ============================================================

def cmd_build(cfg):
    from index_builder import IndexBuilder

    kb_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["knowledge_base_dir"])
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["vector_dir"])
    chunk_cfg = cfg["splitter"]

    IndexBuilder(
        kb_dir=kb_dir,
        save_dir=save_dir,
        chunk_size=chunk_cfg["chunk_size"],
        chunk_overlap=chunk_cfg["chunk_overlap"],
        min_chunk_len=chunk_cfg["min_chunk_len"],
    ).build()


# ============================================================
# Query
# ============================================================

def _get_llm_completion(model: str = "qwen-plus"):
    """DashScope 文本生成调用"""
    import dashscope
    from http import HTTPStatus
    dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

    def completion(prompt: str) -> str:
        resp = dashscope.Generation.call(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            result_format='message', temperature=0,
        )
        if resp.status_code != HTTPStatus.OK:
            raise RuntimeError(f"LLM 调用失败: {resp.message}")
        return resp.output.choices[0].message.content

    return completion


def _build_query_retriever(cfg):
    """构建多模态检索器, 封装 Embedding / FAISS / Reranker 等查询组件"""
    from multimodal_embeddings import MultimodalEmbedder
    from multimodal_retriever import MultimodalKnowledgeBase, MultimodalRetriever, LocalReranker

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["vector_dir"])
    if not os.path.exists(os.path.join(save_dir, "index.faiss")):
        print(f"错误: 未找到索引 {save_dir}/index.faiss, 请先运行 python main.py build")
        return None

    # 组件
    embedder = MultimodalEmbedder(
        multimodal_model=cfg["embedding"]["multimodal_model"],
        vl_model=cfg["embedding"]["vl_model"],
        image_fusion_alpha=cfg["embedding"]["image_fusion_alpha"],
        video_fusion_alpha=cfg["embedding"]["video_fusion_alpha"],
    )

    kb = MultimodalKnowledgeBase(save_dir)

    reranker = None
    if cfg["reranker"].get("enabled", True):
        reranker = LocalReranker(
            model_dir=cfg["reranker"]["model_dir"],
            top_k=cfg["retriever"]["text"]["final_k"],
        )

    retriever = MultimodalRetriever(
        kb=kb,
        embedder=embedder,
        alpha=cfg["retriever"]["text"]["hybrid_alpha"],
        reranker=reranker,
        image_keywords=cfg["retriever"]["media"]["image_keywords"],
        video_keywords=cfg["retriever"]["media"]["video_keywords"],
        relative_margin=cfg["retriever"]["media"]["relative_margin"],
    )
    return retriever


def cmd_query(query_text: str, cfg, retriever=None):
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg["paths"]["vector_dir"])
    if not os.path.exists(os.path.join(save_dir, "index.faiss")):
        print(f"错误: 未找到索引 {save_dir}/index.faiss, 请先运行 python main.py build")
        return

    # 单次查询现场构建; 多轮对话传入已构建的检索器复用
    if retriever is None:
        retriever = _build_query_retriever(cfg)
        if retriever is None:
            return

    # 检索
    result = retriever.search(
        query_text,
        initial_k=cfg["retriever"]["text"]["initial_k"],
        final_k=cfg["retriever"]["text"]["final_k"],
    )

    # 构建 context
    context_parts = []
    for i, d in enumerate(result["text_docs"]):
        source = d.get("source", "未知")
        context_parts.append(f"资料 {i+1} (来源: {source})\n{d['content']}")

    # 媒体补充
    media_lines = []
    for key in ("image", "video"):
        m = result["media"][key]
        if m:
            media_lines.append(f"[{key}相关] {m.get('content', '')[:80]}")
            if "path" in m:
                media_lines.append(f"  path: {m['path']}")
            if "url" in m:
                media_lines.append(f"  url: {m['url']}")

    if media_lines:
        context_parts.append("[相关媒体资产]\n" + "\n".join(media_lines))

    context = "\n\n".join(context_parts)

    # LLM 生成
    llm = _get_llm_completion(cfg["llm"]["model"])
    qa_prompt = cfg["llm"]["qa_prompt"].format(context=context, query=query_text)
    answer = llm(qa_prompt)

    # 打印结果
    print(f"\n{'='*60}")
    print("【最终回答】")
    print(answer)

    print(f"\n【检索详情】")
    for d in result["text_docs"]:
        rs = d.get("rerank_score", d.get("hybrid_score", 0))
        print(f"  [text]  score={rs:.4f}  source={d.get('source','?')}  | {d['content'][:60]}...")
    for key in ("image", "video"):
        m = result["media"][key]
        if m:
            print(f"  [{key}]  dist={m['distance']:.4f}  {m.get('source','?')}  | {m['content'][:60]}")
    print(f"{'='*60}")

    return answer


def cmd_chat(args, cfg):
    """交互式多轮"""
    print("\n=== Multimodal-RAG 交互式对话 ===")
    print("输入问题回车, 输入 quit 退出\n")

    retriever = None

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见"); break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("再见"); break
        if user_input.lower() in ("clear", "清空"):
            print("已清空"); continue

        # 首次有效提问时构建, 后续轮次复用 Embedding / FAISS / Reranker
        if retriever is None:
            retriever = _build_query_retriever(cfg)
            if retriever is None:
                return

        cmd_query(user_input, cfg, retriever=retriever)


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Multimodal-RAG 多模态垂直助手")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="构建多模态索引")
    p_query = sub.add_parser("query", help="多模态问答")
    p_query.add_argument("question", nargs="?", help="问题")
    p_chat = sub.add_parser("chat", help="交互式多轮")

    args = parser.parse_args()
    cfg = _load_config()

    if args.command == "build":
        cmd_build(cfg)
    elif args.command == "query":
        if not args.question:
            print("错误: 需要问题")
            sys.exit(1)
        cmd_query(args.question, cfg)
    elif args.command == "chat":
        cmd_chat(args, cfg)


if __name__ == "__main__":
    main()
