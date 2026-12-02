# -*- coding: utf-8 -*-
"""媒体相对 margin 正反例评估，不调用文本生成模型。"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from main import _load_config
from multimodal_embeddings import MultimodalEmbedder
from multimodal_retriever import (
    MultimodalKnowledgeBase,
    detect_media_intent,
    search_media,
)


def load_cases(path):
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if line:
                case = json.loads(line)
                if set(case["expected"]) != {"image", "video"}:
                    raise ValueError(f"第 {line_no} 行 expected 必须同时声明 image 和 video")
                cases.append(case)
    return cases


def media_label(media):
    if media is None:
        return "None"
    return " | ".join(
        str(media.get(key, ""))
        for key in ("source", "path", "url")
        if media.get(key)
    )


def matches(media, expected):
    if expected is None:
        return media is None
    return media is not None and expected in media_label(media)


def evaluate(prepared, kb, margin):
    passed = 0
    positive_hits = 0
    positive_total = 0
    false_positives = 0
    details = []

    for item in prepared:
        case = item["case"]
        result = search_media(
            item["query_vec"],
            kb.faiss_index,
            kb.metadata,
            item["want_image"],
            item["want_video"],
            relative_margin=margin,
        )
        checks = {
            kind: matches(result[kind], case["expected"][kind])
            for kind in ("image", "video")
        }
        case_passed = all(checks.values())
        passed += int(case_passed)

        for kind in ("image", "video"):
            expected = case["expected"][kind]
            positive_total += int(expected is not None)
            positive_hits += int(expected is not None and checks[kind])
            false_positives += int(expected is None and result[kind] is not None)

        details.append({"case": case, "passed": case_passed, "result": result})

    return {
        "margin": margin,
        "passed": passed,
        "positive_hits": positive_hits,
        "positive_total": positive_total,
        "false_positives": false_positives,
        "details": details,
    }


def diagnostic_text(item):
    parts = []
    for kind, wanted in (("image", item["want_image"]), ("video", item["want_video"])):
        if not wanted:
            continue
        media = item["diagnostic"][kind]
        if media is None:
            parts.append(f"{kind}=无候选")
            continue
        margin = media["margin"]
        margin_text = "None" if margin is None else f"{margin:.4f}"
        parts.append(f"{kind}_margin={margin_text}, best={media_label(media)}")
    return "; ".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Multimodal-RAG 媒体相对 margin 正反例评估")
    parser.add_argument(
        "--qa",
        default=os.path.join(ROOT, "benchmarks", "media_eval.jsonl"),
        help="媒体标注集 JSONL",
    )
    parser.add_argument(
        "--margins",
        type=float,
        nargs="+",
        default=[-0.3, -0.2, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5],
        help="需要对比的 relative_margin 列表",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = _load_config()
    save_dir = os.path.join(ROOT, cfg["paths"]["vector_dir"])
    embedder = MultimodalEmbedder(
        multimodal_model=cfg["embedding"]["multimodal_model"],
        vl_model=cfg["embedding"]["vl_model"],
        image_fusion_alpha=cfg["embedding"]["image_fusion_alpha"],
        video_fusion_alpha=cfg["embedding"]["video_fusion_alpha"],
    )
    kb = MultimodalKnowledgeBase(save_dir)
    media_cfg = cfg["retriever"]["media"]
    default_margin = media_cfg["relative_margin"]
    cases = load_cases(args.qa)

    prepared = []
    for case in cases:
        query_vec = np.array([embedder.encode_text(case["query"])]).astype("float32")
        want_image, want_video = detect_media_intent(
            case["query"],
            media_cfg["image_keywords"],
            media_cfg["video_keywords"],
        )
        if not want_image and not want_video:
            raise ValueError(f"{case['id']} 未触发媒体意图，无法评估 margin")

        # 用极低阈值仅提取最佳候选和原始 margin，正式判定仍调用生产 search_media。
        diagnostic = search_media(
            query_vec,
            kb.faiss_index,
            kb.metadata,
            want_image,
            want_video,
            relative_margin=-1e9,
        )
        prepared.append({
            "case": case,
            "query_vec": query_vec,
            "want_image": want_image,
            "want_video": want_video,
            "diagnostic": diagnostic,
        })

    default_summary = evaluate(prepared, kb, default_margin)
    print(f"\n[默认 margin={default_margin}]")
    for item, detail in zip(prepared, default_summary["details"]):
        status = "PASS" if detail["passed"] else "FAIL"
        print(f"  [{status}] {item['case']['id']}: {diagnostic_text(item)}")

    margins = sorted(set(args.margins + [default_margin]))
    summaries = [evaluate(prepared, kb, margin) for margin in margins]
    print("\n[阈值对比]")
    print("margin | case accuracy | positive hits | false positives")
    for summary in summaries:
        accuracy = summary["passed"] / len(prepared)
        print(
            f"{summary['margin']:g} | {summary['passed']}/{len(prepared)} ({accuracy:.2%}) | "
            f"{summary['positive_hits']}/{summary['positive_total']} | "
            f"{summary['false_positives']}"
        )

    if default_summary["passed"] != len(prepared):
        print("\n默认 margin 存在未通过案例")
        return 1
    print("\n默认 margin 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
