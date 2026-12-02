# -*- coding: utf-8 -*-
"""
多模态 Embedding 封装

核心模型: tongyi-embedding-vision-plus (统一图文视频空间, 同一个模型处理三种模态)
附加: qwen3-vl-plus 给图片生成中文 caption, 再和图片向量加权融合 (弥补跨模态检索差距)

使用方式:
    from multimodal_embeddings import MultimodalEmbedder
    emb = MultimodalEmbedder()
    text_vec = emb.encode_text("上海迪士尼门票规则")
    img_vec, caption = emb.encode_image("path/to/poster.jpg", return_caption=True)
    video_vec = emb.encode_video("https://.../car.mp4")
"""

import os
import base64
import re
from typing import Optional, Tuple, List

import numpy as np

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="dashscope")

import dashscope
from http import HTTPStatus


class MultimodalEmbedder:
    """
    多模态 Embedding 统一入口

    统一空间: tongyi-embedding-vision-plus 把 text / image / video 都映射到同一个向量空间,
    一套 FAISS 索引可以同时召回文本块和多媒体资产.

    跨模态检索增强: 查询都是文本, 纯图片向量和文本向量的对齐程度有限,
    所以用 qwen3-vl-plus 给图片生成中文 caption, 再把 caption 的文本向量和图片向量
    按 0.3/0.7 加权融合 (caption 权重更高, 因为查询端都是文本).
    """

    def __init__(
        self,
        multimodal_model: str = "tongyi-embedding-vision-plus",
        vl_model: str = "qwen3-vl-plus",
        image_fusion_alpha: float = 0.3,
        video_fusion_alpha: float = 0.5,
    ):
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("需要设置 DASHSCOPE_API_KEY 环境变量")

        dashscope.api_key = api_key

        self.multimodal_model = multimodal_model
        self.vl_model = vl_model
        self.image_fusion_alpha = image_fusion_alpha
        self.video_fusion_alpha = video_fusion_alpha

        print(f"[MultimodalEmbedder] 初始化:")
        print(f"  Embedding model: {multimodal_model}")
        print(f"  VL model: {vl_model}")
        print(f"  图片融合: {image_fusion_alpha}*image + {1 - image_fusion_alpha}*caption")
        print(f"  视频融合: {video_fusion_alpha}*video + {1 - video_fusion_alpha}*desc")

    # -------------------- 纯 Embedding 调用 --------------------

    def encode_text(self, text: str) -> List[float]:
        """文本 embedding"""
        resp = dashscope.MultiModalEmbedding.call(
            model=self.multimodal_model,
            input=[{'text': text}],
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"文本 Embedding 失败: {resp.code} {resp.message}")
        return resp.output['embeddings'][0]['embedding']

    def encode_image_raw(self, image_path: str) -> List[float]:
        """图片原始 embedding (不做 caption 融合)"""
        ext = os.path.splitext(image_path)[1].lower().lstrip('.')
        if ext == 'jpg':
            ext = 'jpeg'
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode('utf-8')
        image_data = f"data:image/{ext};base64,{b64}"

        resp = dashscope.MultiModalEmbedding.call(
            model=self.multimodal_model,
            input=[{'image': image_data}],
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"图片 Embedding 失败: {resp.code} {resp.message}")
        return resp.output['embeddings'][0]['embedding']

    def encode_video_raw(self, video_url: str) -> List[float]:
        """视频 embedding (多帧取平均)"""
        resp = dashscope.MultiModalEmbedding.call(
            model=self.multimodal_model,
            input=[{'video': video_url}],
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"视频 Embedding 失败: {resp.code} {resp.message}")

        embeddings = resp.output['embeddings']
        if len(embeddings) > 1:
            vecs = [np.array(e['embedding']) for e in embeddings]
            return np.mean(vecs, axis=0).tolist()
        return embeddings[0]['embedding']

    # -------------------- VL caption 生成 --------------------

    def generate_image_caption(self, image_path: str) -> str:
        """
        用 VL 模型给图片生成一句中文描述.
        贪心解码 (temperature=0) 保证每次重建索引生成的描述稳定一致.
        """
        ext = os.path.splitext(image_path)[1].lower().lstrip('.')
        if ext == 'jpg':
            ext = 'jpeg'
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode('utf-8')
        image_data = f"data:image/{ext};base64,{b64}"

        resp = dashscope.MultiModalConversation.call(
            model=self.vl_model,
            messages=[{
                "role": "user",
                "content": [
                    {"image": image_data},
                    {"text": "用一句话简洁描述这张图片的主要内容（包含图中的文字信息），用于知识库检索。"}
                ]
            }],
            temperature=0,
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"图片描述生成失败: {resp.code} {resp.message}")
        return resp.output.choices[0].message.content[0]['text']

    # -------------------- 融合后的完整入口 --------------------

    def encode_image(self, image_path: str, return_caption: bool = False) -> Tuple[List[float], str]:
        """
        图片完整 embedding: VL caption 生成 + caption 文本向量 + 图片原始向量 加权融合

        返回:
            (fused_vector, caption)
        """
        caption = self.generate_image_caption(image_path)
        print(f"  [caption] {caption[:60]}")

        image_vec = np.array(self.encode_image_raw(image_path))
        caption_vec = np.array(self.encode_text(caption))

        # 加权融合 + 归一化
        fused = self.image_fusion_alpha * image_vec + (1 - self.image_fusion_alpha) * caption_vec
        fused = (fused / np.linalg.norm(fused)).tolist()

        if return_caption:
            return fused, caption
        return fused, caption

    def encode_video(self, video_url: str, description: str = "") -> List[float]:
        """
        视频完整 embedding: 视频原始向量 + 描述文本向量 等权融合 + 归一化
        """
        video_vec = np.array(self.encode_video_raw(video_url))
        desc_vec = np.array(self.encode_text(description or video_url))

        fused = self.video_fusion_alpha * video_vec + (1 - self.video_fusion_alpha) * desc_vec
        fused = (fused / np.linalg.norm(fused)).tolist()
        return fused


if __name__ == "__main__":
    # 快速自测
    emb = MultimodalEmbedder()
    print("\n--- 文本测试 ---")
    v = emb.encode_text("上海迪士尼乐园门票规则")
    print(f"text dim={len(v)}, vec[:5]={v[:5]}")

    # 图片测试 (如果有)
    import glob
    imgs = glob.glob("data/knowledge_base/images/*.jpg") + glob.glob("data/knowledge_base/images/*.jpeg")
    if imgs:
        print(f"\n--- 图片测试: {imgs[0]} ---")
        fv, cap = emb.encode_image(imgs[0], return_caption=True)
        print(f"fused dim={len(fv)}, caption={cap}")
