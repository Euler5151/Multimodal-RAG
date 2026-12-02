# Multimodal-RAG

> 多模态 RAG 助手 —— tongyi-embedding-vision-plus 统一图文视频空间 + VL caption 融合 + Media intent 关键词检测

## 目录结构

```
Multimodal-RAG/
├── main.py                  # CLI: build / query / chat
├── index_builder.py         # DOCX 表格转 MD + 图片 caption 融合 + 视频多帧
├── multimodal_embeddings.py # tongyi-embedding-vision-plus 统一空间 + VL caption
├── multimodal_retriever.py  # 文字侧 Hybrid + Rerank | 媒体侧 Media intent + 相对 margin
├── config.yaml              # 多模态融合权重 + 两路检索参数
├── requirements.txt
└── data/
    ├── knowledge_base/
    │   ├── *.docx           # 文本知识
    │   └── images/          # 图片 / 视频 (自动扫描)
    └── vectors/             # FAISS 索引
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 配置 API Key
copy .env.example .env
# 填入 DASHSCOPE_API_KEY

# 3. 把 DOCX 放进 data/knowledge_base/, 图片/视频放进 data/knowledge_base/images/

# 4. 构建 + 查询
python main.py build
python main.py query "门票多少钱"          # 纯文本
python main.py query "万圣节海报长什么样"  # 图片意图
python main.py query "老人票价优惠"        # 混合
```

## 核心亮点

| 能力 | 说明 |
|------|------|
| **统一图文视频 Embedding** | `tongyi-embedding-vision-plus` 把文字、图片、视频编码到同一个 1152 维空间，一个 FAISS 索引搞定 |
| **VL caption 融合** | qwen3-vl-plus 给图片生成中文 caption，向量 = caption 文本向量 × 0.7 + 图片视觉向量 × 0.3 |
| **视频多帧平均** | 视频抽关键帧 → 每帧 embedding 取平均 → 与视频描述等权融合 |
| **Media intent 检测** | 关键词词表决定是否尝试媒体检索；最佳媒体相对最佳文本的 L2 距离 margin ≥ 0.05 才进入 context |
| **DOCX 表格转 Markdown** | 复杂 Word 表格自动转 MD，便于文本侧 Hybrid 检索 |
| **文字侧复用项目一底座** | HybridSearch + BM25 加权 + LocalReranker 三件套自动生效 |

## 两路检索

```
用户 query
  ├─ [text 侧] MultiQuery → HybridSearch → LocalReranker → LLM 回答
  └─ [media 侧] Media intent 检测 (关键词 + 相对 margin)
                    │
                    ├─ 触发 → FAISS L2 检索 → margin 达标才合并进 context
                    └─ 不触发 → 跳过
```

## 适合场景

文旅 / 客服 / 教育等需要"文字和图像在同一个知识库里检索"的场景。
