# Multimodal-RAG

> 多模态 RAG 助手 —— tongyi-embedding-vision-plus 统一图文视频空间 + VL caption 融合 + Media intent 关键词检测

## 项目定位与核心优势

四个项目里唯一处理非文本模态的一环：解决「文字检索找不到图、更找不到视频」的问题，把三种模态放进同一个向量空间。

| 优势 | 具体做法与实测 |
|------|----------------|
| **统一图文视频 Embedding** | `tongyi-embedding-vision-plus` 把文字、图片、视频编码到同一个 1152 维空间，一个 FAISS 索引同时承载三种模态，不需要为每种模态维护独立库 |
| **VL caption 融合** | qwen3-vl-plus 为图片生成中文 caption，最终向量 = caption 文本向量 × 0.7 + 图片视觉向量 × 0.3，兼顾语义可检索性与视觉细节 |
| **视频多帧平均** | 视频抽关键帧后逐帧编码取平均，再与视频描述等权融合，避免单帧遮挡或模糊导致召回失败 |
| **Media intent 门控** | 关键词词表先判断是否值得走媒体检索，再用「媒体相对最佳文本的 L2 距离 margin ≥ 0.05」二次把关，只有媒体确实更贴近查询才进 context |
| **可验证的误召回控制** | 12 条标注（5 正例 / 7 反例）实测 12/12、正例 5/5、误召回 0；阈值 `-0.3` 出现误召回、`0.3`/`0.5` 出现漏检，说明门控确实在起作用 |
| **文字侧复用成熟底座** | 文本检索直接复用 LocalRAG-Pro 的 HybridSearch + Reranker，多模态只做增量，不重造轮子 |
| **DOCX 表格转 Markdown** | Word 里的复杂表格自动转 Markdown 再切片，避免表格被切碎后端检索失效 |

**在四个项目中的定位**：它是模态扩展层；检索质量由 LocalRAG-Pro 保证，多引擎编排在 Enterprise，表格类难点在 Table-RAG。

## 目录结构

```
Multimodal-RAG/
├── main.py                  # CLI: build / query / chat
├── index_builder.py         # DOCX 表格转 MD + 图片 caption 融合 + 视频多帧
├── multimodal_embeddings.py # tongyi-embedding-vision-plus 统一空间 + VL caption
├── multimodal_retriever.py  # 文字侧 Hybrid + Rerank | 媒体侧 Media intent + 相对 margin
├── config.yaml              # 多模态融合权重 + 两路检索参数
├── requirements.txt
├── benchmarks/
│   ├── eval_media.py        # 媒体 margin 正反例与阈值对比
│   └── media_eval.jsonl     # 12 条媒体召回标注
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

## 两路检索

```
用户 query
  ├─ [text 侧] HybridSearch → LocalReranker → LLM 回答
  └─ [media 侧] Media intent 检测 (关键词 + 相对 margin)
                    │
                    ├─ 触发 → FAISS L2 检索 → margin 达标才合并进 context
                    └─ 不触发 → 跳过
```

## 媒体召回评估

```bash
python benchmarks/eval_media.py
```

评估复用真实 Embedding、FAISS 和 `search_media`，不调用文本生成模型。当前标注集包含5条正例和7条反例，其中1条同时触发图片与视频意图。

媒体素材（图片）不随仓库发布，`data/vectors/` 也不入库；复现前需把图片放入 `data/knowledge_base/images/` 并重新运行 `python main.py build`（评测中的汽车剐蹭视频走 `index_builder.py` 内置 URL）。下面的 12/12 是在本地媒体库上的结果。

默认 `relative_margin=0.05` 的结果为 **12/12、正例5/5、误召回0**。阈值 `-0.3` 出现1个误召回，`0.3` 和 `0.5` 分别漏掉1个和2个正例；但 `0～0.2` 在当前小样本上同为满分，因此结果支持保留默认值，不代表已经证明 `0.05` 最优。扩充媒体库后应重新运行评估。

## 适合场景

文旅 / 客服 / 教育等需要"文字和图像在同一个知识库里检索"的场景。

## 许可

本项目采用 [MIT](LICENSE) 许可证。
