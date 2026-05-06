# 系统架构文档

## AI协同三层架构

本系统将一次“缺陷诊断”拆分为三层 AI 协同链路：视觉理解 → 语义向量化/检索 → 结构化报告生成。

- 视觉理解层（GPT-4o Vision / 通义千问 Qwen-VL）：图片 → 可检索的中文缺陷描述（仅描述现象，不直接下结论）
- Embedding 层：文本描述 → 向量（用于语义检索相似缺陷案例）
- 报告生成层（通用大模型 JSON 输出）：融合“视觉描述 + Top-K 相似案例 + 机型/材料信息” → 结构化诊断报告（JSON）

```mermaid
graph TD
    A[用户上传图片] --> B[图像预处理]
    B --> C[通义千问 Qwen-VL 视觉理解层]
    C --> D[通义千问 Embeddings 向量化]
    D --> E[ChromaDB 语义检索层]
    E --> F[Top-3相似案例]
    F --> G[通义千问 Qwen JSON输出 报告生成层]
    G --> H[结构化诊断报告]
    H --> I[用户反馈闭环]
```

## 各组件职责

| 组件 | 类型 | 职责 |
|------|------|------|
| 通义千问 Qwen-VL | 视觉AI | 图片→自然语言缺陷描述 |
| text-embedding-v2 | Embedding | 描述→语义向量 |
| ChromaDB | 向量数据库 | 余弦相似度检索Top-3 |
| 通义千问 Qwen（JSON输出） | 生成式AI | 综合上下文→结构化报告 |
| LangChain | AI编排框架 | 协调以上组件调用链路 |

## 完整数据流（端到端）

1. 用户在 Streamlit 前端上传缺陷图片，前端读取图片并转为 base64
2. 前端向后端发起请求：`POST /diagnose`，携带 `{image_base64, printer_model, material}`
3. 后端进行图像预处理（解码、分辨率校验、色彩/对比度增强、压缩等），预处理失败则返回 400
4. 后端调用视觉模型（GPT-4o Vision / 通义千问 Qwen-VL）输出“缺陷视觉描述”
5. 后端将“视觉描述”进行向量化（Embedding），并在 ChromaDB 中检索 Top-3 相似案例
6. 后端调用报告生成模型（JSON 输出）综合上下文，生成结构化诊断报告（含 defect_type、confidence、root_causes、param_suggestions 等）
7. 后端将诊断记录落库（SQLite：diagnoses 表），并将结构化报告返回前端展示
8. 用户在前端提交反馈：`POST /feedback`（solved/partial/unsolved），后端写入 SQLite：feedbacks 表
9. 前端可通过 `GET /stats` 获取统计信息（诊断次数、反馈数、解决率）用于展示闭环效果

## 置信度与不确定性机制

- confidence ≥ 0.7：高置信度，绿色标注
- confidence 0.5-0.7：中置信度，黄色标注  
- confidence < 0.5：低置信度，红色标注，uncertainty_note强制说明原因

补充说明：

- confidence 由报告生成模型在结构化输出中给出，前端基于阈值做颜色分档展示
- 当 confidence 偏低时，要求在 uncertainty_note 中解释“不确定来源”（例如图片信息不足、与案例相似度偏低、参数信息缺失等）

## 技术选型说明

| 组件 | 选型 | 理由 |
|------|------|------|
| 后端框架 | FastAPI | 类型友好、性能好、自动 OpenAPI 文档，适合提供标准化 API（/diagnose、/feedback、/stats） |
| 前端框架 | Streamlit | 快速构建交互式页面，便于演示与迭代，减少前端工程成本 |
| 视觉大模型 | GPT-4o Vision / 通义千问 Qwen-VL | 直接从图片提取缺陷现象描述，为后续检索与报告生成提供可解释输入 |
| Embedding 模型 | text-embedding-v2 | 将文本描述向量化，支持语义检索相似案例，提升可复用性与可扩展性 |
| 向量数据库 | ChromaDB | 本地易部署、与 LangChain 生态兼容，适合中小规模知识库检索 |
| AI 调用方式 | OpenAI SDK（兼容模式） | 统一调用接口，便于通过 base_url / api_key 切换不同供应商实现 |
| 数据存储 | SQLite | 零依赖、便于本地落库与统计，支持诊断记录与反馈闭环 |
| 测试框架 | pytest + httpx | 以 API 视角做端到端测试，覆盖健康检查、诊断、反馈、统计等关键路径 |
| 图像处理 | Pillow + numpy | 低成本完成解码、增强、压缩、尺寸校验等预处理能力 |

---

测试结果见 test_result.png
