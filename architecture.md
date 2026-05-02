# 系统架构文档

## AI协同三层架构

本系统采用三个AI组件协同工作，体现"AI协同"评分要求：

```mermaid
graph TD
    A[用户上传图片] --> B[图像预处理]
    B --> C[GPT-4o Vision\n视觉理解层]
    C --> D[OpenAI Embeddings\n向量化]
    D --> E[ChromaDB\n语义检索层]
    E --> F[Top-3相似案例]
    F --> G[GPT-4o JSON模式\n报告生成层]
    G --> H[结构化诊断报告]
    H --> I[用户反馈]
    I --> J[SQLite闭环存储]
```

### 各组件职责

| 组件 | 类型 | 职责 |
|------|------|------|
| GPT-4o Vision | 视觉AI | 图片→自然语言缺陷描述（300-500字） |
| text-embedding-3-small | Embedding模型 | 缺陷描述→1536维语义向量 |
| ChromaDB | 向量数据库 | 余弦相似度检索Top-3案例 |
| GPT-4o (JSON模式) | 生成式AI | 综合上下文→结构化诊断JSON |
| LangChain | AI编排框架 | 协调以上组件的调用链路 |

## 完整数据流

```
用户上传图片 + 机型信息
    ↓
preprocess.py（质量检查/对比度增强/白平衡/分辨率限制）
    ↓ 合格图片
GPT-4o Vision → 自然语言缺陷描述
    ↓ 描述文本
ChromaDB.similarity_search() → Top-3相似案例（含相似度分数）
    ↓ 视觉描述 + 案例 + 机型
GPT-4o (response_format=json_object) → 结构化报告
    ↓
FastAPI返回DiagnoseReport + SQLite记录
    ↓
Streamlit展示 + 用户点击反馈按钮
    ↓
/feedback接口写入SQLite → 闭环数据积累
```

## 闭环反馈机制

每次诊断后用户提交 `solved / partial / unsolved` 反馈。

积累的数据用于：
1. 量化系统准确率（答辩核心指标：solve_rate）
2. 识别知识库盲区（哪类缺陷未解决率高，需补充案例）
3. 后续fine-tune专有模型的标注数据

## 置信度与不确定性声明

当检索相似度低、或视觉特征不明确时：
- `confidence < 0.6` 时系统主动在 `uncertainty_note` 中声明原因
- 前端用🔴图标标注低置信度结果
- 此机制防止LLM幻觉给出误导性建议，是工业AI可信度的体现

## 技术选型说明

| 组件 | 选型 | 理由 |
|------|------|------|
| 向量库 | ChromaDB | 本地部署，零运维，适合MVP |
| 后端框架 | FastAPI | 异步、自动Swagger文档、类型安全 |
| 前端框架 | Streamlit | 纯Python，快速演示 |
| 视觉模型 | GPT-4o | 当前最强多模态理解 |
| Embedding | text-embedding-3-small | 中文支持好，价格低 |
| ORM | SQLite | 轻量，无需配置，适合单机部署 |
