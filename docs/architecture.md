# 系统架构文档

## AI协同三层架构

```mermaid
graph TD
    A[用户上传图片] --> B[图像预处理]
    B --> C[GPT-4o Vision 视觉理解层]
    C --> D[OpenAI Embeddings 向量化]
    D --> E[ChromaDB 语义检索层]
    E --> F[Top-3相似案例]
    F --> G[GPT-4o JSON模式 报告生成层]
    G --> H[结构化诊断报告]
    H --> I[用户反馈闭环]
```

## 各组件职责

| 组件 | 类型 | 职责 |
|------|------|------|
| GPT-4o Vision | 视觉AI | 图片→自然语言缺陷描述 |
| text-embedding-3-small | Embedding | 描述→1536维语义向量 |
| ChromaDB | 向量数据库 | 余弦相似度检索Top-3 |
| GPT-4o (JSON模式) | 生成式AI | 综合上下文→结构化报告 |
| LangChain | AI编排框架 | 协调以上组件调用链路 |

## 置信度与不确定性机制

- confidence ≥ 0.7：高置信度，绿色标注
- confidence 0.5-0.7：中置信度，黄色标注  
- confidence < 0.5：低置信度，红色标注，uncertainty_note强制说明原因
