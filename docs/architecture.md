# 系统架构文档

## AI协同三层架构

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

## 置信度与不确定性机制

- confidence ≥ 0.7：高置信度，绿色标注
- confidence 0.5-0.7：中置信度，黄色标注  
- confidence < 0.5：低置信度，红色标注，uncertainty_note强制说明原因
