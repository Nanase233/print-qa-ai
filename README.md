# PrintQA — 3D打印多模态智能质检系统

基于多模态 RAG（检索增强生成）的3D打印缺陷诊断助手

## 快速启动

```bash
# 1. 激活虚拟环境
venv\Scripts\activate

# 2. 构建知识库（data/defects/ 下有JSON文件后运行）
python src/knowledge/build_kb.py

# 3. 启动后端（新命令行窗口）
uvicorn src.api.main:app --reload --port 8000

# 4. 启动前端（另一个新命令行窗口）
streamlit run frontend/app.py

# 5. 运行测试
pytest tests/ -v
```

## 项目结构

```
print-qa-ai/
├── data/defects/       # 缺陷知识库JSON（5类×5条）
├── data/images/        # 缺陷参考图片
├── src/knowledge/      # 知识库构建模块
├── src/inference/      # 诊断推理核心
├── src/api/            # FastAPI后端
├── frontend/           # Streamlit界面
├── tests/              # 测试用例
└── docs/               # 架构文档
```

## AI协同架构

- GPT-4o Vision：图片 → 自然语言缺陷描述
- OpenAI Embeddings + ChromaDB：语义检索 Top-3 相似案例  
- GPT-4o (JSON模式)：综合生成结构化诊断报告
