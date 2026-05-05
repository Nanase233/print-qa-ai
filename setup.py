"""
PrintQA 项目一键初始化脚本
运行方式：python setup.py
作用：自动将所有项目代码写入正确的文件路径
"""
import os

files = {}

# ── schema.py ────────────────────────────────────────────
files["src/knowledge/schema.py"] = '''from pydantic import BaseModel
from typing import List, Optional


class ParamSuggestion(BaseModel):
    param: str
    from_value: str
    to_value: str
    description: str


class DefectCase(BaseModel):
    id: str
    name: str
    visual_features: str
    root_causes: List[str]
    inspection_steps: List[str]
    param_suggestions: List[ParamSuggestion]
    compatible_printers: List[str]
    confidence_level: str
    success_rate: float


class DiagnoseRequest(BaseModel):
    image_base64: str
    printer_model: str
    material: str = "PLA"


class DiagnoseReport(BaseModel):
    diagnosis_id: str
    defect_type: str
    confidence: float
    root_causes: List[str]
    param_suggestions: List[ParamSuggestion]
    reference_cases: List[str]
    uncertainty_note: Optional[str]
    vision_description: str


class FeedbackRequest(BaseModel):
    diagnosis_id: str
    result: str
    note: Optional[str] = None
'''

# ── build_kb.py ───────────────────────────────────────────
files["src/knowledge/build_kb.py"] = '''import json
import os
import glob
import shutil
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document

load_dotenv()
DEFECTS_DIR = "data/defects"
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
DASHSCOPE_BASE_URL = (
    os.getenv("DASHSCOPE_BASE_URL")
    or os.getenv("OPENAI_BASE_URL")
    or os.getenv("OPENAI_API_BASE")
    or "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("QWEN_EMBEDDING_MODEL", "text-embedding-v2")


def load_defect_cases() -> list:
    documents = []
    for filepath in glob.glob(f"{DEFECTS_DIR}/*.json"):
        with open(filepath, "r", encoding="utf-8") as f:
            cases = json.load(f)
        for case in cases:
            content = f"""缺陷名称：{case[\'name\']}
外观特征：{case[\'visual_features\']}
根本原因：{\'；\'.join(case[\'root_causes\'])}
排查步骤：{\'；\'.join(case[\'inspection_steps\'])}
适用机型：{\'；\'.join(case[\'compatible_printers\'])}""".strip()
            doc = Document(
                page_content=content,
                metadata={
                    "id": case["id"],
                    "name": case["name"],
                    "confidence_level": case["confidence_level"],
                    "success_rate": case["success_rate"],
                    "raw": json.dumps(case, ensure_ascii=False)
                }
            )
            documents.append(doc)
    print(f"✅ 加载完成：共 {len(documents)} 条缺陷案例")
    return documents


def build_knowledge_base():
    docs = load_defect_cases()
    if not docs:
        print("❌ 没有找到缺陷数据，请先在 data/defects/ 下放置 JSON 文件")
        return None
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_BASE_URL,
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},
    )
    if Path(CHROMA_PATH).exists():
        shutil.rmtree(CHROMA_PATH)
    db = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"✅ 知识库构建完成，路径：{CHROMA_PATH}")
    return db


def get_knowledge_base() -> Chroma:
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_BASE_URL,
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},
    )
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )


if __name__ == "__main__":
    build_knowledge_base()
'''

# ── preprocess.py ─────────────────────────────────────────
files["src/inference/preprocess.py"] = '''import base64
import io
from PIL import Image, ImageEnhance
import numpy as np

MIN_WIDTH, MIN_HEIGHT, MAX_SIZE_MB = 300, 300, 5


def preprocess_image(image_base64: str):
    """
    预处理图片
    返回 (处理后的base64字符串, 错误信息)
    错误信息为空字符串表示成功
    """
    try:
        img = Image.open(io.BytesIO(base64.b64decode(image_base64)))
    except Exception:
        return "", "图片解码失败，请重新上传"

    w, h = img.size
    if w < MIN_WIDTH or h < MIN_HEIGHT:
        return "", f"图片分辨率过低（{w}×{h}），请上传至少 {MIN_WIDTH}×{MIN_HEIGHT} 的清晰图片"

    if img.mode != "RGB":
        img = img.convert("RGB")

    img = ImageEnhance.Contrast(img).enhance(1.3)
    img = _auto_white_balance(img)
    img.thumbnail((1024, 1024), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    if len(buf.getvalue()) / (1024 * 1024) > MAX_SIZE_MB:
        return "", "图片文件过大，请压缩后重试"

    return base64.b64encode(buf.getvalue()).decode("utf-8"), ""


def _auto_white_balance(img: Image.Image) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    mean_gray = arr.mean()
    for c in range(3):
        ch_mean = arr[:, :, c].mean()
        if ch_mean > 0:
            arr[:, :, c] = np.clip(arr[:, :, c] * (mean_gray / ch_mean), 0, 255)
    return Image.fromarray(arr.astype(np.uint8))
'''

# ── prompts.py ────────────────────────────────────────────
files["src/inference/prompts.py"] = '''VISION_PROMPT = """你是一位资深3D打印工程师，正在分析一张打印件缺陷图片。

请用中文详细描述：
1. 缺陷的具体位置（底部/顶部/侧面/内部等）
2. 缺陷的外观形态（翘起/拉丝/错位/缺料/变形等）
3. 缺陷的严重程度（轻微/中等/严重）
4. 其他异常特征

只描述实际观察到的，不要猜测原因。
打印机型号：{printer_model}，材料：{material}
"""

DIAGNOSIS_PROMPT = """你是3D打印质检专家系统。根据以下信息生成诊断报告。

## 视觉分析结果
{vision_description}

## 知识库匹配案例（Top3）
{retrieved_cases}

## 设备信息
- 打印机：{printer_model}
- 材料：{material}

请严格按以下JSON格式输出，不添加任何额外文字：

{{
  "defect_type": "缺陷类型（中文+英文）",
  "confidence": 0.85,
  "root_causes": ["原因1", "原因2"],
  "param_suggestions": [
    {{"param": "参数名", "from_value": "当前值", "to_value": "建议值", "description": "操作说明"}}
  ],
  "reference_cases": ["defect_001"],
  "uncertainty_note": null
}}

注意：置信度低于0.6时在uncertainty_note中说明原因；参数建议必须具体到数值。
"""
'''

# ── diagnose.py ───────────────────────────────────────────
files["src/inference/diagnose.py"] = '''import json
import os
import uuid
from openai import OpenAI
from src.knowledge.build_kb import get_knowledge_base
from src.inference.preprocess import preprocess_image
from src.inference.prompts import VISION_PROMPT, DIAGNOSIS_PROMPT
from src.knowledge.schema import DiagnoseRequest, DiagnoseReport, ParamSuggestion

DASHSCOPE_BASE_URL = (
    os.getenv("DASHSCOPE_BASE_URL")
    or os.getenv("OPENAI_BASE_URL")
    or os.getenv("OPENAI_API_BASE")
    or "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
VISION_MODEL = os.getenv("QWEN_VISION_MODEL", "qwen-vl-max")
CHAT_MODEL = os.getenv("QWEN_CHAT_MODEL", "qwen-max")

client = OpenAI(api_key=DASHSCOPE_API_KEY, base_url=DASHSCOPE_BASE_URL)
_kb = None


def get_kb():
    global _kb
    if _kb is None:
        _kb = get_knowledge_base()
    return _kb


def diagnose(request: DiagnoseRequest):
    """
    核心诊断函数
    返回 (DiagnoseReport | None, 错误信息str)
    """
    # Step 1: 图像预处理
    clean_image, error = preprocess_image(request.image_base64)
    if error:
        return None, error

    # Step 2: 通义千问（Qwen）视觉理解
    vision_resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": VISION_PROMPT.format(
                    printer_model=request.printer_model,
                    material=request.material
                )},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{clean_image}",
                    "detail": "high"
                }}
            ]
        }],
        max_tokens=500
    )
    vision_desc = vision_resp.choices[0].message.content

    # Step 3: ChromaDB 知识库检索
    results = get_kb().similarity_search_with_score(vision_desc, k=3)
    ref_ids, cases_text = [], ""
    for i, (doc, score) in enumerate(results, 1):
        case = json.loads(doc.metadata["raw"])
        ref_ids.append(case["id"])
        sim = round(1 - score, 2)
        cases_text += (
            f"\\n案例{i}（相似度{sim}）：{case[\'name\']}\\n"
            f"特征：{case[\'visual_features\']}\\n"
            f"原因：{\'; \'.join(case[\'root_causes\'])}\\n"
            f"成功率：{case[\'success_rate\']*100:.0f}%\\n"
        )

    # Step 4: 通义千问（Qwen）生成结构化诊断报告
    messages = [{"role": "user", "content": DIAGNOSIS_PROMPT.format(
        vision_description=vision_desc,
        retrieved_cases=cases_text,
        printer_model=request.printer_model,
        material=request.material
    )}]
    try:
        diag_resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_tokens=800,
            response_format={"type": "json_object"}
        )
        diag_content = diag_resp.choices[0].message.content
    except Exception:
        diag_resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_tokens=800
        )
        diag_content = diag_resp.choices[0].message.content
    raw = json.loads(diag_content)

    report = DiagnoseReport(
        diagnosis_id=str(uuid.uuid4()),
        defect_type=raw["defect_type"],
        confidence=raw["confidence"],
        root_causes=raw["root_causes"],
        param_suggestions=[ParamSuggestion(**s) for s in raw["param_suggestions"]],
        reference_cases=raw.get("reference_cases", ref_ids),
        uncertainty_note=raw.get("uncertainty_note"),
        vision_description=vision_desc
    )
    return report, ""
'''

# ── api/main.py ───────────────────────────────────────────
files["src/api/main.py"] = '''import sqlite3
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.knowledge.schema import DiagnoseRequest, DiagnoseReport, FeedbackRequest
from src.inference.diagnose import diagnose

app = FastAPI(
    title="PrintQA API",
    description="3D打印多模态质检诊断系统",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def init_db():
    conn = sqlite3.connect("diagnoses.db")
    conn.execute("""CREATE TABLE IF NOT EXISTS diagnoses
        (id TEXT PRIMARY KEY, timestamp TEXT, printer_model TEXT,
         material TEXT, defect_type TEXT, confidence REAL, report_json TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS feedbacks
        (id INTEGER PRIMARY KEY AUTOINCREMENT, diagnosis_id TEXT,
         result TEXT, note TEXT, timestamp TEXT)""")
    conn.commit()
    conn.close()


init_db()


@app.post("/diagnose", response_model=DiagnoseReport)
async def diagnose_endpoint(request: DiagnoseRequest):
    report, error = diagnose(request)
    if error:
        raise HTTPException(status_code=400, detail=error)
    conn = sqlite3.connect("diagnoses.db")
    conn.execute(
        "INSERT INTO diagnoses VALUES (?,?,?,?,?,?,?)",
        (report.diagnosis_id, datetime.now().isoformat(),
         request.printer_model, request.material,
         report.defect_type, report.confidence, report.model_dump_json())
    )
    conn.commit()
    conn.close()
    return report


@app.post("/feedback")
async def feedback_endpoint(request: FeedbackRequest):
    if request.result not in ["solved", "partial", "unsolved"]:
        raise HTTPException(status_code=400, detail="result必须是 solved/partial/unsolved")
    conn = sqlite3.connect("diagnoses.db")
    conn.execute(
        "INSERT INTO feedbacks (diagnosis_id, result, note, timestamp) VALUES (?,?,?,?)",
        (request.diagnosis_id, request.result, request.note, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    return {"status": "ok", "message": "反馈已记录"}


@app.get("/stats")
async def stats():
    conn = sqlite3.connect("diagnoses.db")
    total = conn.execute("SELECT COUNT(*) FROM diagnoses").fetchone()[0]
    solved = conn.execute("SELECT COUNT(*) FROM feedbacks WHERE result=\'solved\'").fetchone()[0]
    total_fb = conn.execute("SELECT COUNT(*) FROM feedbacks").fetchone()[0]
    conn.close()
    return {
        "total_diagnoses": total,
        "total_feedbacks": total_fb,
        "solve_rate": round(solved / total_fb, 2) if total_fb > 0 else 0
    }


@app.get("/health")
async def health():
    return {"status": "ok"}
'''

# ── frontend/app.py ───────────────────────────────────────
files["frontend/app.py"] = '''import streamlit as st
import requests
import base64
from PIL import Image

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="PrintQA — 3D打印智能质检",
    page_icon="🔍",
    layout="wide"
)

st.title("PrintQA · 3D打印智能质检系统")
st.caption("多模态缺陷诊断 · 知识库驱动 · 实时参数建议")

col_input, col_report, col_ref = st.columns([1.2, 2, 1])

with col_input:
    st.subheader("📤 输入")
    uploaded_file = st.file_uploader(
        "上传缺陷图片",
        type=["jpg", "jpeg", "png"],
        help="建议上传清晰、光线充足的图片，分辨率至少300×300"
    )
    printer_model = st.selectbox("打印机型号", [
        "Bambu Lab X1C", "Bambu Lab P1S",
        "Creality Ender-3 V2", "Prusa i3 MK4",
        "Creality K1", "其他FDM机型"
    ])
    material = st.selectbox("打印材料", ["PLA", "PETG", "ABS", "TPU", "ASA"])
    diagnose_btn = st.button("🔍 开始诊断", type="primary", use_container_width=True)
    if uploaded_file:
        st.image(Image.open(uploaded_file), caption="上传的图片", use_column_width=True)

with col_report:
    st.subheader("📋 诊断报告")
    if diagnose_btn and uploaded_file:
        with st.spinner("AI正在分析，请稍候（约15秒）..."):
            img_b64 = base64.b64encode(uploaded_file.read()).decode("utf-8")
            try:
                r = requests.post(f"{API_BASE}/diagnose", json={
                    "image_base64": img_b64,
                    "printer_model": printer_model,
                    "material": material
                }, timeout=90)
                r.raise_for_status()
                st.session_state["report"] = r.json()
                st.session_state["feedback_sent"] = False
            except requests.exceptions.HTTPError:
                st.error(f"诊断失败：{r.json().get(\'detail\', \'未知错误\')}")
            except Exception as e:
                st.error(f"连接失败，请确认后端已启动：{e}")

    if "report" in st.session_state:
        report = st.session_state["report"]
        conf = report["confidence"]
        icon = "🟢" if conf >= 0.7 else "🟡" if conf >= 0.5 else "🔴"
        st.markdown(f"### {icon} {report[\'defect_type\']}")
        st.progress(conf, text=f"置信度：{conf*100:.0f}%")
        if report.get("uncertainty_note"):
            st.warning(f"⚠️ {report[\'uncertainty_note\']}")
        st.markdown("**根本原因**")
        for c in report["root_causes"]:
            st.markdown(f"- {c}")
        st.markdown("**参数调整建议**")
        for p in report["param_suggestions"]:
            st.markdown(
                f"- **{p[\'param\']}**：`{p[\'from_value\']}` → `{p[\'to_value\']}`  \\n"
                f"  _{p[\'description\']}_"
            )
        with st.expander("🔎 查看AI视觉分析原文（可溯源）"):
            st.text(report["vision_description"])
        st.divider()
        st.markdown("**这个建议解决了你的问题吗？**")

        def send_fb(result):
            requests.post(f"{API_BASE}/feedback", json={
                "diagnosis_id": report["diagnosis_id"], "result": result})
            st.session_state["feedback_sent"] = True

        if not st.session_state.get("feedback_sent"):
            c1, c2, c3 = st.columns(3)
            with c1:
                if st.button("✅ 解决了", use_container_width=True): send_fb("solved"); st.rerun()
            with c2:
                if st.button("⚠️ 部分解决", use_container_width=True): send_fb("partial"); st.rerun()
            with c3:
                if st.button("❌ 未解决", use_container_width=True): send_fb("unsolved"); st.rerun()
        else:
            st.success("感谢反馈！数据已记录用于改进诊断准确率")

with col_ref:
    st.subheader("📚 参考案例")
    if "report" in st.session_state:
        for case_id in st.session_state["report"].get("reference_cases", []):
            with st.container(border=True):
                st.caption(f"案例 #{case_id}")
                try:
                    st.image(f"data/images/{case_id}.jpg", use_column_width=True)
                except:
                    st.caption("（暂无参考图）")
    else:
        st.caption("诊断完成后显示相似案例")

st.divider()
try:
    s = requests.get(f"{API_BASE}/stats", timeout=3).json()
    m1, m2, m3 = st.columns(3)
    m1.metric("累计诊断次数", s["total_diagnoses"])
    m2.metric("反馈记录数", s["total_feedbacks"])
    m3.metric("问题解决率", f"{s[\'solve_rate\']*100:.0f}%")
except:
    pass
'''

# ── tests/test_diagnose.py ────────────────────────────────
files["tests/test_diagnose.py"] = '''import pytest
import base64
import io
import httpx
from PIL import Image

API_BASE = "http://localhost:8000"


def make_image_b64(w=500, h=500) -> str:
    img = Image.new("RGB", (w, h), color=(200, 150, 100))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def post_diagnose(img_b64, printer="Bambu Lab X1C", material="PLA"):
    return httpx.post(
        f"{API_BASE}/diagnose",
        json={"image_base64": img_b64, "printer_model": printer, "material": material},
        timeout=90
    )


def test_health():
    r = httpx.get(f"{API_BASE}/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_diagnose_complete_report():
    r = post_diagnose(make_image_b64())
    assert r.status_code == 200
    rep = r.json()
    for key in ["defect_type","confidence","root_causes","param_suggestions","diagnosis_id","vision_description"]:
        assert key in rep
    assert 0.0 <= rep["confidence"] <= 1.0
    assert len(rep["param_suggestions"]) >= 1
    for p in rep["param_suggestions"]:
        for k in ["param","from_value","to_value","description"]:
            assert k in p


def test_low_quality_rejected():
    r = post_diagnose(make_image_b64(10, 10))
    assert r.status_code == 400
    assert "分辨率" in r.json()["detail"]


def test_feedback_recorded():
    diag_id = post_diagnose(make_image_b64()).json()["diagnosis_id"]
    r = httpx.post(f"{API_BASE}/feedback", json={"diagnosis_id": diag_id, "result": "solved"})
    assert r.status_code == 200


def test_invalid_feedback():
    r = httpx.post(f"{API_BASE}/feedback", json={"diagnosis_id": "x", "result": "bad_value"})
    assert r.status_code == 400


def test_stats():
    r = httpx.get(f"{API_BASE}/stats")
    assert r.status_code == 200
    for k in ["total_diagnoses","total_feedbacks","solve_rate"]:
        assert k in r.json()
'''

# ── README.md ─────────────────────────────────────────────
files["README.md"] = '''# PrintQA — 3D打印多模态智能质检系统

基于多模态 RAG（检索增强生成）的3D打印缺陷诊断助手

## 快速启动

```bash
# 1. 激活虚拟环境
venv\\Scripts\\activate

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

- 通义千问 Qwen-VL：图片 → 自然语言缺陷描述
- 通义千问 Embeddings + ChromaDB：语义检索 Top-3 相似案例  
- 通义千问 Qwen（JSON输出）：综合生成结构化诊断报告
'''

# ── docs/architecture.md ─────────────────────────────────
files["docs/architecture.md"] = '''# 系统架构文档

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
'''

# ── 写入所有文件 ──────────────────────────────────────────
def main():
    base_dir = os.path.abspath(os.path.dirname(__file__))
    os.makedirs(os.path.join(base_dir, "data", "defects"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "data", "images"), exist_ok=True)
    print("  OK data/defects/")
    print("  OK data/images/")
    for path, content in files.items():
        abs_path = os.path.join(base_dir, *path.split("/"))
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  OK {path}")

    # 创建空的 __init__.py
    for pkg in ["src", "src/knowledge", "src/inference", "src/api"]:
        init_rel = f"{pkg}/__init__.py"
        init_abs = os.path.join(base_dir, *init_rel.split("/"))
        if not os.path.exists(init_abs):
            os.makedirs(os.path.dirname(init_abs), exist_ok=True)
            open(init_abs, "w").close()
            print(f"  OK {init_rel}")

    print("\n所有文件写入完成！")
    print("\n下一步：")
    print("  1. 编辑 .env 填入你的 OpenAI API Key")
    print("  2. 在 data/defects/ 下放置缺陷JSON数据")
    print("  3. 运行 python src/knowledge/build_kb.py 构建知识库")

if __name__ == "__main__":
    main()
