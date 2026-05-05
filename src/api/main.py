import sqlite3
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


@app.get("/")
async def root():
    return {
        "service": "PrintQA API",
        "status": "ok",
        "health": "/health",
        "docs": "/docs"
    }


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
    solved = conn.execute("SELECT COUNT(*) FROM feedbacks WHERE result='solved'").fetchone()[0]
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
