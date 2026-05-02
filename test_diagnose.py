import pytest
import base64
import io
import httpx
from pathlib import Path
from PIL import Image

API_BASE = "http://localhost:8000"


def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def make_valid_image_b64(width=500, height=500) -> str:
    """生成一张有效的测试图片"""
    img = Image.new("RGB", (width, height), color=(200, 150, 100))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_diagnose_request(img_b64: str, printer="Bambu Lab X1C", material="PLA"):
    return httpx.post(
        f"{API_BASE}/diagnose",
        json={"image_base64": img_b64, "printer_model": printer, "material": material},
        timeout=90
    )


# ── 测试1：健康检查 ───────────────────────────────────────
def test_health():
    r = httpx.get(f"{API_BASE}/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ── 测试2：正常诊断返回结构完整 ──────────────────────────
def test_diagnose_returns_complete_report():
    img_b64 = make_valid_image_b64()
    r = make_diagnose_request(img_b64)
    assert r.status_code == 200
    report = r.json()

    assert "defect_type" in report
    assert "confidence" in report
    assert "root_causes" in report
    assert "param_suggestions" in report
    assert "diagnosis_id" in report
    assert "vision_description" in report
    assert 0.0 <= report["confidence"] <= 1.0
    assert len(report["param_suggestions"]) >= 1

    for p in report["param_suggestions"]:
        assert "param" in p
        assert "from_value" in p
        assert "to_value" in p
        assert "description" in p


# ── 测试3：低质量图片应被拒绝 ────────────────────────────
def test_low_quality_image_rejected():
    tiny = Image.new("RGB", (10, 10), color=(255, 0, 0))
    buf = io.BytesIO()
    tiny.save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    r = make_diagnose_request(img_b64)
    assert r.status_code == 400
    assert "分辨率" in r.json()["detail"]


# ── 测试4：反馈接口正常写入 ──────────────────────────────
def test_feedback_recorded():
    img_b64 = make_valid_image_b64()
    diag_r = make_diagnose_request(img_b64)
    diagnosis_id = diag_r.json()["diagnosis_id"]

    fb_r = httpx.post(f"{API_BASE}/feedback", json={
        "diagnosis_id": diagnosis_id,
        "result": "solved"
    })
    assert fb_r.status_code == 200
    assert fb_r.json()["status"] == "ok"


# ── 测试5：非法反馈值被拒绝 ──────────────────────────────
def test_invalid_feedback_rejected():
    r = httpx.post(f"{API_BASE}/feedback", json={
        "diagnosis_id": "fake-id",
        "result": "invalid_value"
    })
    assert r.status_code == 400


# ── 测试6：统计接口正常 ───────────────────────────────────
def test_stats_endpoint():
    r = httpx.get(f"{API_BASE}/stats")
    assert r.status_code == 200
    stats = r.json()
    assert "total_diagnoses" in stats
    assert "total_feedbacks" in stats
    assert "solve_rate" in stats
