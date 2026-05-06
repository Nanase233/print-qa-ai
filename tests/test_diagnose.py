import pytest
import base64
import io
import os
import httpx
from PIL import Image

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")


def make_image_b64(w=500, h=500) -> str:
    img = Image.new("RGB", (w, h), color=(200, 150, 100))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def post_diagnose(img_b64, printer="Bambu Lab X1C", material="PLA"):
    with httpx.Client(timeout=90, trust_env=False) as client:
        return client.post(
            f"{API_BASE}/diagnose",
            json={"image_base64": img_b64, "printer_model": printer, "material": material},
        )


def test_health():
    with httpx.Client(timeout=10, trust_env=False) as client:
        r = client.get(f"{API_BASE}/health")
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
    with httpx.Client(timeout=20, trust_env=False) as client:
        r = client.post(f"{API_BASE}/feedback", json={"diagnosis_id": diag_id, "result": "solved"})
    assert r.status_code == 200


def test_invalid_feedback():
    with httpx.Client(timeout=20, trust_env=False) as client:
        r = client.post(f"{API_BASE}/feedback", json={"diagnosis_id": "x", "result": "bad_value"})
    assert r.status_code == 400


def test_stats():
    with httpx.Client(timeout=10, trust_env=False) as client:
        r = client.get(f"{API_BASE}/stats")
    assert r.status_code == 200
    for k in ["total_diagnoses","total_feedbacks","solve_rate"]:
        assert k in r.json()
