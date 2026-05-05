import json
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

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)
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
        model="qwen-vl-max",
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
            f"\n案例{i}（相似度{sim}）：{case['name']}\n"
            f"特征：{case['visual_features']}\n"
            f"原因：{'; '.join(case['root_causes'])}\n"
            f"成功率：{case['success_rate']*100:.0f}%\n"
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
