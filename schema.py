from pydantic import BaseModel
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
