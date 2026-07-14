from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field

BBox = list[float]  # [x1, y1, x2, y2]

class FieldValue(BaseModel):
    value: str
    bbox: Optional[BBox] = None
    source: dict[str, Any] = Field(default_factory=dict)

class NormalizedDocument(BaseModel):
    doc_id: str
    split: str
    image_path: str
    width: int
    height: int
    fields: dict[str, FieldValue] = Field(default_factory=dict)
    line_items: list[dict[str, FieldValue]] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)

class FraudVariant(BaseModel):
    variant_id: str
    source_doc_id: str
    fraud_type: str
    original_image_path: str
    tampered_image_path: str
    modified_fields: dict[str, Any] = Field(default_factory=dict)
    modified_line_items: list[dict[str, Any]] = Field(default_factory=list)
    gold: dict[str, Any] = Field(default_factory=dict)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

class TaskExample(BaseModel):
    task_id: str
    split: str
    source_doc_id: str
    variant_id: str
    image_path: str
    fraud_type: str
    question: str
    answer: dict[str, Any]
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
