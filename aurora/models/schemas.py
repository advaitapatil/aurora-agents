from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class VariableSpec(BaseModel):
	variable: str
	description: Optional[str] = None
	regex_hint: Optional[str] = None
	required: bool = Field(default=True)


class VariableMapping(BaseModel):
	variable: str
	candidate_files: List[str] = Field(default_factory=list)
	columns_by_file: Dict[str, List[str]] = Field(default_factory=dict)
	hints: Dict[str, str] = Field(default_factory=dict)


class ExtractionRecord(BaseModel):
	patient_id: str
	values: Dict[str, Optional[str]] = Field(default_factory=dict)
	source: Dict[str, str] = Field(default_factory=dict)  # variable -> "regex" or "llm"
