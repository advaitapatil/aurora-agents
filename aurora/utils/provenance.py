from __future__ import annotations

from typing import Dict
import pandas as pd


def add_source_suffix(frame: pd.DataFrame, source_label: str) -> pd.DataFrame:
	if frame.empty:
		return frame
	value_cols = [c for c in frame.columns if c != "patient_id"]
	out = frame.copy()
	for col in value_cols:
		src_col = f"{col}__source_{source_label}"
		out[src_col] = (~out[col].isna()).astype(int)
	return out


def compute_completion_metrics(frame: pd.DataFrame) -> Dict[str, float]:
	if frame.empty:
		return {"regex_completion_rate": 0.0, "llm_completion_rate": 0.0, "overall_completion_rate": 0.0}
	value_cols = [c for c in frame.columns if c != "patient_id" and "__source_" not in c]
	source_cols = [c for c in frame.columns if c.endswith("__source_regex") or c.endswith("__source_llm")]
	# Normalize booleans
	regex_count = 0
	llm_count = 0
	for col in value_cols:
		regex_col = f"{col}__source_regex"
		llm_col = f"{col}__source_llm"
		if regex_col in frame:
			regex_count += int(frame[regex_col].sum())
		if llm_col in frame:
			llm_count += int(frame[llm_col].sum())
	filled = int(frame[value_cols].notna().sum().sum())
	total = int(len(frame) * len(value_cols)) if value_cols else 0
	overall = (filled / total) if total else 0.0
	return {
		"regex_completion_rate": round((regex_count / total) if total else 0.0, 4),
		"llm_completion_rate": round((llm_count / total) if total else 0.0, 4),
		"overall_completion_rate": round(overall, 4),
	}
