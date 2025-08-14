from __future__ import annotations

import re
from typing import Dict, List, Optional

import pandas as pd

from aurora.models import VariableSpec
from aurora.utils.io import read_csv_safely


_DEFAULT_PATTERNS: Dict[str, str] = {
	"age": r"\b(\d{1,3})\b",
	"sex": r"\b(male|female|m|f)\b",
}

_ID_CANDIDATES = [
	"patient_id",
	"subject_id",
	"mrn",
	"id",
	"study_id",
	"record_id",
	"medical_record_number",
]


class RegexExtractionAgent:
	def __init__(self, id_column: Optional[str], max_rows: Optional[int] = None) -> None:
		self.id_column = id_column
		self.max_rows = max_rows

	def _compile(self, pattern: Optional[str]) -> Optional[re.Pattern[str]]:
		pat = (pattern or "").strip()
		if not pat:
			return None
		try:
			return re.compile(pat, flags=re.IGNORECASE)
		except re.error:
			return None

	def _infer_id_column(self, frame: pd.DataFrame) -> Optional[str]:
		lower_cols = {str(c).lower(): str(c) for c in frame.columns}
		for candidate in _ID_CANDIDATES:
			if candidate in lower_cols:
				return lower_cols[candidate]
		return None

	def extract_from_file(self, path: str, variables: List[VariableSpec], columns: List[str], synthesized_patterns: Optional[Dict[str, str]] = None) -> pd.DataFrame:
		frame = read_csv_safely(path, nrows=self.max_rows)
		if frame.empty:
			return pd.DataFrame()

		candidate_columns = [c for c in columns if c in frame.columns]
		if not candidate_columns:
			return pd.DataFrame()

		results: Dict[str, List[Optional[str]]] = {}
		if self.id_column and self.id_column in frame.columns:
			id_series = frame[self.id_column].astype(str)
		else:
			cand = self._infer_id_column(frame)
			if cand:
				id_series = frame[cand].astype(str)
			else:
				id_series = pd.Series([str(i) for i in range(len(frame))])
		id_values: List[Optional[str]] = id_series.tolist()

		synth = synthesized_patterns or {}
		for spec in variables:
			base_pattern = spec.regex_hint or _DEFAULT_PATTERNS.get(spec.variable)
			compiled_default = self._compile(base_pattern) if base_pattern else None
			values: List[Optional[str]] = []
			for _row_idx in range(len(frame)):
				value: Optional[str] = None
				for col in candidate_columns:
					cell = str(frame.iloc[_row_idx][col])
					pat = compiled_default or self._compile(synth.get(col))
					if pat:
						m = pat.search(cell)
						if m:
							value = m.group(1) if m.groups() else m.group(0)
							break
				values.append(value)
			results[spec.variable] = values

		out = pd.DataFrame(results)
		out.insert(0, "patient_id", id_values)
		return out
