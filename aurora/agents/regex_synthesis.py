from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import pandas as pd


class RegexSynthesisAgent:
	"""Heuristic regex synthesis from sampled column values.

	For each candidate column, detect common formats and produce a capturing regex
	that extracts the intended token (numbers, percentages, dates, etc.).
	Only emits a pattern when there's sufficient evidence in the sample.
	"""

	def __init__(self, sample_size: int = 100, min_ratio: float = 0.5) -> None:
		self.sample_size = sample_size
		self.min_ratio = min_ratio

	def propose_column_patterns(self, frame: pd.DataFrame, candidate_columns: List[str]) -> Dict[str, str]:
		patterns: Dict[str, str] = {}
		for col in candidate_columns:
			sample = self._sample_values(frame[col], self.sample_size)
			pattern = self._infer_pattern_from_sample(sample)
			if pattern:
				patterns[col] = pattern
		return patterns

	def _sample_values(self, series: pd.Series, n: int) -> List[str]:
		values = series.dropna().astype(str).head(n).tolist()
		return [v.strip() for v in values if v.strip()]

	def _infer_pattern_from_sample(self, values: List[str]) -> Optional[str]:
		if not values:
			return None
		# detect percentage
		pct = sum(1 for v in values if "%" in v) / len(values)
		if pct >= self.min_ratio:
			return r"(\d{1,3}(?:\.\d+)?)%"
		# detect date-like
		date_hits = sum(1 for v in values if re.search(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b", v))
		if date_hits / len(values) >= self.min_ratio:
			return r"(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})"
		# detect pure numeric
		num_hits = sum(1 for v in values if re.fullmatch(r"-?\d+(?:\.\d+)?", v))
		if num_hits / len(values) >= self.min_ratio:
			return r"(-?\d+(?:\.\d+)?)"
		# detect number embedded in text
		num_embedded = sum(1 for v in values if re.search(r"-?\d+(?:\.\d+)?", v))
		if num_embedded / len(values) >= self.min_ratio:
			return r"(-?\d+(?:\.\d+)?)"
		# detect uppercase code-like tokens (e.g., ICD-10, CPT)
		code_hits = sum(1 for v in values if re.search(r"\b[A-Z0-9][A-Z0-9\.-]{2,}\b", v))
		if code_hits / len(values) >= self.min_ratio:
			return r"([A-Z0-9][A-Z0-9\.-]{2,})"
		# no strong signal → no pattern
		return None
