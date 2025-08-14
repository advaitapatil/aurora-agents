from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
from rapidfuzz import fuzz, process

from aurora.models import VariableSpec, VariableMapping
from aurora.utils.io import discover_csv_files, read_csv_safely


class StructureInferenceAgent:
	def __init__(self, max_rows: Optional[int] = None) -> None:
		self.max_rows = max_rows

	def infer(self, data_dir: str, variables: List[VariableSpec]) -> Dict[str, VariableMapping]:
		csv_paths = discover_csv_files(data_dir)
		columns_by_file: Dict[str, List[str]] = {}
		for path in csv_paths:
			frame = read_csv_safely(path, nrows=self.max_rows)
			if not frame.empty:
				columns_by_file[path] = [str(c) for c in frame.columns]

		mappings: Dict[str, VariableMapping] = {}
		for spec in variables:
			candidate_files: List[str] = []
			columns_map: Dict[str, List[str]] = {}
			for path, cols in columns_by_file.items():
				best = process.extract(spec.variable, cols, scorer=fuzz.token_sort_ratio, limit=3)
				threshold = 70
				matches = [c for c, score, _ in best if score >= threshold]
				if matches:
					candidate_files.append(path)
					columns_map[path] = matches

			mappings[spec.variable] = VariableMapping(
				variable=spec.variable,
				candidate_files=candidate_files,
				columns_by_file=columns_map,
				hints={"regex_hint": spec.regex_hint or ""},
			)
		return mappings
