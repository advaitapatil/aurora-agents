from __future__ import annotations

import json
from typing import Dict, List, Optional

import pandas as pd

from aurora.models import VariableSpec
from aurora.providers import AzureChatClient
from aurora.utils.io import read_csv_safely


SYSTEM_PROMPT = (
	"You are a clinical abstraction assistant. Extract requested variables from provided row context."
	" Return a JSON object with keys for each variable and string values or null if unavailable."
)

_ID_CANDIDATES = [
	"patient_id",
	"subject_id",
	"mrn",
	"id",
	"study_id",
	"record_id",
	"medical_record_number",
]


class LLMExtractionAgent:
	def __init__(self, client: AzureChatClient, id_column: Optional[str], temperature: float = 0.0, max_rows: Optional[int] = None) -> None:
		self.client = client
		self.id_column = id_column
		self.temperature = temperature
		self.max_rows = max_rows

	def _infer_id_column(self, frame: pd.DataFrame) -> Optional[str]:
		lower_cols = {str(c).lower(): str(c) for c in frame.columns}
		for candidate in _ID_CANDIDATES:
			if candidate in lower_cols:
				return lower_cols[candidate]
		return None

	def extract_from_file(self, path: str, variables: List[VariableSpec], columns: List[str]) -> pd.DataFrame:
		frame = read_csv_safely(path, nrows=self.max_rows)
		if frame.empty:
			return pd.DataFrame()

		candidate_columns = [c for c in columns if c in frame.columns]
		if not candidate_columns:
			return pd.DataFrame()

		if self.id_column and self.id_column in frame.columns:
			id_series = frame[self.id_column].astype(str)
		else:
			cand = self._infer_id_column(frame)
			if cand:
				id_series = frame[cand].astype(str)
			else:
				id_series = pd.Series([str(i) for i in range(len(frame))])
		id_values: List[str] = id_series.tolist()

		variable_names = [v.variable for v in variables]
		out_rows: List[Dict[str, Optional[str]]] = []
		for idx in range(len(frame)):
			row = frame.iloc[idx][candidate_columns].astype(str).to_dict()
			user_prompt = (
				"Variables to extract: " + ", ".join(variable_names) + "\n"
				"Row context (key=value):\n" + "\n".join(f"{k}={v}" for k, v in row.items())
			)
			messages = [
				{"role": "system", "content": SYSTEM_PROMPT},
				{"role": "user", "content": user_prompt},
			]
			if not self.client.enabled:
				out_rows.append({v: None for v in variable_names})
				continue
			resp = self.client.chat_json(messages, temperature=self.temperature)
			if isinstance(resp, dict):
				row_out: Dict[str, Optional[str]] = {}
				for v in variable_names:
					val = resp.get(v)
					if isinstance(val, (str, int, float)):
						row_out[v] = str(val)
					else:
						row_out[v] = None
				out_rows.append(row_out)
			else:
				out_rows.append({v: None for v in variable_names})

		out = pd.DataFrame(out_rows)
		out.insert(0, "patient_id", id_values)
		return out
