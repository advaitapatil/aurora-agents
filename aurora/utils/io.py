from __future__ import annotations

import os
from typing import Dict, List, Optional

import pandas as pd


def read_variables_csv(path: str) -> pd.DataFrame:
	frame = pd.read_csv(path)
	required_cols = ["variable"]
	for col in required_cols:
		if col not in frame.columns:
			raise ValueError(f"variables CSV missing required column: {col}")
	# normalize optional columns
	if "description" not in frame.columns:
		frame["description"] = None
	if "regex_hint" not in frame.columns:
		frame["regex_hint"] = None
	if "required" not in frame.columns:
		frame["required"] = True
	return frame


def discover_csv_files(root_dir: str) -> List[str]:
	csv_files: List[str] = []
	for base, _dirs, files in os.walk(root_dir):
		for f in files:
			if f.lower().endswith(".csv"):
				csv_files.append(os.path.join(base, f))
	return csv_files


def read_csv_safely(path: str, nrows: Optional[int] = None) -> pd.DataFrame:
	try:
		return pd.read_csv(path, nrows=nrows)
	except Exception:
		try:
			return pd.read_csv(path, on_bad_lines="skip", low_memory=False, nrows=nrows)
		except Exception:
			return pd.DataFrame()


def save_chart_review_csv(frame: pd.DataFrame, output_dir: str) -> str:
	os.makedirs(output_dir, exist_ok=True)
	path = os.path.join(output_dir, "chart_review.csv")
	frame.to_csv(path, index=False)
	return path


def save_performance_json(metrics: Dict[str, float], output_dir: str) -> str:
	import json
	os.makedirs(output_dir, exist_ok=True)
	path = os.path.join(output_dir, "performance.json")
	with open(path, "w", encoding="utf-8") as f:
		json.dump(metrics, f, indent=2)
	return path
