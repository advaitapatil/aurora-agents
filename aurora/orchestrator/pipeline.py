from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
from tqdm import tqdm

from aurora.agents import StructureInferenceAgent, RegexExtractionAgent, LLMExtractionAgent
from aurora.agents.regex_synthesis import RegexSynthesisAgent
from aurora.models import VariableSpec
from aurora.providers import AzureChatClient
from aurora.utils.io import read_variables_csv, save_chart_review_csv, save_performance_json
from aurora.utils.provenance import add_source_suffix, compute_completion_metrics


def _to_specs(frame: pd.DataFrame) -> List[VariableSpec]:
	specs: List[VariableSpec] = []
	for _idx, row in frame.iterrows():
		specs.append(
			VariableSpec(
				variable=str(row.get("variable")),
				description=(None if pd.isna(row.get("description")) else str(row.get("description"))),
				regex_hint=(None if pd.isna(row.get("regex_hint")) else str(row.get("regex_hint"))),
				required=bool(row.get("required", True)),
			)
		)
	return specs


def _print_mappings(mappings: Dict[str, any]) -> None:
	print("\n=== Variable → Candidate files/columns ===")
	for var, mapping in mappings.items():
		print(f"- {var}:")
		for f in mapping.candidate_files:
			cols = mapping.columns_by_file.get(f, [])
			print(f"  • {f} :: {', '.join(cols) if cols else '(no columns)'}")
	print("")


def run_pipeline(
	data_dir: str,
	variables_csv: str,
	output_dir: str,
	id_column: Optional[str] = None,
	temperature: float = 0.0,
	regex_only: bool = False,
	max_rows: Optional[int] = None,
	auto_regex: bool = False,
) -> Dict[str, float]:
	print("[1/5] Reading variable specs…")
	variables_df = read_variables_csv(variables_csv)
	specs = _to_specs(variables_df)

	print("[2/5] Inferring dataset structure…")
	structure_agent = StructureInferenceAgent(max_rows=max_rows)
	mappings = structure_agent.infer(data_dir=data_dir, variables=specs)
	_print_mappings(mappings)

	# Optional: regex synthesis per file
	synthesis = RegexSynthesisAgent() if auto_regex else None
	if synthesis:
		print("Auto-regex synthesis is enabled.")

	print("[3/5] Running regex extraction…")
	regex_agent = RegexExtractionAgent(id_column=id_column, max_rows=max_rows)
	regex_frames: List[pd.DataFrame] = []
	for spec in tqdm(specs, desc="Regex vars", unit="var"):
		mapping = mappings.get(spec.variable)
		if not mapping:
			continue
		for file_path in tqdm(mapping.candidate_files, desc=f"Files for {spec.variable}", unit="file", leave=False):
			cols = mapping.columns_by_file.get(file_path, [])
			synth_patterns = None
			if synthesis is not None:
				import pandas as _pd
				from aurora.utils.io import read_csv_safely as _read
				_frame = _read(file_path, nrows=max_rows)
				if not _frame.empty:
					synth_patterns = synthesis.propose_column_patterns(_frame, [c for c in cols if c in _frame.columns])
			frame = regex_agent.extract_from_file(file_path, [spec], cols, synthesized_patterns=synth_patterns)
			if not frame.empty:
				regex_frames.append(frame)

	regex_merged = _merge_frames(regex_frames)
	regex_with_src = add_source_suffix(regex_merged, "regex")

	if regex_only:
		print("[4/5] Skipping LLM extraction (regex-only mode).")
		final = regex_merged
		metrics = compute_completion_metrics(regex_with_src)
	else:
		print("[4/5] Running LLM extraction…")
		client = AzureChatClient(temperature=temperature)
		if not client.enabled:
			print("Azure OpenAI is not configured (no env vars). LLM extraction will produce nulls.")
		llm_agent = LLMExtractionAgent(client=client, id_column=id_column, temperature=temperature, max_rows=max_rows)
		llm_frames: List[pd.DataFrame] = []
		for spec in tqdm(specs, desc="LLM vars", unit="var"):
			mapping = mappings.get(spec.variable)
			if not mapping:
				continue
			for file_path in tqdm(mapping.candidate_files, desc=f"Files for {spec.variable}", unit="file", leave=False):
				cols = mapping.columns_by_file.get(file_path, [])
				frame = llm_agent.extract_from_file(file_path, [spec], cols)
				if not frame.empty:
					llm_frames.append(frame)
			
		llm_merged = _merge_frames(llm_frames)
		llm_with_src = add_source_suffix(llm_merged, "llm")
		final = _coalesce(regex_merged, llm_merged)
		final_with_src = _coalesce(regex_with_src, llm_with_src)
		metrics = compute_completion_metrics(final_with_src)

	print("[5/5] Writing outputs…")
	save_chart_review_csv(final, output_dir)
	save_performance_json(metrics, output_dir)

	print("Done.")
	return metrics


def _merge_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
	if not frames:
		return pd.DataFrame()
	out = frames[0]
	for frame in frames[1:]:
		out = out.merge(frame, on="patient_id", how="outer", suffixes=("", "_dup"))
		dup_cols = [c for c in out.columns if c.endswith("_dup")]
		out = out.drop(columns=dup_cols)
	return out


def _coalesce(primary: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
	if primary.empty and fallback.empty:
		return pd.DataFrame()
	if primary.empty:
		return fallback
	if fallback.empty:
		return primary
	out = primary.merge(fallback, on="patient_id", how="outer", suffixes=("", "_llm"))
	for col in list(primary.columns):
		if col == "patient_id":
			continue
		llm_col = f"{col}_llm"
		if llm_col in out.columns:
			out[col] = out[col].fillna(out[llm_col])
			out = out.drop(columns=[llm_col])
	return out
