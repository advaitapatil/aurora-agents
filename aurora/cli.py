import os
import json
import click
from dotenv import load_dotenv
from typing import Optional

from aurora.orchestrator.pipeline import run_pipeline


@click.group()
def main() -> None:
	"""AURORA CLI."""
	pass


@main.command("run")
@click.option("--data-dir", required=True, type=click.Path(exists=True, file_okay=False, dir_okay=True, readable=True, path_type=str), help="Root folder of clinical data (CSVs and text).")
@click.option("--variables-csv", required=True, type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True, path_type=str), help="CSV specifying variables to extract.")
@click.option("--output-dir", required=True, type=click.Path(file_okay=False, dir_okay=True, path_type=str), help="Directory to write outputs.")
@click.option("--id-column", required=False, type=str, default=None, help="Identifier column to join across files (e.g., patient_id). If omitted, AURORA will attempt to infer.")
@click.option("--temperature", required=False, type=float, default=0.0, help="LLM temperature for generation.")
@click.option("--regex-only/--no-regex-only", default=False, help="Force regex-only mode (skip LLM).")
@click.option("--max-rows", required=False, type=int, default=None, help="Optional cap on number of patients for a quick run.")
@click.option("--auto-regex/--no-auto-regex", default=False, help="Enable heuristic regex synthesis per column.")
def run(data_dir: str, variables_csv: str, output_dir: str, id_column: Optional[str], temperature: float, regex_only: bool, max_rows: Optional[int], auto_regex: bool) -> None:
	"""Run the end-to-end chart review pipeline."""
	load_dotenv()
	os.makedirs(output_dir, exist_ok=True)

	result = run_pipeline(
		data_dir=data_dir,
		variables_csv=variables_csv,
		output_dir=output_dir,
		id_column=id_column,
		temperature=temperature,
		regex_only=regex_only,
		max_rows=max_rows,
		auto_regex=auto_regex,
	)

	click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
	main()
