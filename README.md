## AURORA: Agentic Unstructured Record Orchestration & Retrieval for Abstraction

AURORA automates clinical chart review using a hybrid pipeline:
- Structure inference over arbitrary CSV folders
- Regex extraction with optional auto-regex synthesis
- LLM extraction via Azure OpenAI for semantic fields
- Provenance and performance metrics (regex vs LLM)

### Requirements
- Python 3.9+ (tested on 3.9–3.12)
- macOS/Linux/WSL recommended

### Install

1) Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

3) Install AURORA package (adds the `aurora` CLI)
```bash
pip install -e .
```

If you prefer not to install the CLI, you can always run:
```bash
python -m aurora --help
```

### Configure Azure OpenAI (optional; required for LLM steps)
Set environment variables (or create a `.env` in the project root):
- `AZURE_OPENAI_ENDPOINT` (e.g., `https://<your-resource>.openai.azure.com`)
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_DEPLOYMENT_NAME` (chat model deployment name, e.g., a `gpt-4o-mini` or `gpt-4o` compatible deployment)
- `AZURE_OPENAI_API_VERSION` (e.g., `2024-02-15-preview`)

Without these, AURORA runs fully in regex-only mode and skips LLM calls gracefully.

### Inputs
- `--data-dir`: Root folder containing CSV files (recursively scanned). AURORA is schema-agnostic.
- `--variables-csv`: A CSV specifying variables to extract with columns:
  - `variable` (required)
  - `description` (optional)
  - `regex_hint` (optional; overrides auto-regex)
  - `required` (optional bool)
- `--id-column`: Identifier column to align/join rows (e.g., `patient_id`). If omitted, AURORA tries to infer (e.g., `patient_id`, `subject_id`, `mrn`, etc.).

### CLI usage
```bash
aurora run \
  --data-dir /path/to/data \
  --variables-csv /path/to/variables.csv \
  --output-dir ./outputs \
  --id-column patient_id \
  --auto-regex \
  --temperature 0
```
Flags:
- `--regex-only`: Skip LLM completely (useful for offline runs)
- `--auto-regex`: Enable per-column regex synthesis (data-driven patterns)
- `--max-rows N`: Limit rows for quick prototyping
- `--temperature`: LLM temperature (default 0.0)

### What the pipeline does
1. Scans `--data-dir` for CSVs; fuzzy-maps requested variables to candidate files/columns
2. Optionally synthesizes per-column regex patterns from sampled data
3. Extracts values with regex (using `regex_hint` → synthesized → small defaults)
4. If not `--regex-only`, fills remaining gaps via Azure OpenAI
5. Produces outputs:
   - `chart_review.csv`: Completed abstraction with `patient_id` + variables
   - `performance.json`: Completion rates via regex vs LLM and overall

### Progress output
- Prints variable→file/column mappings before extraction.
- Shows progress bars for regex and LLM stages (per variable and per file).
- Clear notice if Azure is not configured; LLM step will return nulls but pipeline still completes.

### Synthetic datasets and test cases
The repo includes a `data/synth` folder with multiple CSVs to exercise different parts of the pipeline:
- `demographics.csv`: `patient_id`, `age`, `sex`
- `labs.csv`: `hdl`, `ldl`
- `notes.csv`: free-text fields with `smoking_status`, `diabetes_text`
- `vitals.csv`: `bp` (e.g., `120/80 mmHg`) and `hr` (e.g., `74 bpm`)
- `meds.csv`: free-text `medications`
- `imaging.csv`: free-text `imaging_report`

And several variable spec files:
- `variables.csv`: basic variables (age, sex)
- `variables_llm.csv`: adds `hdl` (good for auto-regex synthesis)
- `variables_llm2.csv`: adds semantic fields (`smoking_status`, `diabetes`) from notes
- `variables_llm3.csv`: comprehensive demo incl. BP parsing, medications list, imaging signal

Run the following to validate each scenario:

1) Basic regex-only
```bash
aurora run \
  --data-dir data/synth \
  --variables-csv data/synth/variables.csv \
  --output-dir outputs/synth_basic \
  --id-column patient_id \
  --regex-only
```

2) Regex with auto-regex (extracts `hdl` from labs)
```bash
aurora run \
  --data-dir data/synth \
  --variables-csv data/synth/variables_llm.csv \
  --output-dir outputs/synth_auto \
  --id-column patient_id \
  --auto-regex \
  --regex-only
```

3) Regex + LLM semantic extraction (notes → smoking/diabetes)
```bash
aurora run \
  --data-dir data/synth \
  --variables-csv data/synth/variables_llm2.csv \
  --output-dir outputs/synth_llm2 \
  --id-column patient_id \
  --temperature 0
```

4) Comprehensive run (vitals, meds, imaging + auto-regex + LLM)
```bash
aurora run \
  --data-dir data/synth \
  --variables-csv data/synth/variables_llm3.csv \
  --output-dir outputs/synth_llm3 \
  --id-column patient_id \
  --auto-regex \
  --temperature 0
```

Each run writes `chart_review.csv` and `performance.json` under the chosen `--output-dir`.

### Generalization to new datasets
- AURORA is directory- and schema-agnostic for CSVs:
  - Recursively discovers files
  - Fuzzy-matches columns
  - Infers IDs if not provided
  - Auto-regex synthesizes per-column patterns when hints are absent
  - LLM fallback handles semantic extraction across diverse schemas

### Troubleshooting
- `zsh: command not found: aurora`: ensure venv is active and run `pip install -e .`, or use `python -m aurora`.
- Azure errors or missing credentials: verify `.env` values and your Azure deployment name/API version.
- Dependency clash with HTTP client: this repo pins `httpx`/`httpcore`/`h11` versions known to work with the OpenAI SDK.

### Notes
- Currently supports CSV files. Extend loaders in `aurora/utils/io.py` for TSV/XLSX if needed.
- Results include provenance-aware metrics. Values in `chart_review.csv` are coalesced to prefer regex, then LLM.
