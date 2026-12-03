# LLM Judge Lab: 7 study notebooks

Hands-on POCs for an **LLM-as-a-judge / automated data-quality** technical lead role. Each notebook covers one responsibility from the job posting. Each one has concept explanations, runnable code, notes, "Try this" exercises and an "Interview angle" box.

| # | Notebook | You learn | Time |
|---|---|---|---|
| 01 | `01_rubric_judge.ipynb` | Rubric design, judge prompt, JSON output contract, logging, variants, self-consistency, judge biases | 2–3 h |
| 02 | `02_judge_validation.ipynb` | Confusion matrix, recall/precision on FAIL, Cohen's κ (by hand), human baseline, calibration, error and slice analysis, pre-registered thresholds, bootstrap CIs, onboarding decision, position bias (real MT-Bench data) | 4–6 h |
| 03 | `03_hybrid_pipeline.ipynb` | Transforms, schema and content validators, MinHash near-duplicates, routing, cheap→strong cascade, cost vs recall | 4–5 h |
| 04 | `04_sampling_vs_unit_level.ipynb` | Acceptance sampling, OC curves, hypergeometric maths, cost vs escaped-defects simulation, audit with Wilson CI | 2–3 h |
| 05 | `05_production_handoff.ipynb` | Config-as-code, Lambda handler, Bedrock batch input, CloudWatch metrics and alarms, golden-set CI gate, drift (p-chart + audit), runbook | 4–5 h |
| 06 | `06_data_classification_gate.ipynb` | Classification levels, labelled PII test set, Luhn/Verhoeff validation, redaction, pseudonymisation, log hygiene, certification page | 3–4 h |
| 07 | `07_bar_raiser_review.ipynb` | Design-doc template, reviewing a flawed design, review-comment craft, judge-builder rubric, LP stories, mock interview | 2–3 h |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```
Run the notebooks **in order**. Later notebooks reuse earlier outputs, and re-create them if they're missing. The first run downloads HelpSteer2 (about 25 MB) and MT-Bench judgments into `data/`.

## Mock judge vs real judge

Everything runs **without an API key**, using `MockJudgeClient` in `common.py`. It's a *simulated* judge with realistic flaws (noise, verbosity bias, overconfidence, occasional broken JSON). It peeks at hidden human scores to simulate verdicts, so **its numbers are made up, but the workflow is real**.

To use a real model on Amazon Bedrock:
```python
client = get_client("bedrock", model_id="<a model id enabled in your account>")
```
Also replace the placeholder prices in `common.PRICE_PER_MTOK`. Notebooks 05 and 06 keep AWS calls behind `DRY_RUN = True`.

## Files
- `common.py`: data loading, mock and Bedrock clients, cost table, gold rule
- `judgelib.py`: the reusable judge (rubrics v1/v2, prompt, schema, parser, runner), built step by step in notebook 01
- Created as you go: `outputs/`, `reports/` (your write-ups), `judges/`, `infra/`, `tests/`, `judge_config.yaml`, `RUNBOOK.md`

## Data licences
- HelpSteer2 (NVIDIA), CC-BY-4.0: https://huggingface.co/datasets/nvidia/HelpSteer2
- MT-Bench human judgments (LMSYS), CC-BY-4.0: https://huggingface.co/datasets/lmsys/mt_bench_human_judgments

## `executed_mock_run/`
The same 7 notebooks with their outputs already rendered (charts, tables) from one run with the mock judge. Use them to read along on any device, or to compare with your own run. Work in the clean notebooks in the main folder.
