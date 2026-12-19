# Evaluation harness (P0.3)

## Commands

```bash
make eval          # static baseline (always works, no deps)
python eval/run_eval.py --static
python eval/run_eval.py --static --output-dir .ci-reports/static-eval
python eval/run_eval.py --run eval/sample_run.json --split dev
python eval/run_eval.py --run eval/sample_run.json --split dev --output-dir .ci-reports/reference-run
python eval/run_eval.py --run run.json --split dev --gate .ci-reports/reference-run/report.json
```

## Judge policy (G5 fix)

- **Primary (checked in): proxy metrics in `eval/metrics.py`** — deterministic, stdlib-only,
  computed from a run file. They are labelled `proxy_*` and are NOT faithfulness.
- **Secondary (offline): a different, stronger judge** (API model allowed per owner decision),
  run manually on samples; never the `llama3.2:3b` generator itself.
- **Calibration:** before any automated judge drives a decision, calibrate on ≥100
  human-labelled items and report agreement (P2). The generator's own
  `_estimate_confidence` MUST NOT be reported as a quality number (see AUDIT.md A3/A4).

## Run-file format

```json
[{"id": "v1-001", "answer": "... [Source: doc.pdf]",
  "retrieved_ids": ["abc123", "..."], "evidence_texts": ["..."],
  "relevant_ids": ["..."], "graded_relevance": {"abc123": 2},
  "latency_ms": 1234, "abstained": false}]
```

`relevant_ids`/`graded_relevance` enable Recall/MRR/nDCG; without them the report
covers generation proxies + slices only. Slices always reported: language, intent
(+ region/crop/numeric/answerable when run entries carry them).

## Statistics (R1)

All means carry bootstrap 95% CIs (`n_boot=2000`, seed 42). A/B uses paired
difference CIs (`paired_diff_ci`); fix the decision rule BEFORE running (R1/R2).


## Metric version 2.0 and migration

Sprint 1 of the [product backlog](../docs/product-backlog.md) implements evaluation
integrity before paid judging or retrieval experiments. Version 2.0 changes:

- nDCG uses the standard rank-one discount and prevents duplicate-ID gains.
- Citation proxies match complete IDs exactly; substring matches no longer count.
- Numeric support compares complete decimal values and known units, normalizing
  equivalent decimal formatting and `m³`/`m3`. It does not perform conversions,
  validate arithmetic, verify periods/fields, or establish semantic support.
- Empty samples / answers without numeric claims have a null measurement, not a
  fabricated zero or perfect score. Report aggregates include `n`, `n_total` and
  `status`. Unanswerable/unlabeled cases are excluded from retrieval metrics;
  grade 0 is not a relevant passage.
- Unknown/duplicate case IDs, unsuccessful records, contradictory relevance labels
  and invalid field types are rejected instead of silently reducing the run.
- Paired statistics reject unequal sample counts and non-finite values. Supply
  both optional `case_ids_a` / `case_ids_b` lists to validate identity and order;
  existing positional arguments remain supported.

Run reports include `metric_version`, case IDs, per-metric populations and SHA-256
hashes of the input run, gold split and retrieval judgments. These identify the
scored artifacts; they do not yet provide a full ingest/model/prompt manifest.

Regression gates require **run reports**, identical metric versions, split,
question population, dataset and relevance judgments, and complete measurements
for the same applicable cases. A static inventory is not a scored baseline. Old
unversioned reports are rejected: rerun both systems using the new scorer into
separate output directories. Do not compare a v1 mean directly to a v2 mean or
silently overwrite the checked-in legacy reports. Model-produced run files must
still be collected through a controlled experiment; a sample-run smoke report is
not evidence of application quality.

Both legacy DeepEval factories keep their public entry points, but per-metric
results now add `status`. `error` and `not_applicable` have `score: null`.
Reference-dependent precision/recall metrics are skipped when no expected output
is supplied. Callers must filter by `status == "ok"` and report evaluation
coverage; they must not average nulls as zeros or replace them with 0.5.
These changes do not calibrate the legacy custom judges, validate PPI, or select an
independent judge model. Those stories remain open in the backlog.

## Explicit judges, budgets and SDK checks

Install `requirements/evaluation.lock` in a separate Python 3.12 environment.
Run `python scripts/smoke_evaluation.py` to exercise the actual DeepEval SDK with
fake schema-driven judge responses. The manual `Evaluation SDK contract`
workflow does the same. This test makes zero provider calls and measures no
application quality.

The new `eval.adapters.deepeval_adapter` is an opt-in alternative to the retained
legacy factories. It requires an explicit model ID/revision, rubric version,
pricing snapshot, output limit, timeout and transport. It evaluates the exact
`packed_evidence`, records the SDK version and input hash, and emits null/error
outcomes. Context recall remains inapplicable without a reviewed reference.
Every report says `calibrated: false`; human agreement studies remain blocked.

`python -m eval.run_judge --help` describes the paid runner. It refuses execution
without `--allow-paid`. An authorized run must supply JSONL records, a judge
configuration JSON matching `JudgeConfig`, a unique run ID, a run cap, a shared
SQLite ledger, a region, an output path and a trial namespace. Each record needs
`id`, `question`, `answer`, exact `packed_evidence` strings and
`data_classification: "public_or_consented"`; optional `expected_output` must be
a reviewed reference. This classification is an operator assertion, not automatic
consent verification. No paid run is authorized or performed by this implementation.

Prices are operator-supplied USD per million input/output tokens, with a recorded
pricing date. Verify them against the chosen model before any authorized run;
there are no guessed production prices. All paid workers must use the same
persistent ledger. The default monthly limit is $90 and cannot exceed $90.
Atomic reservations enforce both run and month caps before each internal judge
call. Unknown/failed calls retain their reservation; actual overruns halt new
calls pending reconciliation. The ledger limits this runner, not an entire cloud
account, and depends on correct prices and provider usage. Never reset it to
evade a ceiling. Bedrock judge transport disables hidden SDK retries.

Cache keys cover exact prompts, response schemas, judge/rubric/pricing revisions,
generation settings and a trial namespace. Reuse a namespace for reproducible
retries; use distinct namespaces for independent stochastic trials so cache hits
do not masquerade as repeated measurements. Reports and ledger files are created
with private permissions; keep them out of source control. The cache stores judge
responses, which can contain evidence excerpts. Do not upload it as a public CI
artifact. The checked-in manual workflow handles only fake public fixtures.

For a metadata-only trace export:

```bash
python -m eval.export_trace --source logs/traces/trace.jsonl \
  --trace-id SERVER_REQUEST_ID --output .ci-reports/trace-export.jsonl
```

The exporter selects one request, validates IDs/stages, and retains only typed
counts and enum attributes. It drops questions, evidence text, source paths,
arbitrary strings and error messages. Inspect any proposed public artifact before
publishing; metadata-only traces do not provide a semantic quality benchmark.

The retained `PPICalibrator` name and legacy arguments remain compatible, but
reports label its adjustment `legacy_affine_heuristic` and `ppi_validated: false`.
It does not implement aggregate prediction-powered inference or validated
per-answer confidence intervals.
