# Product backlog: evidence-backed agriculture copilot

**Source:** [architecture and evaluation roadmap](architecture-and-evaluation-roadmap.md)

**Target role:** Applied AI / AI platform engineer

**Constraints:** model/evaluation APIs under $100/month ($90 operational ceiling); no paid runs or deployment in this sprint; CD remains disabled.

## Product goal and ordering

Deliver one reproducible workflow that connects a field question to authorized measurements, verified agronomy sources, deterministic calculations and an explainable answer or clarification. Demonstrate its value through reviewed benchmarks, traces, quality/cost experiments and a small user study.

Priority is ordered by dependency and risk: evaluation integrity → reproducible runtime/data → shared evidence contracts → measured retrieval → calibrated judging → bounded adaptation → field validation → portfolio release. Existing CI and frozen v1 test data are preserved.

Statuses: **Ready** means implementable without missing external inputs; **In progress** means actively being implemented; **Blocked** names a dependency; **Done** requires linked implementation and passing acceptance checks. Story points are relative effort, not days. Unreviewed synthetic examples never satisfy a human-review dependency.

## Epics and deliverables

| Epic | Product outcome | Roadmap PRs | Priority |
| --- | --- | --- | --- |
| E01 — Evaluation integrity | Reports distinguish measured scores, missing data and evaluator failures. | 02 | P0 |
| E02 — Reproducible runtime | Test/runtime/evaluation profiles and a real image smoke build work. | 01 | P0 |
| E03 — Shared evidence path | API, CLI and providers preserve evidence and configuration. | 03–04 | P0 |
| E04 — Reproducible knowledge | PDF/Markdown inventory and index provenance agree. | 05 | P0 |
| E05 — Reviewed benchmark | References, relevance judgments and split governance support valid comparisons. | 06 | P0 |
| E06 — Traceable execution | Requests and evaluations can be diagnosed end to end. | 07 | P1 |
| E07 — Calibrated semantic evaluation | Explicitly configured judges agree sufficiently with expert labels. | 08–09 | P1 |
| E08 — Measured retrieval | Choose chunking, embeddings and reranking through local experiments. | 10 | P1 |
| E09 — Useful abstention and adaptation | Additional calls improve useful task success within budget. | 11 | P1 |
| E10 — Security and resilience | Scope, sessions, tools and retries remain correct under faults. | 12 | P1 |
| E11 — Validated field evidence | Satellite measurements and image-assisted explanations have independent checks. | 13 | P1 |
| E12 — Inspectable portfolio release | Public demo, benchmark, architecture decisions and case study show engineering judgment. | 14 | P1 |

## Prioritized stories

| ID | Story / user value | Points | Dependency | Status |
| --- | --- | --- | --- | --- |
| EV-01 | As an engineer, I can trust ranking and pairing mathematics rather than misleading metric gains. | 3 | None; stdlib-only slice can precede runtime overhaul. | Done |
| EV-02 | As a reviewer, I can distinguish exact citation/numeric evidence matches from coincidental substrings. | 3 | EV-01 | Done |
| EV-03 | As a reviewer, I see explicit DeepEval errors/inapplicable metrics instead of fabricated neutral scores. | 3 | None; stub-based tests incur no API costs. | Done |
| EV-04 | As a release reviewer, I can reject incompatible, incomplete or unmatched evaluation baselines. | 5 | EV-01, EV-02 | Done |
| RT-01 | As a contributor, I can reproduce the real runtime and isolated evaluation environment from locked profiles. | 5 | None | Done |
| RT-02 | As an operator, I know the production image initializes the intended provider and real embedding path. | 5 | RT-01 | Done: image/client initialization and separate real-model retrieval smoke; no live generation claim |
| API-01 | As a client, I receive source IDs and my requested retrieval depth is respected. | 5 | Contract inventory | Done |
| API-02 | As an operator, models/indexes are shared safely instead of loaded per HTTP request. | 5 | API-01, RT-01 | Done |
| API-03 | As an experimenter, I can compare local and managed generators with identical packed evidence. | 8 | API-01, API-02 | Done: shared prompt/evidence contract; paid model comparison remains separate |
| ING-01 | As a contributor, I can inventory and ingest PDFs and Markdown through one documented path. | 5 | RT-01 | Done |
| ING-02 | As a reviewer, content changes invalidate an ingest-time index manifest, including Markdown/same-size edits. | 5 | ING-01 | Done |
| DATA-01 | As an annotator, I have a source-rights inventory, dataset card and unambiguous annotation instructions. | 3 | Corpus selection | Blocked: rights review; draft inventory/card/guide implemented |
| DATA-02 | As an experimenter, I have 60–100 reviewed dev cases and a pooled retrieval core. | 8 | DATA-01, ING-02 | Blocked: expert/language review |
| DATA-03 | As a reviewer, I can inspect v2 grouping, adjudication and untouched release-test governance. | 5 | DATA-02 | Blocked: reviewed data; split/approval validator implemented |
| OBS-01 | As an engineer, one request ID links route, retrieval, tools, generation, errors and token usage. | 5 | API-01 | Done: shared HTTP/CLI and field-tool spans |
| OBS-02 | As a reviewer, I can open a privacy-safe trace and export portable evaluation records. | 3 | OBS-01 | Done: metadata-only export and private judge records |
| JUDGE-01 | As an evaluator, I can run a versioned DeepEval adapter with explicit model/mode and complete records. | 5 | EV-03, RT-01, OBS-01 | Done: real SDK exercised with fake judgments; no calibration claim |
| JUDGE-02 | As a budget owner, I can reserve/cap per-run spending atomically and reuse version-correct cached judgments. | 5 | JUDGE-01 | Done: atomic reservations, settlement, cache and opt-in runner; zero paid calls |
| JUDGE-03 | As an agronomy reviewer, I can audit ≥100 human labels and judge agreement by language/risk. | 8 | DATA-02, JUDGE-01 | Blocked: human reviewers |
| JUDGE-04 | As a reader, I see legacy heuristic calibration labeled accurately; genuine aggregate PPI is optional research. | 3 | EV-03, JUDGE-03 for PPI research | Done: legacy heuristic labeled; statistical implementation deferred |
| RET-01 | As an engineer, I can reproduce BM25/dense/hybrid/reranker and oracle-context comparisons. | 5 | DATA-02, EV-04, API-03 | Blocked: baseline contracts/data |
| RET-02 | As a user, packed context retains relevant evidence within a tested token budget. | 5 | RET-01 | Blocked: measured relevance baseline; whole-span budget enforcement implemented |
| RET-03 | As a multilingual user, model/chunking changes are supported by language-sliced quality/cost results. | 8 | RET-01, JUDGE-03 | Blocked: reviewed comparisons |
| AG-01 | As a user, missing evidence yields a useful clarification or abstention instead of unsupported precision. | 5 | RET-02, JUDGE-03 | Blocked: calibrated sufficiency; empty evidence/invalid ID abstention and dose escalation implemented |
| AG-02 | As a platform engineer, one bounded adaptive branch has explicit stopping/call/cost limits. | 5 | AG-01, JUDGE-02 | Blocked: baseline and budget controls |
| SEC-01 | As a farm user, wrong-session, wrong-farm, stale and injected evidence cannot silently redirect the task. | 8 | API-01, OBS-01 | In progress: scope/session/stale-worker regressions; comprehensive model-driven injection faults remain |
| OPS-01 | As an operator, timeouts, cancellation, retry/idempotency and cold/warm load results are documented. | 5 | API-02, OBS-01 | In progress: lifecycle/admission/error tests; representative load/cancellation work remains |
| GEO-01 | As a reviewer, I can compare raster math/masks/provenance against independent matched real-field evidence. | 8 | DATA-01; consented fields/product access | Blocked: external reference data |
| GEO-02 | As a user, imagery-assisted explanations add supported spatial value over metrics-only chat. | 5 | GEO-01, JUDGE-03 | Blocked: geospatial/expert validation |
| CI-01 | As a maintainer, I can manually run trusted, budgeted semantic evaluations without enabling CD. | 5 | JUDGE-02, EV-04 | In progress: offline SDK workflow and opt-in local paid runner; paid CI requires protected credentials/persistent ledger |
| DEMO-01 | As a recruiter, I can reproduce a benchmark and inspect a short evidence-backed workflow demo. | 5 | RET-01, OBS-02 | Blocked: reproducible baseline |
| DEMO-02 | As an AI manager, I can inspect user-study outcomes, trade-offs, negative results and remaining risks. | 5 | DEMO-01; consenting users | Blocked: study participants |

## Sprint 1: evaluation integrity

**Goal:** establish honest baseline scoring without new paid dependencies, model calls, dataset edits or deployment. RT-01 can proceed afterward; this independent scoring slice does not require a production environment overhaul first.

### EV-01 — Ranking and paired statistics

Acceptance criteria:

- nDCG uses conventional rank-one `log2(2)` discount; hand-computed non-ideal rankings match.
- Duplicate retrieved IDs cannot inflate nDCG beyond 1; invalid cutoffs are rejected.
- Paired comparisons reject unequal sample counts and non-finite values; optional explicit case IDs must match in order and be unique.
- Existing function import paths remain usable; semantic changes are versioned in reports.

### EV-02 — Evidence matching proxies

Acceptance criteria:

- Citation matching uses whole identifiers, not substrings (`doc-1` cannot match `doc-10`).
- Numeric text-support comparison uses complete values and units; `5 mm` is not supported by `50 mm`, `5 cm`, or unrelated bare `5`.
- Equivalent formatting such as `5.0 mm`/`5 mm` and decimal-comma values is recognized; conversions and semantic correctness are not claimed.
- Documentation calls these lexical proxies, not citation entailment, arithmetic validation or agronomic correctness.

### EV-03 — DeepEval result integrity

Acceptance criteria:

- Both existing factory entry points retain their import paths.
- Failed/invalid metric results have `status=error`, `score=null` and a reason.
- Missing expected references make reference-dependent metrics `not_applicable` without calling them.
- Successful scores have explicit `status=ok`; zero is a valid score and NaN is not.
- Stub metrics cover success, exceptions, invalid results and missing references; tests do not install DeepEval or make model calls.
- Legacy custom-judge defaults/fallback calibration remain tracked under JUDGE-01/JUDGE-04, not described as fixed by this story.

### EV-04 — Versioned reports and safe gates

Acceptance criteria:

- Run/static artifacts identify metric semantics and input provenance; aggregate metrics show denominators and inapplicable results as null, not perfect scores or fabricated zero quality.
- Unknown/duplicate case IDs and invalid run records are rejected rather than silently skipped.
- Retrieval metrics exclude unanswerable/unlabeled tasks; graded label 0 does not become a relevant passage.
- Reports include nDCG when judgments exist and render missing metrics safely in Markdown.
- Regression gates reject legacy/incompatible versions, empty/mismatched evaluation populations and missing required measurements before checking numeric deltas.
- Sample-run output remains a smoke test, not evidence of system quality; tracked legacy reports are not silently overwritten.

## Definition of ready / done

A story is ready when its inputs, public contracts, acceptance checks and external dependencies are identified. Domain/judge calibration stories also require reviewers, source rights and a sampling plan. Paid work requires an explicit run budget; no live spend is included in this sprint.

A story is done when implementation is reviewable, acceptance tests pass, relevant regressions pass, compatibility/metric migrations are documented and the status links to actual evidence. A green unit test does not satisfy expert review, production integration or real-field validation.

## Execution record

- Sprint 1 implementation: EV-01 through EV-04 completed. See
  [metric/report tests](../tests/test_evaluation_integrity.py),
  [DeepEval compatibility tests](../tests/test_evaluation_results.py),
  [metric implementation](../eval/metrics.py), [report/gate implementation](../eval/run_eval.py),
  and [shared metric outcomes](../src/utils/evaluation_results.py).
- Metric semantics are versioned as **2.0**. [Migration instructions](../eval/README.md#metric-version-20-and-migration)
  explain null measurements, exact matching, reference-dependent metrics and baseline regeneration.
- Validation: 65 focused acceptance tests pass; the full `scripts/ci.sh` run on
  Python 3.12 with PostgreSQL 16 passes **186 tests**, with 4 existing live/model
  tests deselected. All 4 curated farm-evaluation checks pass; compilation and
  `git diff --check` pass. No paid judge calls,
  model downloads, dataset relabeling or deployment were performed.
- External prerequisites remain open: reviewer access, source redistribution review, consented fields and user-study participants.
- Sprint 2 delivers the runtime, evidence, ingestion, observability and judge infrastructure described below.

## Sprint 2: implemented engineering foundation

**Delivered:** RT-01/02, API-01/02/03, ING-01/02, OBS-01/02 and
JUDGE-01/02/04. Together with Sprint 1, **16 of 32 stories** are done. These are
engineering acceptance results, not a reviewed agronomy benchmark.

| Area | Implementation and acceptance evidence |
| --- | --- |
| Reproducible profiles | [Profiles and locks](../requirements/), [runtime guide](runtime-profiles.md), [lock script](../scripts/lock_requirements.sh). Runtime image, CI, evaluation and full local profiles were installed; full local imports and real-model retrieval were exercised. |
| Production initialization | [Image](../Dockerfile), [offline image smoke](../scripts/smoke_runtime.py), [real local integration smoke](../scripts/smoke_local_rag.py). The default image runs read-only without a network, initializes a real Bedrock client with fake credentials and executes authenticated deterministic irrigation. The separate CPU check ingests a temporary PDF and Markdown file, embeds with the configured multilingual model, stores in Chroma, retrieves/reranks and rejects edited-corpus provenance. Neither check generates an answer using a live LLM. |
| Shared evidence and lifecycle | [Query service](../src/application/services/query_service.py), [contracts](../src/core/entities/evidence.py), [runtime adapters](../src/infrastructure/query_runtime.py), [shared CLI](../src/adapters/cli/query.py), [acceptance tests](../tests/test_query_service.py). Tests verify sources/top-k, identical packed prompts, one-time initialization under concurrency, stateless legacy HTTP calls, shutdown, admission limits and safe provider failures. |
| Corpus/index provenance | [Canonical ingest](../src/ingest.py), [manifest v2](../src/utils/index_manifest.py), [provenance tests](../tests/test_index_provenance.py). Full file hashes cover PDF/Markdown, same-size edits, metadata and code/configuration. Parsing/build failures cannot publish a valid new manifest; query-time creation is removed. A reset is fail-closed, not a zero-downtime index swap. |
| Request diagnostics | [Tracing](../src/utils/tracing.py), [metadata exporter](../eval/export_trace.py), [export tests](../tests/test_trace_export.py). Context-local trace/parent IDs cover HTTP, query, tool and generation stages, including failures and usage. Export drops free text and unknown attributes; errors do not automatically record exception text through OpenTelemetry. A deployed OTel collector/dashboard remains future integration work. |
| Judge correctness and cost | [SDK adapter](../eval/adapters/deepeval_adapter.py), [budget ledger](../eval/budget.py), [opt-in runner](../eval/run_judge.py), [budget tests](../tests/test_evaluation_budget.py), [runner tests](../tests/test_judge_runner.py). SQLite transactions cap concurrent reservations; unknown calls retain their charge bound; overruns halt new calls. Exact request/configuration caches include trial namespaces. No cloud-wide spending guarantee or judge calibration is claimed. |
| Real SDK compatibility | [SDK smoke](../scripts/smoke_evaluation.py), [manual workflow](../.github/workflows/evaluation.yml). DeepEval 4.3.7 executes seven schema-driven fake judge calls, reuses the exact cache and skips recall without a reference. Zero provider API calls; fake scores are never reported as model performance. |
| Data review preparation | [Dataset card](../src/evaluation_data/v2/dataset-card.md), [annotation guide](../src/evaluation_data/v2/annotation-guide.md), [rights inventory generator](../eval/source_inventory.py), [split validator](../src/evaluation_data/validate_v2.py), [validator tests](../tests/test_dataset_v2.py). Draft infrastructure exists; no approved cases, reviewer identities, field consent or source rights were invented. |
| Honest legacy labels | Retained `PPICalibrator`/legacy arguments and fields remain import-compatible, with `legacy_affine_heuristic` and `ppi_validated: false`. Summary labels and documentation no longer present the transform as genuine PPI. |

### Remaining acceptance work

- **DATA-01/02/03, JUDGE-03, GEO-01/02:** blocked by source-rights review,
  agronomist/language review and consented reference fields. The owner explicitly
  confirmed those reviewers/data are unavailable and these stories must remain
  blocked. Metadata validation never substitutes for human verification.
- **RET-01/02/03 and AG-01/02:** run controlled retrieval/oracle-context
  comparisons and calibrate sufficiency before choosing model/chunking changes or
  enabling adaptive branches. Current prompt packing and safe fallback rules do
  not establish relevance retention or useful-task success.
- **SEC-01:** expand the existing cross-farm/session/stale-worker and policy
  regressions into a model-driven adversarial evidence/tool suite. A valid source
  ID and an instruction to ignore injected text do not establish injection safety.
- **OPS-01:** measure cold/warm behavior on representative indexes and hardware,
  exercise disconnect/cancellation under load and define provider retry/deadline
  semantics. Admission is bounded; active synchronous GPU calls are not forcibly
  cancelled. The toy real-model smoke is not a load benchmark.
- **CI-01:** paid GitHub runs need a protected trusted environment, least-privilege
  credentials, an explicitly authorized run budget and a persistent shared ledger
  that survives failures. The manual checked-in workflow is offline only and
  receives no credentials. Do not reset/upload the private budget cache to make
  this appear complete.
- **DEMO-01/02:** publish a quality benchmark and user-study case study only after
  the reviewed-data and participant dependencies are met. The engineering demo
  may be shown with explicit unvalidated-domain labels.

CD remains disabled. The frozen v1 dataset and tracked legacy evaluation reports
are unchanged. Dependency/model downloads and CPU integration checks incurred no
model API spending.

### Verification record — December 19, 2026

- Full `scripts/ci.sh` with Python 3.12 and disposable PostgreSQL 16:
  **241 tests passed**, 4 existing live/model tests deselected; compilation,
  dependency compatibility, static inventory and all **4 farm checks** passed.
- Built the final default production image; its network-disabled, read-only
  smoke passed, including real Bedrock SDK initialization with fake credentials.
- Installed the full locked local profile. The real multilingual embedder,
  Chroma, hybrid retrieval and configured cross-encoder passed with two temporary
  PDF/Markdown sources. Repeated the check with cached weights and the model hub
  offline; it passed. This is an integration check on toy data, not a benchmark.
- Installed the isolated evaluation lock. DeepEval **4.3.7** completed its
  schema/cache contract check using **7 fake judge calls**, **0 provider calls**.
- `actionlint` passed. Direct audits of every pinned dependency in the CI and
  default runtime locks found no known vulnerabilities at verification time.
- Generated a draft inventory of **3,639 sources**; every source remains
  unreviewed with public release disabled. No reviewed dataset was manufactured.
- `git diff --check` passed. No deployment, paid API evaluation, human-label
  claim or change to frozen v1 data was made.
