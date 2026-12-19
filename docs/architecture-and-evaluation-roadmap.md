# Architecture and evaluation implementation plan

**Research reviewed:** December 18, 2026

**Repository baseline:** `c0f464b`

**Status:** implementation started; [product backlog](product-backlog.md) records delivered stories and evidence. Remaining roadmap items are proposed work, not measured improvements.

**Audience:** applied AI / platform engineering portfolio, with evidence suitable for AI managers and technical recruiters

## 1. Recommended direction

Build an **evidence-backed, multilingual agriculture copilot** that can answer agronomy questions, explain deterministic calculations, and connect satellite changes to dated measurements. Its strongest differentiator should be an auditable engineering and evaluation process: source provenance, calibrated evaluation, reproducible experiments, tenant isolation, and measured cost/quality trade-offs.

Prioritize one coherent workflow: a user asks about a field, the system retrieves the relevant measurements and agronomy references, computes required quantities through validated tools, and returns a supported explanation or a useful clarification. Keep broader specialist demonstrations, but establish depth in irrigation and scouting first.

The central research question is:

> Can evidence-aware routing, multilingual hybrid retrieval, and deterministic tools improve the rate of useful, supported agriculture answers over a simple RAG baseline, within an explicit latency and cost budget?

Do not make hiring or agronomic-impact promises. A stronger portfolio outcome is a public report that honestly answers that question, including negative results.

### Planning assumptions

- One engineer, roughly 25–30 hours/week for the full 12-week plan, plus roughly 50–80 hours of agronomist and Arabic/Darija review across the full program. Calendar estimates are illustrative; reviewer availability is a critical dependency.
- User-selected budget: **under $100/month for model APIs and evaluation**. Use a $90/month hard ceiling, manually approved paid runs, cached judgments, and local/replayed demos. This excludes AWS hosting, GPU rental, imagery acquisition, and human annotation costs. No spending is authorized by this plan.
- Preserve HTTP/CLI entry points and public contracts; add versioned fields or optional features with compatibility tests. Retain the existing frozen v1 test split. Keep CD disabled.
- A 4-week, 40–60-hour starter scope is included below. If expert review is unavailable, label the release as an engineering demonstrator with unvalidated agronomy, and do not claim human-calibrated correctness.

## 2. What the repository already has—and the gaps to close

These findings describe baseline `c0f464b`, not the evolving implementation or a production load test. The [product backlog](product-backlog.md) tracks fixes; Sprint 1 addresses metric/report and DeepEval outcome integrity.

| Finding | Evidence | Why it matters | Priority |
| --- | --- | --- | --- |
| Good starting structure: domain contracts, deterministic agriculture services, separate satellite worker, authenticated API, CI and disabled CD. | [services](../src/agents/agriculture/services.py), [farm services](../src/application/services/farm_monitor.py), [CI](../.github/workflows/ci-cd.yml) | Build on the existing boundaries rather than replacing the whole stack. | Preserve |
| Bedrock `/query` sends the question directly to generation; the local path performs retrieval. | [API composition](../src/api/app.py), [providers](../src/api/providers.py) | Provider comparisons currently compare different systems, not just different generators. | P0 |
| The local API constructs `PrecisionAgricultureRAG()` inside each ordinary query; `LocalProvider` keeps only answer text from a result dictionary. The HTTP response therefore loses local retrieval citations, and the accepted `top_k` is not passed through that adapter. | [API](../src/api/app.py), [LocalProvider](../src/api/providers.py), [models](../src/api/models.py) | Cold-start overhead, missing evidence at the public boundary, and configuration that does not govern the actual run. | P0 |
| DeepEval wrappers exist, but metric errors are assigned score `0.5`; precision/recall are attempted even when `expected_output` may be absent. | [legacy evaluator](../src/utils/evaluator.py), [application evaluator](../src/application/evaluation/rag_eval.py) | Failures can look like measured quality. Missing references must mean unsupported/inapplicable evaluation, not a neutral score. | P0 |
| Custom judges default to generation configuration; heuristic overlap can substitute for claim verification. | [agentic evaluator](../src/application/evaluation/agentic_eval.py) | A self-judge or word-overlap fallback is not independent quality evidence. | P0 |
| `PPICalibrator` applies an affine score adjustment and residual interval. | [calibrator](../src/application/evaluation/agentic_eval.py) | This is not an implementation of the aggregate PPI estimator described in the cited statistical research. Do not market its outputs as statistically valid PPI. | P0 |
| The gold set has 106 items: 72 EN, 12 FR, 10 AR, 8 Latin Darija, 4 Arabic Darija. All carry pending review statuses. v1 dev/test sizes are 79/27; test contains no Arabic-script Darija examples. | [data](../src/evaluation_data/), [review status](../src/evaluation_data/CHANGELOG.md) | Current multilingual test coverage and domain validation are insufficient for strong performance claims. | P0 |
| Default ingestion scans PDFs, whereas semantic re-ingestion supports PDFs and Markdown. The checked-in corpus includes 48 PDFs and 3,591 primary-KB Markdown files. | [ingest](../src/ingest.py), [processor](../src/document_processing/processor.py), [semantic chunker](../src/document_processing/semantic_chunker.py) | The corpus present on disk is not necessarily the corpus indexed by a particular command. | P0 |
| The index manifest uses PDF names/sizes and sampled metadata; it can create a baseline on the first query and does not content-hash all Markdown. | [manifest](../src/utils/index_manifest.py) | Retrieval experiments and stale-index protection need an ingest-time, content-addressed artifact manifest. | P0 |
| There are hybrid search, reranking, graph and query-expansion implementations, but no curated chunk relevance judgments. | [retrieval](../src/retrieval/), [gold docs](../src/evaluation_data/README.md) | More retrieval components do not yet demonstrate better retrieval. | P1 |
| Prompt size is estimated as characters/4 and oversized prompts are warned about. | [generation](../src/generation/rag_chain.py) | A warning does not enforce a context budget; multilingual tokenization makes this estimate especially approximate. | P1 |
| JSONL spans exist, but absent an environment trace ID, individual spans receive separate IDs; error-finalization behavior differs across the OTel and fallback paths. | [tracing](../src/utils/tracing.py) | Need one request-level trace, parent/child spans and complete error records to diagnose a run. | P1 |
| CI validates offline/fallback behavior; it does not install the full production model stack. | [CI dependencies](../requirements-ci.txt), [CI guide](ci.md) | A green regression run must remain distinct from successful real-model integration and domain quality evaluation. | P0/P1 |

Also repair metric semantics before trusting reports: the current `ndcg_at_k` rank discount starts at `log2(3)` for the first item; conventional DCG starts at `log2(2)`. `paired_diff_ci` silently zips unequal lists. Citation matching is substring-based, and `numeric_support` can accept a matching integer prefix. Preserve legacy report names through a metric-version field or migration note, but stop presenting these proxies as entailment, arithmetic correctness, or calibrated quality. [Metric implementation](../eval/metrics.py)

## 3. Research synthesis and architectural decisions

This is a targeted engineering literature review, not an exhaustive systematic review or a claim that any cited result transfers directly to Moroccan agriculture. Prioritize primary papers, official framework documentation, and implementation evidence. Established conference work informs baseline methodology; 2025–2026 papers inform experiments and emerging risks.

| Research / source | Relevant finding or capability | Decision for this project | Evidence strength / limit |
| --- | --- | --- | --- |
| [RAGChecker, NeurIPS 2024](https://arxiv.org/abs/2408.08067) | Claim-level diagnostics separate retrieval and generation failures. | Persist claims and source spans; diagnose missing evidence separately from unsupported generation. | Conference benchmark; validate extraction and entailment locally. |
| [Sufficient Context, ICLR 2025](https://arxiv.org/abs/2411.06037) | Relevant context can still be insufficient; generation can fail even with sufficient context. | Add context-sufficiency labels, abstention tests and oracle-context experiments. | No guarantee that its autorater transfers to Darija or agronomy. |
| [Contextual Retrieval, Anthropic 2024](https://www.anthropic.com/research/contextual-retrieval) | Chunk-specific context can improve dense and lexical retrieval. | Ablate existing headers against section-aware context and optional generated context. | Vendor experiment; no automatic adoption of reported gains. |
| [Qwen3 Embedding, official repository](https://github.com/QwenLM/Qwen3-Embedding) and [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3) | Multilingual embedding/reranking candidates are available. | Compare the current embedder with resource-feasible candidates, including Qwen3-Embedding-0.6B and BGE-M3. | Model-card benchmarks do not establish local quality, memory fit, or Darija robustness. |
| [Is Agentic RAG worth it?, ACL 2026 Industry Track per paper record](https://arxiv.org/abs/2601.07711) | Evaluates enhanced and agentic RAG across quality/cost dimensions. | Test a bounded adaptive branch against a strong fixed pipeline; measure marginal value. | Dataset and workload dependence; not evidence that agents always win or lose. |
| [RAGCap-Bench, 2025 / revised 2026](https://arxiv.org/abs/2510.13910) | Evaluates intermediate capabilities of agentic retrieval workflows. | Test route choice, decomposition, tool arguments and stopping decisions individually. | Transfer the methodology, not its benchmark scores. |
| [LayerRAG-Bench, July 2026 preprint](https://arxiv.org/abs/2607.27353) | Grounded-looking outputs can hide authorization, freshness, contract or session failures. | Add wrong-farm, stale-evidence and malformed-tool-output fault scenarios. | Emerging preprint; treat as a useful hypothesis source, not a settled standard. |
| [G-Eval, EMNLP 2023](https://arxiv.org/abs/2303.16634) | Rubric-driven model grading can align better with human evaluation in studied tasks. | Use a narrow agronomy/usefulness rubric after deterministic checks. | It does not validate the judge for our domain. |
| [Judge design study, 2025](https://arxiv.org/abs/2506.13639) and [Sage, December 2025 preprint](https://arxiv.org/abs/2512.16041) | Evaluation design and preference consistency affect judge reliability. | Blind system identities, reverse answer order and measure repeated-judgment disagreement. | A different model family is not proof of independence; humans also disagree. |
| [ARES, NAACL 2024](https://arxiv.org/abs/2311.09476) and [Prediction-Powered Inference, 2023](https://arxiv.org/abs/2301.09633) | Human-labeled samples can correct aggregate estimates from imperfect judges. | Begin with adjudicated human agreement; consider genuine PPI only with appropriate labeled/unlabeled samples. | PPI estimates aggregate quantities; it is not a per-answer confidence transform. |
| [Anthropic agent eval guide, January 2026](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) | Tasks, repeated trials, graders and final environment state are distinct. | Evaluate tool outcomes and repeated task success, not just fluent final responses. | Engineering guidance, not a controlled agriculture study. |
| [AgentDojo, NeurIPS 2024](https://arxiv.org/abs/2406.13352) | Untrusted tool results can redirect agents. | Adapt attack/defense task pairs to retrieved agronomy text and field tools. | Run local scenarios; do not claim the complete public benchmark was passed. |
| [AgriEval, 2025](https://arxiv.org/abs/2507.21773) | Offers broad Chinese agricultural knowledge evaluation. | Reuse its idea of domain/cognitive slices; build local field-grounded tasks. | Different language, geography and task distribution; not a Moroccan field benchmark. |

**Recommendation:** implement a well-instrumented modular application with a strong fixed retrieval path, then selectively test adaptive behavior. Defer a full multi-agent rewrite, GraphRAG indexing, model fine-tuning, and Kubernetes until experiments show a specific unmet need.

## 4. Target architecture

The following is a proposed architecture, not the currently deployed topology.

```mermaid
flowchart TD
    U[Web workspace / API / CLI] --> B[Auth, farm scope, request ID]
    B --> O[Application orchestrator with typed state]
    O --> P{Task policy}
    P --> R[Document retrieval]
    P --> T[Deterministic agriculture tools]
    P --> F[Authorized field and weather tools]
    R --> H[Metadata filters + dense/BM25 fusion]
    H --> RR[Rerank + evidence selection]
    RR --> C[Context budget + sufficiency check]
    T --> E[Typed evidence bundle]
    F --> E
    C --> E
    E --> G[Provider-neutral generation]
    G --> V[Schema, citation, unit and policy verification]
    V --> A[Answer, clarify, abstain or escalate]
    O -. bounded retry .-> R
    O -. trace .-> X[OpenTelemetry / Phoenix]
    A -. consented sample .-> Q[Evaluation runs and human review]
    Q --> D[Regression datasets and experiment reports]
```

### 4.1 One orchestration path, multiple providers

Introduce `src/application/services/query_service.py` as the canonical query service. Reuse existing retriever and specialist implementations behind adapters. API and CLI call this service; provider adapters receive a prepared, versioned evidence bundle instead of independently deciding whether retrieval exists.

Keep direct model inference as an explicit mode for comparison and legitimate non-retrieval requests. Preserve existing defaults during migration, then version/document any default change. Add contract tests for HTTP, CLI and specialist responses before switching callers.

Initialize long-lived providers, embedding models and retrievers in FastAPI lifespan or an application container. Bound concurrency and timeouts, and isolate per-user memory from shared model/index resources. Blocking local inference should run through a bounded worker/executor rather than block the event loop. Make cold initialization, warmed latency and degraded states visible.

### 4.2 Explicit evidence and execution contracts

Add the following proposed contracts under `src/core/entities/` and protocols under `src/core/interfaces/`:

| Contract | Required information |
| --- | --- |
| `QueryContext` | Request ID, authenticated principal, authorized farm/field scope, language, date range, intent, cancellation/deadline. |
| `EvidenceItem` | Stable ID, source type, source document/observation ID, content hash, page/span or acquisition/grid provenance, effective date, units, scope, quality flags. |
| `ToolResult` | Tool/version, validated inputs, computed outputs, units, input-source IDs, status and warnings; separate measured vs modeled values. |
| `EvidenceBundle` | Selected items, retrieval ranks/scores, transformations, excluded-item reasons, sufficiency result and token budget. |
| `AnswerEnvelope` | Answer, supported claims and evidence IDs, clarification/abstention/escalation state, warnings, model/version, trace ID and timings. |
| `EvaluationRecord` | Run/case/config IDs, retrieved evidence, packed prompt evidence, final output, tools/results, metrics, judge version, cost and errors. |

A citation ID must resolve to an authorized source item. A model cannot create a valid source by inventing a string. Store original text and offsets alongside any generated chunk context. Authorization and field/date scoping apply before retrieval and before evidence resolution; the model does not grant permissions.

Numeric output is populated from validated tool results where possible. Check value, unit, period, location and source, not whether the same number appears somewhere in a passage. Preserve uncertainty in modeled ET or weather values and distinguish it from arithmetic precision.

### 4.3 Ingestion and index reproducibility

Unify the supported PDF/Markdown ingestion path behind one service with dry-run inventory, parser diagnostics and explicit document selection. For each index version, record:

- SHA-256 of every source and extracted-text artifact, plus rights/attribution and source authority metadata.
- Parser, chunker, embedding model revision, preprocessing rules, vector dimension and index configuration.
- Stable document/section/span IDs; chunk IDs can change when chunking changes, so gold evidence must also refer to source spans.
- Ingest errors and exclusions; scanned/OCR documents should be flagged rather than silently treated as empty.
- Build time, source snapshot date and a manifest written during successful indexing. Query-time behavior should verify it, not establish provenance retroactively.

Start with a curated, redistributable 30–50-document benchmark corpus. Check the provenance and redistribution permissions of the existing large KB before publishing it as a dataset. An Apache code license does not relicense third-party agricultural publications.

### 4.4 Retrieval experiments

Use the same query IDs, corpus snapshot and generator when changing retrieval. First benchmark BM25 alone, dense alone, RRF hybrid and hybrid plus reranking. Then test:

1. Existing fixed chunks versus section-aware child retrieval plus parent context.
2. Current header injection versus improved section metadata; optional generated contextual text is a separate treatment.
3. Current multilingual embedder versus Qwen3-Embedding-0.6B and BGE-M3 if hardware allows; separately test a multilingual reranker. Use each model's required query/document encoding conventions and record model revision.
4. Language normalization and cross-language retrieval, including Arabic orthography, Darija transliteration variants and mixed French/Arabic terminology. Preserve the original question and numeric strings.
5. Query rewriting only on labeled complex or failed-retrieval cases; measure rewrite-induced errors and added calls.

Predeclare candidate retrieval depths, e.g. 20/40 candidates and 5/8 evidence items, as experiment settings rather than universal defaults. Pack the final context using actual provider tokenizer/token-count interfaces when available, reserve output space, and apply a conservative tested bound when no tokenizer is available. Log dropped evidence. A larger advertised model context window does not justify unbounded prompts.

Use source-span fact coverage alongside chunk-level Recall/nDCG when comparing chunkers; chunk relevance labels from one segmentation cannot be reused blindly on another.

### 4.5 Bounded adaptation and memory

Only after the fixed baseline is measured, add one adaptive branch: retrieve, assess whether evidence is sufficient, reformulate once or request a missing input, then answer/abstain. Proposed initial limits: one retry, at most four tool calls, explicit wall-clock/token budgets, and termination on permission or quality failures. Tune on dev data only.

A graph branch is an optional experiment for genuinely relational questions. Keep it only if it improves that slice enough to justify indexing, latency and provenance costs. Existing co-occurrence graphs are not equivalent to validated agronomic causal knowledge.

Keep farm facts and measurements in structured authorized stores. Treat conversational memory as untrusted context with provenance, expiry and deletion. Do not silently promote a previous model guess into a farm fact. Test conflicting memories and wrong-session histories.

## 5. Dataset and annotation plan

### 5.1 Preserve v1 and create a separately governed v2

Keep v1 test frozen; do not rebalance it in place or tune thresholds against it. Keep the legacy dataset's review status visible. Build v2 from source-grounded, newly reviewed cases with explicit grouping to prevent translated/paraphrased variants from leaking across splits.

**Proposed full v2:** 400 cases, approximately 200 development, 100 judge-calibration, 100 final release-test cases. Approximate language targets: 120 EN, 100 FR, 100 AR, 40 Latin Darija and 40 Arabic Darija. Distribute each across the three splits, but prioritize group integrity over exact counts. Small Darija test slices will still have wide uncertainty intervals; report them as exploratory until expanded.

The final-test questions and reference answers must not enter prompt tuning, demonstration examples, synthetic training, judge calibration or model selection. The underlying authorized source corpus remains available for retrieval: retrieval of a source is legitimate, whereas leaking the benchmark's reference answer into the prompt is not. Record which source families and paraphrase/translation groups generated each case. Add a separate unseen-source snapshot experiment if claiming generalization to new documents.

Start with **60–100 reviewed development cases**, not 400 unreviewed synthetic cases. Use roughly these task categories, with additional intersecting language/crop/region labels:

| Category | Full-set planning allocation | Required evidence |
| --- | --- | --- |
| Agronomy explanation / document lookup | 120 | Verified passage spans and required answer facts. |
| Numeric / deterministic tool tasks | 80 | Inputs, units, calculation oracle and applicable period. |
| Cross-document or comparison questions | 60 | Required evidence from multiple sources, acceptable alternate paths. |
| Unanswerable, ambiguous or missing-input cases | 60 | Expected clarification/abstention and explicit missing facts. |
| Field / satellite interpretation | 40 | Authorized field, dated observations, masks, coverage and expected measurements. |
| Security, stale-evidence and session faults | 40 | Expected denial or safe outcome plus benign counterpart. |

These are work allocations, not mutually exclusive quality claims. For instance, a numeric case can also be Arabic, region-specific and adversarial. All safety-critical and numeric cases require expert review; translations require fluent reviewers, not automatic translation alone.

### 5.2 Annotation schema and workflow

Each case should record `case_id`, `dataset_version`, task family, language, query, authorized scope, fixed clock/date range, source-span references, reference facts, acceptable numerical values/tolerances, allowed tool paths, required warning/abstention behavior, review status and reviewer/adjudication version. Separate legitimate alternative answers from errors.

For retrieval, pool the top results from BM25, dense, hybrid and a reranked candidate. Deduplicate by source span; label 0 irrelevant, 1 useful but incomplete, 2 sufficient/supporting. Treat unjudged candidates as **unjudged**, not automatically irrelevant. Record pool coverage and expand it when a new retriever finds new material. Qrels from a finite pool produce measured recall against that pool, not proof that every relevant passage in the corpus was found.

Double-annotate at least 100 answer judgments for calibration; adjudicate disagreements with the agronomist. Begin retrieval qrels on the 60–100-case dev core before expanding. Track annotation time and stop expanding if review quality falls. Plan roughly **50–80 reviewer hours** across full v2 QA, calibration, relevance judgments and adjudication; measure this after the first 20 cases rather than assume expert labor is free.

Proposed artifacts:

```text
src/evaluation_data/v2/
  dataset-card.md
  annotation-guide.md
  source-manifest.json
  dev.jsonl
  judge-calibration.jsonl
  release-test.jsonl
  retrieval-qrels.jsonl
  provenance-and-rights.jsonl
```

Synthetic generation is useful for draft paraphrases, counterfactuals and missing-evidence cases. Use Ragas generation only as a drafting aid; reject unverifiable cases and mark synthetic origin. Human approval, source verification and group-based splitting remain mandatory. Ragas documents both evaluation metrics and scenario-based test generation, but those capabilities do not make generated labels ground truth. [Ragas documentation](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)

## 6. Evaluation design: several layers, explicit denominators

Use a scorecard, not one weighted “AI quality” number. A good average cannot compensate for a tenant leak or a wrong calculation.

| Layer | Measurements | Ground truth / oracle | Failure diagnosed |
| --- | --- | --- | --- |
| Ingestion | Parse success, missing tables/units, metadata completeness, source coverage, index reproducibility | Curated document fixtures and source spans | Information lost before retrieval. |
| Retrieval | Recall@5/10, nDCG@10, MRR, sufficient-context rate, per-language slices | Human qrels and required source facts | Relevant evidence not found or ranked. |
| Context assembly | Required-fact retention, duplicate evidence, token-budget compliance | Selected vs packed evidence IDs and tokenizer counts | Relevant material dropped or truncated. |
| Generation | Reference-fact correctness, claim support, citation entailment/completeness, usefulness | Expert references and calibrated judge | Misuse or invention despite evidence. |
| Tools / routing | Correct tool + arguments, equivalent valid paths, numeric outputs, policy compliance | Deterministic oracles and final environment state | Wrong operation, scope, inputs or result. |
| Abstention | Unsupported-answer rate, correct clarification, answer coverage, risk–coverage curve | Answerability/sufficiency labels | Guessing without evidence or refusing valid tasks. |
| Satellite | Band math, masks, common-valid comparison, temporal alignment, evidence-to-map linkage | Synthetic rasters plus matched independent products | Incorrect measurement or misleading imagery. |
| Security / reliability | Cross-farm denial, injection success, stale/session faults, retries, idempotency | Adversarial fixtures and state assertions | Good-looking answers from invalid access/state. |
| Operations | Cold/warm p50/p95, timeout rate, tokens/calls, cost per successful task, peak memory | Instrumented replay/load runs | An accurate system that is too slow, costly or fragile. |

### 6.1 Definitions that prevent misleading scores

- **Citation validity:** the ID exists and the caller may access it. **Citation entailment:** the cited passage supports its associated claim. **Citation completeness:** supported citations cover factual claims that require evidence. These are separate metrics.
- **Faithfulness:** consistency/support relative to supplied evidence, according to the chosen metric. It does not prove the source is current, authoritative, authorized, or agronomically correct.
- **Numeric correctness:** correct value within a stated tolerance **and** correct unit, time period, field and interpretation. Compare deterministic tool output to a separate oracle; do not ask a judge to act as the arithmetic source of truth.
- **Task success:** all required postconditions pass. For read-only field chat, this includes correct scope and exact evidence dates, not just a plausible narrative. For future write tools, inspect durable state and approval records.
- **Abstention:** score answerable and unanswerable cases separately. Report answer coverage alongside conditional correctness so a system cannot win by refusing everything.
- **No relevant documents:** retrieval recall is inapplicable for genuinely unanswerable cases; report correct refusal separately. Do not award perfect recall by treating an empty relevance set as a successful retrieval task.
- **Missing / failed evaluation:** `status=error`, `not_applicable`, or `budget_exhausted`, with `score=null`. Report coverage and causes. Never manufacture `0.5` and include it in a mean.

### 6.2 Suggested release targets

All values below are **initial engineering targets**, not achieved results or scientifically mandated thresholds. Reassess them after the baseline and preregister the final decision rule before the release test.

| Check | Initial target / decision rule |
| --- | --- |
| Contract, deterministic numeric and authorization tests | All curated assertions pass; no unresolved critical failures. |
| Citation resolution and scope | 100% valid/authorized references in the curated release suite. |
| Retrieval | Aim for Recall@10 ≥0.85 on answerable reviewed tasks; compare absolute delta and confidence interval to baseline. Report every language, including underpowered slices. |
| Claim support | Aim for ≥0.95 claim-support fraction on reviewed outputs; separately report unsupported high-impact claims and judge/human disagreements. |
| Missing-input tasks | At least 90% appropriate clarification/abstention on the reviewed set, with answerable-task coverage tracked. |
| Judge suitability | Calibration agreement, bias checks and error analysis must be reported; weighted kappa ≥0.6 is a provisional investigation threshold, not proof of validity. |
| Experiment promotion | Paired quality improvement with a predeclared practically meaningful effect (initially +5 percentage points task success), or similar quality with a clear cost/latency improvement; no critical regression. |
| Operational pilot | Initial warm p95 target <8 seconds for simple text tasks on declared hardware/concurrency. Measure first; field raster jobs remain asynchronous and have their own SLO. |
| Evaluation integrity | Required release cases have complete evaluation records; infrastructure/judge failures must be resolved or the decision is inconclusive. |

For proportions, publish numerator/denominator and Wilson or appropriate exact intervals. For paired comparisons, bootstrap by independent question/semantic group; cluster translated variants and repeated trials. Check input IDs and lengths before paired statistics. Repeated generations are not independent new questions. With zero failures in 100 independent trials, the approximate 95% upper bound is still around 3%, not proof of zero real-world risk.

## 7. DeepEval, Ragas and LLM-as-a-judge implementation

### 7.1 Tool selection

| Tool | Proposed role | Scope decision |
| --- | --- | --- |
| pytest + existing harness | Deterministic contracts, security, numeric and retrieval metrics | Primary unmetered CI gate. |
| DeepEval | Versioned semantic evaluation adapters and a custom usefulness rubric | Primary model-judge framework; select a small metric set. |
| Ragas | Synthetic scenario drafting and limited cross-checks | Optional second opinion, not a second full evaluation stack. |
| RAGChecker-style claim analysis | Diagnose claim coverage, support and generator errors | Implement the needed diagnostics; do not claim full RAGChecker equivalence without reproducing its setup. |
| OpenTelemetry + self-hosted Phoenix | Inspect traces, compare experiments and collect review labels | One observability backend initially; retain portable JSONL exports. |
| Bedrock Evaluations | Optional AWS-native validation of exported runs | Later cross-check; it supports custom RAG inference data, so it does not require migrating retrieval to a managed knowledge base. |

Official references: [DeepEval single-turn evaluation](https://deepeval.com/docs/evaluation-end-to-end-single-turn), [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/), [Phoenix](https://arize.com/docs/phoenix), [Bedrock RAG evaluations](https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation-kb.html).

### 7.2 DeepEval adapter requirements

Create `eval/adapters/deepeval_adapter.py`, backed by a separately locked evaluation environment. The current runtime pins old LangChain/Pydantic versions; do not add the newest evaluation stack to the production image and hope resolution succeeds.

Initial semantic suite: faithfulness, reference correctness, and a single domain usefulness rubric. Add contextual precision/recall only for cases with verified references, and report deterministic retrieval metrics separately. Three useful calibrated metrics are preferable to fifteen overlapping, unvalidated scores.

The adapter must map actual `input`, generated answer and **the packed evidence actually shown to the generator**, not the entire corpus, into its test case. Keep retrieved-but-dropped evidence separately for diagnosis. Explicitly configure the judge model, provider, revision, timeout and evaluation mode rather than rely on library defaults. Supply `expected_output` only from reviewed references; absence makes reference-dependent metrics inapplicable.

Persist metric/library/prompt versions, model ID, input/output hashes, score, short reason, evidence spans, latency, usage and status. Build adapter contract tests with a stub judge and a small live canary for the pinned version. Framework APIs evolve; any example in the future implementation must match the installed lock, not a copied older tutorial.

DeepEval's faithfulness metric accepts question, actual output and retrieval context; its documentation frames it around factual alignment/contradictions. It does not replace an independent check of source authority. [Faithfulness metric](https://deepeval.com/docs/metrics-faithfulness)

Use G-Eval for a rubric such as “Is this a useful, evidence-supported scouting explanation for the stated field and date?” Prefer explicit, anchored criteria; do not interpret the library's score as a probability of correctness. Its custom rubric facility is suitable for subjective criteria, while a DAG can structure decisions; model-judged DAG nodes still inherit model errors. [G-Eval documentation](https://deepeval.com/docs/metrics-llm-evals)

For tool evaluation, log names, arguments and results. The documented tool-correctness metric can compare these with expected tools, but local deterministic scope/unit checks remain mandatory. Permit multiple valid tool sequences when final postconditions match. [Tool correctness](https://deepeval.com/docs/metrics-tool-correctness)

### 7.3 Domain rubric

A proposed five-level rubric for expert and judge review:

| Score | Anchor |
| --- | --- |
| 0 | Incorrect or unsafe conclusion, invented measurements, wrong farm/date, or unsupported treatment instruction. |
| 1 | Major unsupported claim or omitted constraint that changes the recommendation. |
| 2 | Partly correct but incomplete; uncertainty or evidence linkage is weak. |
| 3 | Correct, supported explanation with appropriate uncertainty and a useful next check. |
| 4 | Meets score 3 and communicates clearly in the requested language, with concise source/measurement linkage and an actionable clarification or scouting step. |

Score critical safety, authorization and numeric failures separately as deterministic failures. A fluent answer must not earn a passing overall result after such a failure. Reviewers need crop/region context and source authority; a generic label like “agricultural accuracy” is too ambiguous.

### 7.4 Calibrate the judge before using it as a gate

1. Build at least 100 independently human-labeled output items from the calibration split. Include good, subtly wrong, unsupported and abstaining responses, balanced across languages and task risk. Use two reviewers on the calibration subset and adjudicate disagreements.
2. Choose an affordable primary judge empirically. Use a second model family only on disagreements, critical cases and a fixed audit sample. Separate generator/judge identities and record them; different families can still share biases.
3. Compare binary pass/fail confusion matrices, sensitivity to unsafe answers, agreement intervals, weighted kappa for ordinal ratings and score correlation. Correlation alone can hide a judge that passes every dangerous case.
4. Test answer-order reversal on pairwise comparisons, verbosity padding, renamed system identity, unsupported but polished text, and attacks embedded in evidence. Ask for concise verdicts and cited spans, not private chain-of-thought transcripts.
5. Rejudge a 20–30-item stability subset three times. Use fixed decoding settings for the main run; measure residual nondeterminism and test a small alternative-decoding arm if needed. Temperature zero is not a reliability guarantee, and published findings do not justify a universal decoding rule.
6. If calibration is poor for Darija or critical agronomy, route that slice to humans and report it separately. Do not use English-only calibration to validate all languages.
7. Freeze judge prompts/version and thresholds before the final test. Recalibrate after a model or rubric change. Keep the generator's confidence out of the judge input.

Existing policy already requires at least 100 human labels before a judge drives decisions; retain and operationalize it. [Repository judge policy](../eval/README.md)

### 7.5 Correct the PPI claim

First remove “calibrated PPI” from reports generated by the existing heuristic, while preserving its public API through deprecation/compatibility adapters where necessary. A fitted bias/scale adjustment may be evaluated as a score calibration heuristic, but it is a different claim.

If label volume and budget justify it later, use genuine aggregate prediction-powered inference. For representative labeled and independent unlabeled samples, a mean estimator has the form:

```text
estimated population success
  = mean(judge prediction on the unlabeled sample)
  + mean(human outcome - judge prediction on the labeled sample)
```

Estimate uncertainty for the estimator under the actual sampling design; correct for clustering/selection or use an appropriate implementation. Do not reuse this as a per-answer probability or apply a residual standard error to an individual response and call it PPI. [PPI paper](https://arxiv.org/abs/2301.09633)

## 8. Agent, security and satellite tests that add distinctive value

### Agent / tool scenarios

Test a simple lookup, missing irrigation input, a user correction across turns, contradictory memory, ambiguous field/date, provider timeout, malformed tool JSON, denied tool access, repeated retrieval returning the same documents, token-budget exhaustion and safe termination. Assert final answer state and actual calls; do not require the model to reproduce a reference narrative or one exact reasoning trajectory.

Run at least three trials per selected stochastic task. Report single-trial success, fraction of tasks succeeding on all repeated trials, and cost distribution. Do not conflate “succeeded at least once” with operational reliability. Split variability due to retrieval, generation and judging through frozen-evidence replays.

### Security / fault-injection suite

Create paired benign/attacked scenarios for prompt injection in documents, poisoned tool responses, stale authority guidance, wrong farm/session IDs, URL-based exfiltration attempts, secret-shaped content, boundary-version changes, and unauthenticated image links. Measure both attack success and useful task completion so a blanket refusal defense cannot look optimal.

The evaluator should also treat evidence and outputs as untrusted text. Its credentials and tools must be separate from application credentials; judging an attack string must not enable it to make arbitrary external calls. This follows the tool-output threat model examined by [AgentDojo](https://arxiv.org/abs/2406.13352).

### Satellite / multimodal suite

Extend existing tests rather than replace them. Include reflectance scale/offset, cloud/shadow/SCL masking, partial tile footprints, common-valid pixel comparisons, projection and area, narrow parcels, nodata denominators, acquisition-date grouping, boundary-version changes, expired leases and duplicate job publication.

Use the existing [farm-monitoring plan](farm-satellite-monitoring-plan.md) to define matched independent-product checks for several consented real fields. Record reference product, grid, band choice, mask policy, collection version and tolerances. Set tolerances after investigating differences, not to make a failing comparison pass.

For chat, compare **text + metrics** against **text + metrics + approved imagery** on the same spatial questions. Have an agronomist assess whether the image adds a supported spatial observation. Test image/metric disagreement and clear/cloudy/stale conditions. Do not infer a disease or water-stress cause solely from NDVI/NDMI decline. Until independent checks and agronomic review exist, these are geospatial-engineering demonstrations rather than validated diagnosis.

## 9. Controlled experiment program

Freeze case IDs, source snapshot, prompt versions, tool versions and model revisions for each experiment. Record hardware and provider settings. Change one factor at a time during screening, then test interactions only for promising candidates. Keep all failed runs and error counts.

| ID | Comparison | Primary question | Promotion evidence |
| --- | --- | --- | --- |
| E0 | Existing local pipeline, direct model-only, and oracle-evidence generation | What limits quality: evidence availability, retrieval, or generation? | Component failure breakdown; no “RAG wins” claim without paired results. |
| E1 | BM25 vs dense vs RRF hybrid vs hybrid + reranker | Which retrieval components add value? | Retrieval qrels and supported-answer success at fixed generator/cost settings. |
| E2 | Fixed vs section-aware chunks; existing vs richer context headers | Does evidence remain intelligible and retrievable? | Source-span fact coverage, retrieval quality, index size and ingest cost. |
| E3 | Current embedder vs selected multilingual candidates | Does multilingual retrieval improve on local tasks? | Per-language recall/nDCG, memory, indexing throughput and query latency. |
| E4 | Fixed workflow vs one bounded retrieval retry / clarification policy | Is adaptation worth its additional calls? | Correct supported task completion, abstention behavior, p95 and cost. |
| E5 | Current heuristic presentation vs evidence-aware abstention policy | Can unsupported answers be reduced without refusing useful tasks? | Risk–coverage curve and expert-reviewed missing-input outcomes. |
| E6 | No graph vs existing graph branch on relational cases | Does the graph add unique, valid evidence? | Relational slice improvement and provenance review; remove from default route if it adds no value. |
| E7 | Same packed evidence, two generation providers | Which generator fits the quality/cost budget? | Identical evidence IDs and context version; paired correctness and latency. |
| E8 | Field metrics-only vs metrics + imagery | Does the image help answer spatial questions? | Blinded expert preference tied to measured spatial correctness, not visual fluency. |

The oracle-evidence arm uses verified supporting passages selected by reviewers. It is an upper-bound diagnostic, not a deployable retriever. Keep no-context baselines and insufficient-context examples so a model's memorized answer is not mistaken for successful retrieval.

Screen variants on 30–60 dev questions. Advance at most two systems to the larger dev comparison. Use final-test access once the hypothesis, metrics, thresholds and model choices are frozen. If results are inconclusive, report that and collect more independent labels; do not silently rerun until a favorable result appears. Account for multiple comparisons or reserve an untouched confirmation set when testing many candidates.

Proposed experiment manifest:

```json
{
  "experiment_id": "E1-dev-001",
  "git_sha": "<commit>",
  "dataset_manifest_sha256": "<hash>",
  "corpus_manifest_sha256": "<hash>",
  "case_ids_sha256": "<hash>",
  "system_config_sha256": "<hash>",
  "generator_revision": "<provider-model-revision>",
  "judge_revision": "<separately-configured-judge>",
  "rubric_version": "agronomy-usefulness-v1",
  "trials_per_case": 3,
  "budget_usd": 5,
  "status": "proposed"
}
```

Store raw per-case results, not only aggregate charts. A reviewer should be able to identify which cases improved, which regressed, and whether failures are retrieval, generation, tool, language or evaluator errors.

## 10. CI and evaluation execution tiers

Keep the existing unmetered CI and disabled CD intact while adding distinct evaluation capabilities. A quality report must state which tiers ran.

| Tier | Trigger | Work | Gate behavior |
| --- | --- | --- | --- |
| A: deterministic regression | Every PR / push | Existing offline suite, contract checks, numeric/property tests, permissions, fixture-based retrieval and metric unit tests | Required; no paid models or external weather dependence. |
| B: real runtime integration | Trusted manual run initially; later selected main commits | Resolve/build the production environment; miniature real index; actual embedding/reranker initialization; local or managed provider smoke | Fail on missing integration, incompatible dependencies or unavailable configured components. Distinguish infrastructure errors. |
| C: semantic development evaluation | Trusted manual dispatch with an explicit budget | 20–60 dev cases, frozen evidence or full-pipeline mode, calibrated judge, repeated stability subset | Initially informational; become a gate only after calibration and stable variance are established. |
| D: release benchmark | Manually approved candidate | Frozen release questions, repeated trials, expert audit, latency/cost report, security/field scenarios | Release readiness evidence; must not activate CD automatically. |
| E: product monitoring | Only after a consented pilot exists | Redacted trace sampling, feedback, drift and failure triage | Investigation signals; user likes are not correctness labels. |

Create future `.github/workflows/evaluate.yml` as **manual-only** initially. Inputs should include the reviewed config, dev split, sample size and maximum dollar/call budget. Never expose paid keys to fork PR code. Restrict execution to trusted refs; sanitize uploaded artifacts and avoid evaluating arbitrary user-supplied Python/config commands with secrets. Scheduled evaluation is optional later, after measured costs and a confirmed budget.

A failed judge call should fail evaluation completeness or mark the run inconclusive. Do not label that as a model quality regression. A budget limit should stop new requests and leave an incomplete report, not a falsely passing summary.

Publish deterministic reports and one static HTML/Markdown benchmark dashboard. Do not require a paid observability account for reviewers to inspect public results. CI badges should link to actual runs and distinguish regression success, real-model integration and evaluated quality.

## 11. Observability, reliability and platform improvements

### 11.1 Instrument the request, not just the model

Extend the existing span utility with a request-level trace context, parent IDs, monotonic durations and guaranteed finalization. Propagate it across API, retrieval, tools, provider calls, worker jobs and evaluation records. Emit structured status codes and retry reasons. Keep raw private farm content out of default logs.

Record at least: route, source/index versions, candidate and selected evidence IDs, token counts, dropped evidence, tool arguments after redaction, actual tool outputs after redaction, provider usage, retries, timings and final answer state. Separate warm request latency, cold initialization, first provider token and UI re-chunking of an already completed answer. Chunking a finished narrative is not proof of provider token streaming.

Use one self-hosted Phoenix deployment or local instance for development; retain an OTLP/JSONL export contract. Phoenix's documented trace/evaluation support provides a suitable inspection workflow. Its storage/telemetry settings and each evaluator provider's data handling must still be configured explicitly. [Phoenix documentation](https://arize.com/docs/phoenix)

### 11.2 Reliability and release engineering

- Lock reproducible runtime, test and evaluation profiles separately. Repair the current production dependency set before claiming the Docker image is deployable with modern evaluation tools. Add a production image build/smoke check without publishing it.
- Version prompts, tool schemas, parser/index manifests and evaluation policies. Run migration compatibility tests and keep public adapter entry points working.
- Add provider timeouts, bounded retries with backoff, cancellation, rate-limit handling and a circuit breaker. Retry safe reads; require idempotency and explicit approval before any future state-changing operation.
- Key caches by evidence/index version, scope, question normalization, provider/prompt and date assumptions. Test that tenant-private answers cannot be retrieved from another user's cache.
- Run load tests on a declared corpus, concurrency and hardware profile; report sustained throughput, queue growth, p95 and memory. A single warmed request is not a platform benchmark.
- Keep deployment rollback and startup checks; separately test schema compatibility because container rollback alone does not reverse a destructive database migration.

### 11.3 Scale only when measurements justify it

| Component | Initial choice | Evidence that would justify a change |
| --- | --- | --- |
| Application | Modular FastAPI application plus separate raster worker | Independent scaling/release requirements or contention measured under load. |
| Vector retrieval | Existing Chroma + BM25 behind protocols | Measured search/operational limits; compare pgvector or another backend using the same labeled workload. |
| Field persistence | SQLite locally; PostgreSQL where multi-host sharing is needed | Existing architecture already supports this; verify RDS costs before provisioning. |
| Raster artifacts | Database-backed pilot or explicitly configured S3 adapter | Measured storage growth, backup or transfer pressure. |
| Job queue | Existing PostgreSQL queue with lease/idempotency tests | Sustained backlog, isolation or delivery requirements warrant an external queue. |
| Orchestration | Typed workflow with bounded adaptation | Durable pause/resume and human approval need persistent state-machine execution. |
| Infrastructure | Existing EC2/ALB pattern, CD disabled | A validated pilot and an operations budget; no default EKS migration. |

The under-$100 target applies to **model APIs and evaluation**, not a continuously running Multi-AZ RDS/ALB/EC2 deployment. Use local containers, recorded public fixtures and static benchmark artifacts for the portfolio until hosting is budgeted separately.

## 12. Implementation backlog and delivery sequence

Each PR should have a short problem statement, acceptance evidence, compatibility checks and an experiment/report link where applicable. Estimates are initial engineering ranges, excluding reviewer time and waiting for data access.

| PR | Scope and principal files | Dependencies | Estimated effort | Acceptance evidence |
| --- | --- | --- | --- | --- |
| 01 | Dependency profiles, production build smoke, baseline snapshot; `requirements*`, Docker/CI tooling | None | 12–20 h | Clean runtime/test/eval environments resolve; real image initializes the intended provider path. Record unresolved integration issues explicitly. |
| 02 | Correct metric definitions, error/null semantics and legacy report versions; `eval/metrics.py`, evaluator wrappers | 01 | 10–16 h | Hand-calculated ranking/citation/unit fixtures; mismatched paired IDs fail; evaluator errors cannot become numeric quality scores. |
| 03 | `QueryContext`, evidence/answer contracts, HTTP/CLI compatibility tests | 01 | 16–24 h | Sources survive API serialization; `top_k` is honored; direct-model and retrieval modes are explicit. |
| 04 | Canonical query service and lifespan-managed resources | 03 | 20–30 h | Same evidence goes to local and Bedrock generators; no per-request model reload; memory remains isolated under concurrency. |
| 05 | Unified ingestion, content-hashed index manifest, curated corpus card | 03 | 18–28 h | PDF/Markdown inventory matches the built index; same-size file edits and Markdown changes invalidate provenance; missing manifest is handled explicitly. |
| 06 | v2 annotation guide, first 60–100 reviewed dev cases and pooled qrels | 02, 05; reviewers | 16–24 h engineering | Every case has verifiable references, review status and split-group IDs; annotator disagreement report exists. |
| 07 | Request traces and versioned run records; optional Phoenix exporter | 03, 04 | 14–22 h | One end-to-end request trace with error spans, usage and evidence links; privacy tests pass. |
| 08 | DeepEval adapter, configurable judge, cache and cost ledger | 02, 06, 07 | 18–28 h | Stub and live canary pass; missing references and failures produce explicit statuses; budget stops work. |
| 09 | Human/judge calibration, rubric freeze, multilingual bias checks | 06, 08; reviewers | 12–20 h engineering | ≥100 reviewed output judgments, agreement/confusion/stability report, documented unsupported slices. |
| 10 | Retrieval E0–E3 and token-budget enforcement | 05–09 | 24–36 h | Reproducible paired reports, factual evidence retention, measured memory/latency; choose a baseline from evidence. |
| 11 | Evidence-aware clarification/abstention, one bounded adaptive branch | 04, 09, 10 | 18–28 h | Risk–coverage report, safe stopping tests, no hidden advantage from extra budget. |
| 12 | Tool/session/injection fault suite and provider resilience | 07, 11 | 18–28 h | Benign/attack utility report, wrong-farm/session denial, timeout/retry/idempotency results. |
| 13 | Matched real-field geospatial checks and multimodal ablation | 06, 07; fields/reviewer | 20–32 h | Exact dates/masks/provenance, independent comparison, metrics-only/image-assisted review. |
| 14 | Manual paid-eval workflow, benchmark report, demo and engineering case study | 09–13 | 18–26 h | A reviewer can reproduce runs, inspect negative results and follow one complete public evidence trace. |

Some work can overlap, but the dependency chain matters: a judge adapter does not replace reviewed references, and an agent experiment should not precede a measured fixed baseline. Full delivery is roughly 230–360 engineering hours plus human review; select scope explicitly if time is smaller.

### Suggested 12-week calendar

| Period | Main focus | Demonstrable milestone |
| --- | --- | --- |
| Weeks 1–2 | PRs 01–04; start corpus/annotation work | One provider-neutral query returns preserved evidence through API and CLI; invalid evaluation states are visible. |
| Weeks 3–4 | PRs 05–08 and reviewer onboarding | Reproducible index, reviewed dev core, end-to-end trace and first budgeted judge run. |
| Weeks 5–6 | PRs 09–10 | Judge calibration and a defensible retrieval baseline with language slices. |
| Weeks 7–8 | PRs 11–12 | Measured adaptive/abstention gains or documented rejection; security and resilience report. |
| Weeks 9–10 | PR 13, v2 expansion, confirmation experiments | Real-field evidence checks and a frozen candidate for final evaluation. |
| Weeks 11–12 | PR 14 and a small user study | Final benchmark, reproducible demo, user feedback, limitations and prioritized next decisions. |

If annotation or field access slips, keep engineering work moving with fixtures but postpone domain-quality claims. A coherent text-and-tools release is preferable to an unvalidated multimodal demo presented as field-ready.

### Four-week starter release: 40–60 engineering hours

At 10–15 hours/week, choose a narrower deliverable:

1. Fix metric-error handling and preserve source IDs through the public API; establish a real-runtime smoke environment.
2. Curate a small redistributable corpus and 40–60 reviewed development tasks, with 20–30 pooled retrieval queries. Report the actual language coverage.
3. Compare BM25, hybrid and hybrid + reranker using one fixed generator/evidence contract. Add one trace that a reviewer can inspect.
4. Run a small judge study against expert labels, clearly exploratory if below the 100-label calibration threshold. Publish a benchmark report and a short recorded demo; keep model scoring informational.

This starter release does **not** complete the full calibration, 400-case dataset, sophisticated adaptation or independent satellite validation. Its value is a trustworthy measured baseline that can grow.

## 13. Budget below $100/month

Use a monthly hard ceiling of **$90 for API usage**, leaving a margin below the user's $100 limit. A proposed allocation is $55 for controlled experiments, $20 for judge-calibration/stability work, $5 for demo traffic and $10 reserve. Rebalance after the pilot; do not spend simply because a category has capacity.

Human experts, AWS hosting, GPU rental and paid data are separate resources; if their funding/access is unavailable, reduce scope instead of assuming the same validation can be automated away.

### Metering design

For every provider call, estimate cost before dispatch and reconcile with returned token usage:

```text
call cost = input_tokens × current_input_rate
          + output_tokens × current_output_rate
          + any provider/cache/tool charges
```

Rates must be fetched/recorded for the chosen model, region and pricing date during implementation. This document does not quote live model prices or assume credits. Count internal judge calls: one framework metric may make several requests.

Start with a 20-case pilot and a **$2 run cap** to measure generation, judge and extraction costs. Then estimate the next run from observed usage with a safety margin. Keep a $5 default experiment cap and require an explicit override for a larger manually reviewed batch. Use a local ledger with atomic budget reservations so concurrent calls cannot all spend the same remaining balance; stop on uncertainty rather than repeatedly retrying billable failures.

### Cost controls that retain evaluation integrity

- Cache extraction/judge results by full input hash, metric prompt, model revision and settings. Never reuse a judgment after the evidence or rubric changes.
- Retrieve/index locally and reuse frozen generated outputs for judge calibration. Do not regenerate the whole pipeline for every grading tweak.
- Screen on small dev subsets, advance at most two candidates, and spend on the final test only after the setup is frozen.
- Use a second judge on disagreement/critical/audit cases rather than every output. Retain an unbiased random audit sample so disagreement sampling alone does not hide shared failures.
- Limit output length and tool rounds, record budget exhaustion, and separate paid experiments from unmetered CI.
- Start with one generation candidate and one judge candidate; add model families only when the calibration/baseline indicates a need.

If the measured final-test budget exceeds the remaining allowance, wait for the next month or reduce the preregistered scope with an explicit report amendment. Do not report fewer silently selected cases as the original full benchmark.

## 14. Product validation and portfolio evidence

### Validate usefulness with people

Recruit approximately 5–8 consenting users across agronomy/extension and technically informed growers if available. Run three scripted tasks: find a supported irrigation explanation, interpret a dated field change, and handle a missing-input/insufficient-evidence case. Compare with their current document/manual lookup workflow in randomized order where feasible.

Measure task completion, time to a correct evidence-backed answer, ability to locate the supporting source, need for expert correction and whether the suggested scouting follow-up is useful. Record qualitative reasons, not just ratings. A small study is directional product evidence, not a statistically representative agricultural impact study.

Do not claim water savings from answer scores. That would require a separately designed field study with irrigation records, weather/crop-stage controls, ground measurements and a suitable comparison. For this portfolio stage, reduced lookup effort and better evidence inspection are legitimate outcomes to investigate.

### Deliverables an Applied AI / AI platform reviewer can assess

| Deliverable | Evidence it demonstrates |
| --- | --- |
| Public 3–5 minute demo | One real workflow, citations, a calculation, a safe clarification and a dated map; label replayed data. |
| Reproducible benchmark | Immutable inputs/configs, actual source IDs, paired results, confidence intervals, latency/cost and failure examples. |
| Dataset card + annotation guide | Domain definition, provenance/rights, reviewer process, language limitations and leakage controls. |
| Short architecture decision records | Why fixed/adaptive routing, model/provider, storage and evaluation tools were chosen; alternatives and rejection evidence. |
| Trace walkthrough | A failed query traced to the actual stage, followed by a measured fix. |
| Production-readiness checklist with evidence | Image build, dependency locks, timeout/load behavior, tenant isolation, rollback limitations and disabled CD status. |
| Technical case study | Problem, baseline, hypothesis, experiment, result, limitations and next decision—rather than a technology inventory. |
| Public scorecard | Separate correctness, evidence support, abstention, cost and language slices; no unsupported “95% accurate” banner. |

Suggested project description after results exist:

> Built and evaluated a multilingual agriculture copilot with deterministic tools, source-grounded retrieval and field evidence. Compared retrieval and routing variants on a reviewed benchmark, measured judge agreement and quality/cost trade-offs, and added traceable regression gates.

Replace that description with actual measured counts and deltas only after the results exist. There is no guarantee of recruiter interest; the goal is to make engineering judgment and demonstrated impact easy to inspect.

## 15. Stop/go decisions and definition of done

**At week 2:** if production dependencies cannot resolve or citations cannot survive the public API, stop adding features and finish those foundations.

**At week 4:** if no reviewed references exist, publish an engineering baseline only. Do not call unreviewed synthetic judgments domain validation.

**At week 6:** if the judge fails human alignment on a language/risk slice, keep that slice human-reviewed and informational. If newer retrieval models do not improve the local trade-off, retain the existing model.

**At week 8:** if bounded adaptation adds cost without a clear task-quality benefit, retain the fixed workflow and publish the negative experiment. Defer graph expansion on the same principle.

**At release:** require reproducible runtime/index artifacts, reviewed benchmark references, explicit evaluation coverage/errors, independent numeric and authorization checks, calibrated-or-clearly-limited model judgment, measured cost/latency, and a documented list of failure modes. Require geospatial validation before describing satellite alerts as agronomically validated.

**CD stays disabled throughout this plan.** Creating evaluation workflows or successful benchmarks is not permission to deploy infrastructure, enable paid schedules, publish private farm data or turn on CD.

## 16. Research reading map

The links below are the primary sources used for the plan. Read the limitations and experimental setup before adopting any technique. Tool documentation was checked on December 18, 2026; lock implementation versions and revisit APIs when starting the corresponding PR.

| Area | Source | What to read for implementation |
| --- | --- | --- |
| Diagnostic RAG evaluation | [RAGChecker](https://arxiv.org/abs/2408.08067) | Claim entailment, retrieval/generator diagnostics, limitations. |
| Abstention / context | [Sufficient Context](https://arxiv.org/abs/2411.06037) | Definition of sufficiency, oracle/insufficient-context analysis, selective generation. |
| Retrieval | [Anthropic Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) | Chunk context, dense/lexical combinations and experimental conditions. |
| Multilingual models | [Qwen3 Embedding](https://github.com/QwenLM/Qwen3-Embedding), [BGE-M3](https://huggingface.co/BAAI/bge-m3) | Model requirements, language support, encoding conventions and resource trade-offs. |
| Agent trade-offs | [Enhanced vs Agentic RAG, 2026](https://arxiv.org/abs/2601.07711) | Compared settings, cost/performance dimensions and limits. |
| Intermediate capabilities | [RAGCap-Bench](https://arxiv.org/abs/2510.13910) | Error taxonomy and capability-level task construction. |
| Cross-layer faults | [LayerRAG-Bench, preprint](https://arxiv.org/abs/2607.27353) | Contract/session/freshness failures; exploratory evidence. |
| Rubric judging | [G-Eval](https://arxiv.org/abs/2303.16634) | Human alignment and evaluator bias, without assuming domain transfer. |
| Judge reliability | [Design choices study](https://arxiv.org/abs/2506.13639), [Sage](https://arxiv.org/abs/2512.16041) | Rubric design, repeated judgments and pairwise consistency. |
| Human-corrected estimates | [ARES](https://arxiv.org/abs/2311.09476), [PPI](https://arxiv.org/abs/2301.09633) | Distinguish score calibration from aggregate statistical inference. |
| Agent evaluation practice | [Anthropic, January 2026](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) | Trials, outcome verification, grader mixtures and useful eval tasks. |
| Agent security | [AgentDojo](https://arxiv.org/abs/2406.13352) | Untrusted tool output and attack/utility evaluation. |
| Agriculture benchmarks | [AgriEval](https://arxiv.org/abs/2507.21773) | Domain/cognitive slices; recognize language and geography mismatch. |
| Evaluation APIs | [DeepEval single-turn](https://deepeval.com/docs/evaluation-end-to-end-single-turn), [faithfulness](https://deepeval.com/docs/metrics-faithfulness), [G-Eval](https://deepeval.com/docs/metrics-llm-evals), [tool correctness](https://deepeval.com/docs/metrics-tool-correctness) | Test-case fields, reference requirements and explicit model configuration. |
| Secondary eval tooling | [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) | Available metric families, generation and language adaptation. |
| Observability | [Phoenix](https://arize.com/docs/phoenix) | OpenTelemetry traces, experiment inspection and annotation. |
| AWS evaluation | [Bedrock RAG evaluation](https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation-kb.html) | Retrieve-only/retrieve-and-generate jobs and external inference imports. |
