# Reproducible runtime and query execution

Four Python 3.12 profiles are declared in `requirements/*.in` and hash-locked in
`requirements/*.lock`: `runtime` (API/worker), `local` (indexing and local RAG),
`ci` (offline regressions), and `evaluation` (judge SDKs). Install each profile in
its own environment. `requirements.txt` remains the compatibility local-runtime
install; `requirements-ci.txt` includes the CI lock.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements/runtime.lock
python scripts/smoke_runtime.py
```

Use `requirements/local.lock` for indexing/local model use. It is a larger
installation, potentially including accelerator dependencies; model weights are
not bundled. Successful dependency resolution is distinct from a real-model
quality benchmark. Use `requirements/evaluation.lock` in another environment;
installing it does not authorize a model call or establish judge calibration.

For an isolated integration check of the actual configured embedder, Chroma,
hybrid retriever, reranker, PDF/Markdown ingestion and manifest invalidation:

```bash
python scripts/smoke_local_rag.py
# Only if model downloads are intended (no generation API calls):
HF_HOME=/tmp/agriculture-model-cache python scripts/smoke_local_rag.py --allow-model-download
```

The default requires cached weights and runs with the hub offline. The opt-in
downloads the configured models and performs CPU inference on a temporary toy
corpus. It does not benchmark retrieval quality, run Ollama, or call Bedrock.

Regenerate all profiles using an explicitly installed `uv`:

```bash
python -m pip install uv
bash scripts/lock_requirements.sh
```

Locks were resolved using uv 0.14.0 for Python 3.12. Hashes pin distributions;
update and review locks deliberately. Requirements profiles are not a guarantee
that optional upstream models, services or future advisories will be available.

## Public query paths

`POST /query` keeps existing `question`, `top_k`, `use_agent` and `agent_name`
fields. Optional `mode` chooses:

- `default`: legacy local RAG when `RAG_PROVIDER=local`, direct model inference
  when `RAG_PROVIDER=bedrock` (existing default behavior).
- `rag`: the shared public-document retriever/packer and selected generator.
- `direct`: the selected generator without document retrieval.

The new RAG mode uses identical packing and system instructions for either
provider. Responses add `evidence`, `status`, `warnings` and `trace_id`; the
original answer/model/provider/sources fields remain. Returned evidence is the
actual selected prompt evidence. Citation checks establish identifier validity,
not semantic entailment or agronomic truth. Missing evidence or invalid citations
produce abstention; chemical-dose questions escalate without a model call.

Private farm observations are not part of this public index. Documents tagged
with private visibility or owner/farm/user scope are excluded. Private field chat
continues to use its authorized field-tool endpoints.

Models/retrievers are lazily initialized once per app, then reused under a lock.
HTTP calls use a worker thread and bounded admission (`QUERY_MAX_INFLIGHT`,
default 4). This prevents blocking the event loop; provider timeouts still govern
active synchronous calls. This does not claim forced cancellation of a running
GPU operation. Shared HTTP legacy RAG explicitly disables conversational memory;
CLI legacy conversation behavior remains available.

The admission timeout bounds waiting for an HTTP slot. A request that holds a
slot may still wait for the serialized model; this is not a total wall-clock
deadline. Retry and disconnect/load behavior needs the remaining OPS-01 work.
Tests verify that a full admission slot rejects extra work with 503, that released
slots recover, and that failed initialization can be retried without retained bad
state. These fixtures do not establish production throughput or latency targets.

`QUERY_PROMPT_BUDGET` defaults to 3072. A caller-supplied tokenizer may count
real tokens; the default packer uses conservative UTF-8 bytes plus an overhead
allowance. It drops whole spans, records omissions, and never advertises that
heuristic as exact model-token accounting.

```bash
python -m src.adapters.cli.query --query "How is soil moisture used?" --mode rag --provider local --top-k 3
```

The legacy `python src/main.py` CLI remains supported.

## Indexing and provenance

```bash
python src/ingest.py --dry-run
python src/ingest.py
# Explicitly replace an existing index:
python src/ingest.py --reset
```

The canonical processor supports PDF and UTF-8 Markdown, includes uppercase
extensions, and reports excluded/failed/empty sources. A partial build cannot
publish a valid manifest. Duplicate filenames in different folders have distinct
chunk IDs. Existing indexes need an explicit rebuild when IDs/provenance change.

Manifest v2 hashes every source file's full bytes, plus metadata and code/config
versions. It is atomically published after indexing succeeds. Serving does not
create missing provenance. Missing/legacy/corrupt/mismatched manifests require a
rebuild; the legacy development mismatch override is explicit and remains unsafe
for quality claims. `RAG_DOCUMENTS_DIR` selects a custom corpus consistently for
indexing and serving. `RAG_DATA_DIR` selects the index/data directory.

A reset/build is fail-closed, not a zero-downtime index swap: after mutation starts,
errors leave provenance absent until a successful rebuild. Do not rebuild the
index while the API is serving it; stop the process or build/switch a separate
immutable data directory. Full atomic index activation remains future work.

## Production image

The default Docker build uses the locked `runtime` profile. Local indexing/RAG
requires `docker build --build-arg RUNTIME_PROFILE=local ...` and its populated
index/model artifacts. The default image supports managed direct inference,
deterministic agents and the satellite worker; it does not bundle local models.

CI builds the actual image and runs its offline smoke script with `--network none`
and a read-only application filesystem. Persistent data is configured under
`/var/lib/agriculture-rag`; transient logs/traces use `/tmp`. The smoke checks
production imports, health, authentication and a deterministic specialist. It
makes zero provider calls and does not validate real model weights or generation.
It also initializes and closes the real Bedrock SDK client using fake credentials
without sending a request.

CD remains explicitly disabled. No profile update or successful smoke enables it.
