<div align="center">

# Agents for Agriculture

**Agricultural knowledge, explainable decisions, and satellite field monitoring.**

A Python platform for precision agriculture and water management, with a focus on Morocco and multilingual agronomy knowledge.

[Get started](#get-started) · [Architecture](#architecture) · [Farm monitoring](#satellite-farm-monitoring) · [Deploy on AWS](#deploy-on-aws) · [Documentation](#documentation)

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![AWS](https://img.shields.io/badge/Cloud-AWS-232F3E)
[![Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue)](LICENSE)

</div>

## What you can do

| Workflow | What the platform provides |
| --- | --- |
| **Ask about agronomy** | Retrieve agricultural documents with semantic search, BM25, reranking, and knowledge-graph context; generate source-aware explanations through local RAG. |
| **Run a specialist** | Estimate irrigation needs, assess climate and pest signals, review soil inputs, or coordinate several specialists with the farm copilot. |
| **Follow a field** | Save a confirmed boundary, process Sentinel-2 imagery, compare dated vegetation and moisture indices, and review scouting alerts. |
| **Chat with evidence** | Ask about a selected field and period, then inspect the measurements and imagery behind the answer. |
| **Integrate securely** | Use authenticated FastAPI endpoints, bounded public web search, and allowlisted MCP tool discovery. |

Agronomic calculations use deterministic functions. Operational recommendations carry warnings and confirmation requirements where appropriate. Satellite alerts support scouting; their thresholds and local usefulness still need field validation.

## Architecture

### Application

Three execution paths share the API: agriculture specialists, local knowledge retrieval, and field monitoring. The satellite worker runs separately from HTTP requests.

[![Application architecture: authenticated API, agriculture agents, local RAG, and satellite monitoring](docs/architecture/application-architecture.png)](docs/architecture/application-architecture.svg)

By default, `/query` uses the existing local document pipeline with Ollama, or direct Bedrock Converse inference when `RAG_PROVIDER=bedrock`. Set `mode: "rag"` to use the shared public-document retrieval and evidence packer with either generator. It returns the selected evidence, sources, status and request ID. Field chat has its own tools for measured satellite evidence and optional agronomy retrieval.

### AWS deployment

The Terraform stack places the API on private EC2 behind an HTTPS Application Load Balancer protected by AWS WAF. GitHub Actions authenticates through OIDC, publishes images to ECR, and deploys through Systems Manager. Enabling farm monitoring adds a private raster worker and Multi-AZ RDS PostgreSQL.

[![AWS deployment architecture with official service icons for WAF, load balancing, EC2, RDS, Bedrock, CloudWatch, IAM, ECR, Systems Manager, and S3](docs/architecture/aws-deployment-architecture.png)](docs/architecture/aws-deployment-architecture.svg)

Solid arrows show application traffic; dashed arrows show protection and control-plane relationships. VPC networking, subnet routes, outbound connectivity, and the TLS certificate are deployment inputs. The S3 bucket shown holds Terraform state. Optional raster storage uses a separately configured bucket.

Click either diagram for the scalable SVG. Service logos come from the official [AWS Architecture Icons](https://aws.amazon.com/architecture/icons/) package and are embedded in the SVGs; the PNG previews display without external icon requests.

## Get started

Use **Python 3.12** for the checked-in dependency versions. Ollama is needed for local RAG; deterministic specialist endpoints can run without a local model.

The [runtime guide](docs/runtime-profiles.md) describes isolated, hash-locked profiles for the API/worker, local RAG, CI and evaluation. The default Docker image uses the API/worker profile; building a local RAG image requires `--build-arg RUNTIME_PROFILE=local` and separate model/index artifacts.

### 1. Install

```bash
git clone https://github.com/mahdiyoussef/agents-for-agriculture.git
cd agents-for-agriculture
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Configure local access

Edit `.env` and set these values:

```dotenv
API_REQUIRE_AUTH=true
API_AUTH_MODE=local
API_ADMIN_USERNAME=admin
API_ADMIN_PASSWORD=replace-with-your-local-password
JWT_SECRET=replace-with-a-random-secret-at-least-32-characters-long
RAG_PROVIDER=local
EMBEDDING_DEVICE=cpu
AGENT_MEMORY_DB=./data/agent-memory.sqlite3
```

Generate a JWT secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. The local memory path above is writable when running from a checkout. For deployments, use a password hash and managed secret storage as described in the [deployment guide](infra/terraform/README.md).

### 3. Start the API

```bash
uvicorn src.api.app:app --env-file .env --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://localhost:8000/docs) or check [health](http://localhost:8000/health). The supported entry point is `src.api.app:app`; the legacy adapter import remains available for compatibility.

### 4. Try the irrigation specialist

Request an access token:

```bash
curl -s http://localhost:8000/auth/token \
  -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"replace-with-your-local-password"}'
```

Copy `access_token` from the response into a shell variable:

```bash
export TOKEN='paste-access-token-here'

curl -s http://localhost:8000/agents/irrigation/run \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "How much should I irrigate?",
    "farm_id": "demo-farm",
    "context": {
      "evapotranspiration_mm": 5,
      "rainfall_mm": 1,
      "crop_coefficient": 1,
      "efficiency": 0.8
    }
  }'
```

These inputs produce an estimated **5.0 mm** irrigation requirement, with `requires_confirmation: true`. The formula is `max(0, ET × crop coefficient − rainfall) / efficiency`; it uses the period represented by your inputs.

## Ask questions over your documents

Start Ollama and download the configured model:

```bash
ollama pull llama3.2:3b
python -m spacy download en_core_web_sm
```

Place source PDFs under `documents/`, then ingest and query:

```bash
python src/ingest.py
python src/main.py --query "What are the best practices for drip irrigation?"
```

For the interactive CLI, run `python src/main.py`. Commands include `/react`, `/eval`, `/clear`, and `/quit`.

With `RAG_PROVIDER=local`, the authenticated HTTP path is:

```bash
curl -s http://localhost:8000/query \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"question":"How does soil moisture affect irrigation scheduling?"}'
```

Retrieval combines multilingual embeddings, ChromaDB, BM25, cross-encoder reranking, and a NetworkX knowledge graph. Model and retrieval defaults live in [src/config/config.py](src/config/config.py); API settings live in [src/api/settings.py](src/api/settings.py). Re-ingest when changing the embedder or chunking configuration so the index matches the runtime.

To use managed inference, set `RAG_PROVIDER=bedrock`, `AWS_REGION`, and an accessible `BEDROCK_MODEL_ID`, and provide AWS credentials through the standard credential chain or an instance role. Bedrock Guardrails can be enabled with `BEDROCK_GUARDRAIL_ID` and `BEDROCK_GUARDRAIL_VERSION`.

## Agriculture specialists

The registry exposes ten agents through `GET /agents` and `POST /agents/{agent_name}/run`.

| Agent name | Responsibility |
| --- | --- |
| `irrigation` | Estimate irrigation depth from evapotranspiration, rainfall, crop coefficient, and efficiency. |
| `soil-health` | Calculate nutrient deficits from supplied targets and laboratory values. |
| `crop-disease` | Assess symptoms preliminarily and require agronomist confirmation before treatment. |
| `pest-monitoring` | Compare trap counts and raise integrated-pest-management warnings. |
| `crop-planning` | Check basic rotation conflicts and planning constraints. |
| `climate-risk` | Detect frost and heat-stress thresholds. |
| `market-intelligence` | Estimate net revenue from quantity, price, and costs. |
| `traceability` | Check whether a harvest batch has a usable event timeline. |
| `extension` | Provide a starting point for localized, retrieval-backed guidance. |
| `farm-copilot` | Coordinate specialist assessments and propagate warnings and confirmation needs. |

Agent memory is scoped by authenticated user and farm, persisted in SQLite, bounded by entry count, and expired by retention policy. Users can inspect and delete it through `/agents/memory`.

## Satellite farm monitoring

The browser workspace at **`/farm-monitor`** brings together field onboarding, image layers, trends, alerts, and chat.

For a local pilot, add an absolute database path to `.env`:

```dotenv
FARM_MONITOR_DB=/absolute/path/to/agents-for-agriculture/data/farm-monitor.sqlite3
```

Restart the API so it loads that value. In a second terminal, activate the same virtual environment and start the worker with the same path:

```bash
FARM_MONITOR_DB=/absolute/path/to/agents-for-agriculture/data/farm-monitor.sqlite3 \
  python -m src.infrastructure.satellite.worker
```

Then open [the farm workspace](http://localhost:8000/farm-monitor):

1. Sign in, create a farm, and locate your field.
2. Draw or upload a GeoJSON boundary and confirm it.
3. Follow the field to queue historical imagery and ongoing discovery.
4. Open dated RGB, NDVI, or NDMI layers, compare observations, and inspect coverage.
5. Ask a question about the selected field or review a scouting alert.

The worker needs access to Earth Search and public Sentinel-2 assets. Image-assisted chat needs a Bedrock Converse model with PNG support. The text path uses the same measured evidence; optional local agronomy retrieval is enabled with `FARM_MONITOR_AGRONOMY_RAG=true` when a compatible index is available.

SQLite is the single-worker local pilot option. Set `FARM_MONITOR_DATABASE_URL` on both API and worker to share PostgreSQL across hosts. Raster archives live in the database by default; `FARM_MONITOR_ARTIFACT_BUCKET` enables the S3 adapter when you separately provision its bucket and access permissions. The processing queue remains database-backed.

The [pilot plan](docs/farm-satellite-monitoring-plan.md) describes quality gates, provenance, alert validation, and future work. Its proposed delivery stages should be read alongside the implementation and deployment guide.

## API at a glance

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Liveness; no authentication required. |
| `POST /auth/token` | Issue a local JWT; unavailable in OIDC mode. |
| `POST /query` | Run the selected model provider or route to an agriculture agent. |
| `GET /agents` · `POST /agents/{name}/run` | Discover and run specialists. |
| `GET /agents/memory` · `DELETE /agents/memory` | Inspect or clear scoped agent memory. |
| `POST /web/search` | Run bounded public web search. |
| `GET /mcp/{server_index}/tools` | Discover tools on an allowlisted MCP server. |
| `/farms/*` · `/fields/*` · `/jobs/*` | Manage monitored fields, imagery, jobs, alerts, and field chat when monitoring is configured. |

Use `/docs` for complete schemas and the enabled farm routes. Protected endpoints require `Authorization: Bearer <token>`. Input validation, prompt-injection checks, response redaction, explicit CORS configuration, and request rate limits are applied at the API boundary.

## Deploy on AWS

The [Terraform deployment guide](infra/terraform/README.md) covers state bootstrap, networking inputs, SSM configuration, GitHub environment settings, and the optional satellite stack.

- **Runtime:** private EC2, HTTPS ALB, WAF IP rate limiting, and Bedrock model access.
- **Delivery:** GitHub Actions OIDC, ECR image publishing, and Systems Manager Run Command. The separate manual CD workflow is currently disabled; see the [activation guide](docs/ci.md#aws-deployment).
- **Operations:** CloudWatch log group and infrastructure alarms; encrypted, versioned Terraform state in S3.
- **Optional monitoring:** a separate EC2 worker and encrypted Multi-AZ PostgreSQL 16 on RDS.

Application containers run as a non-root user with a read-only root filesystem and a writable memory volume. `docker compose up --build` starts the API and satellite worker locally; configure `.env` and a model provider reachable from the containers first. A local Ollama service needs a container-reachable address rather than container-local `localhost`.

## Development and evaluation

GitHub Actions runs regression tests and infrastructure validation on every push
and pull request. See the [CI guide](docs/ci.md) for local reproduction, reports,
and deployment configuration.

```bash
python -m compileall -q src
python -m pip install -r requirements-ci.txt
bash scripts/ci.sh
make eval
make farm-eval
```

`make eval` runs the dependency-free static evaluation harness. `make farm-eval` exercises deterministic satellite-quality and alert scenarios. PostgreSQL integration tests use `FARM_MONITOR_TEST_POSTGRES`; some weather tests depend on live provider availability.

The gold dataset includes English, French, Arabic, and Darija examples. Its test split is frozen. Proxy metrics and heuristic confidence are not calibrated measures of agronomic correctness; see the [evaluation policy](eval/README.md) and [gold-set review status](src/evaluation_data/CHANGELOG.md).

```text
src/
  api/                  Authenticated API and farm web workspace
  agents/agriculture/   Specialist contracts, registry, calculations, memory
  application/          Services, agent orchestration, evaluation
  core/                 Domain entities and protocols
  document_processing/  Extraction, semantic chunking, metadata
  embeddings/           Embedding generation and vector storage
  retrieval/            Hybrid retrieval, routing, enhancement, reranking
  generation/           Local generation and conversation orchestration
  knowledge_graph/      Entity extraction and graph traversal
  infrastructure/       Weather, satellite workers, persistence, integrations
  adapters/             Compatibility API and CLI entry points
```

Use type hints and public-function docstrings. Add focused regression coverage when changing behavior, and preserve documented entry points. The recent function-consolidation audit and retained candidates are in [refactoring notes](docs/refactoring-notes.md).

## Documentation

| Guide | Contents |
| --- | --- |
| [Product backlog](docs/product-backlog.md) | Prioritized stories, dependencies, acceptance criteria, and implementation progress. |
| [Architecture and evaluation roadmap](docs/architecture-and-evaluation-roadmap.md) | Research-backed implementation plan, DeepEval/judge calibration, experiments, budget, and portfolio evidence. |
| [Continuous integration](docs/ci.md) | GitHub Actions checks, local CI, reports, and deployment controls. |
| [Runtime and evidence guide](docs/runtime-profiles.md) | Locked profiles, shared query modes, model lifecycle, ingestion provenance and real-model smoke checks. |
| [AWS deployment](infra/terraform/README.md) | Infrastructure, SSM secrets, CI/CD, RDS, and migration. |
| [Satellite pilot plan](docs/farm-satellite-monitoring-plan.md) | Agronomic validation, geospatial quality, release criteria, and roadmap. |
| [Evaluation harness](eval/README.md) | Run format, proxy metrics, statistical intervals, and judge policy. |
| [RAG evaluation tests](tests/README.md) | Domain QA dataset and optional model-based evaluation. |
| [Gold evaluation data](src/evaluation_data/README.md) | Dataset schema, frozen splits, and review requirements. |
| [Diagram assets](docs/architecture/README.md) | Editable SVGs, PNG previews, and official AWS icon attribution. |
| [Configuration template](.env.example) | API, provider, memory, and integration settings. |

## License

Licensed under the [Apache License, Version 2.0](LICENSE). AWS service icons are AWS assets used under the terms accompanying the [AWS Architecture Icons](https://aws.amazon.com/architecture/icons/) package; see the [asset notes](docs/architecture/README.md).
