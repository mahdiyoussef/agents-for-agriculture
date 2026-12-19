# Continuous integration

[The GitHub Actions workflow](../.github/workflows/ci-cd.yml) runs on every branch
push, pull request, and manual dispatch. It needs no AWS secrets for CI.

## Checks

The `test` job uses Python 3.12 and PostgreSQL 16. It installs
[requirements-ci.txt](../requirements-ci.txt), verifies database connectivity,
and runs [scripts/ci.sh](../scripts/ci.sh):

1. Verify installed dependency compatibility with `pip check`.
2. Compile application, tests, scripts, and evaluation modules.
3. Run all pytest tests except those already marked `slow`, including API,
   safety, SQLite, PostgreSQL, and geospatial regression tests.
4. Generate the static evaluation inventory and run the curated satellite
   evaluation, failing if any scenario fails.

Live weather and model-loading tests marked `slow` are excluded from the default
regression gate. CI uses existing fallback paths for optional model dependencies;
it does not download model weights or verify the full production LLM stack.
The separate CI dependency set does not replace production `requirements.txt`.

All four Python profiles are hash-locked for Python 3.12; see the
[runtime guide](runtime-profiles.md). The `runtime` job builds the actual default
Docker image and runs `scripts/smoke_runtime.py` with networking disabled, a
read-only filesystem and temporary `/tmp` storage. It checks production imports,
health, authentication and deterministic irrigation. It makes no provider calls
and does not load local embedding or generation weights.

The separate [manual evaluation workflow](../.github/workflows/evaluation.yml)
installs the isolated evaluation lock and exercises the real DeepEval SDK using
fake schema-driven judge responses. It receives no AWS credentials and makes
zero model API calls. A passing SDK check establishes compatibility, not system
quality or judge calibration. Paid evaluations remain an explicitly authorized
local operation described in the [evaluation guide](../eval/README.md).

JUnit results and evaluation reports are uploaded as the `ci-reports` artifact,
including on failed checks when files were produced. Generated reports live in
`.ci-reports/`, not the tracked evaluation baselines. The job also audits the CI
dependency set with `pip-audit`; audit failures fail the job.

The `terraform` job pins Terraform 1.10.5, checks formatting recursively, and
initializes and validates the application and state-bootstrap configurations.
Backend access is disabled, so this job does not need an AWS account or state
bucket. Provider lock files record the validated AWS provider version.

## Run locally

Use an isolated Python 3.12 environment:

```bash
python3.12 -m venv .venv-ci
source .venv-ci/bin/activate
python -m pip install -r requirements-ci.txt
bash scripts/ci.sh
```

`make ci` runs the same script. `make test` runs the offline pytest suite.
Without `FARM_MONITOR_TEST_POSTGRES`, only PostgreSQL-dependent cases are skipped.
To include them, start a disposable local service:

```bash
docker run --rm -d --name agriculture-test-postgres \
  -e POSTGRES_PASSWORD=monitor-test \
  -p 127.0.0.1:5432:5432 postgres:16
# Wait until this command succeeds before starting tests:
docker exec agriculture-test-postgres pg_isready -U postgres
export FARM_MONITOR_TEST_POSTGRES=postgresql://postgres:monitor-test@localhost:5432/postgres
bash scripts/ci.sh
docker stop agriculture-test-postgres
```

Use a disposable database: integration tests create and remove their own schemas.
`PYTHON` selects the interpreter and `CI_REPORT_DIR` selects the report directory.
Extra script arguments are passed to pytest, for example
`bash scripts/ci.sh -k irrigation`. To include live/model tests explicitly, run
`python -m pytest -m slow` separately in a suitable runtime environment.

To reproduce the CI dependency audit:

```bash
python -m pip install pip-audit
python -m pip_audit -r requirements-ci.txt
```

## AWS deployment

Deployment is **disabled in the checked-in configuration**. The separate
[CD workflow](../.github/workflows/cd.yml) accepts only manual dispatch; both its
validation and deployment jobs have a literal `false` condition. Pushes, successful
CI runs, and repository variables cannot enable it. The CI workflow contains no
deployment job.

The [CD script](../scripts/cd.sh) is also disabled by default. Running
`bash scripts/cd.sh` exits before invoking AWS, Docker, or the SSM helper unless
`ENABLE_AWS_DEPLOY=true` is explicitly supplied. The script builds and publishes a
commit-tagged ECR image if needed, then uses the existing SSM deployment helper
for the API and optional worker. The host script performs health checks and
restores the previous container on a failed startup.

When deployment is ready:

1. Configure the protected `production` environment and AWS values from the
   [deployment guide](../infra/terraform/README.md).
2. Replace `false` with `true` in **both** CD job conditions, retaining the `main`
   branch restriction. Rename the workflow to remove “disabled” if desired.
3. Manually run CD on `main`. It first calls the reusable CI workflow, then waits
   for any production approval, audits full runtime dependencies, authenticates
   through OIDC, and publishes/deploys. The job explicitly enables the CD script.

A full `requirements.txt` dependency audit remains a release gate before AWS
authentication, image publishing, or SSM deployment. Runtime dependency conflicts
or vulnerabilities block a release even if the offline regression suite passes.
For direct script execution after activation, provide `REGISTRY`, `RELEASE_SHA`,
`EC2_INSTANCE_ID`, and `AWS_REGION` in an already authenticated AWS/ECR session;
optional worker and SSM parameter values match the workflow configuration.

CI configuration does not enforce branch protection by itself. In GitHub branch
rules, require the `test`, `runtime` and `terraform` status checks before merging to `main`.

[GitHub's Python CI guide](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
