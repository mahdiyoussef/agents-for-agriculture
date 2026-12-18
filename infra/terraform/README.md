# AWS deployment

This directory provisions the production baseline:

- Private EC2 host running the API container
- Public Application Load Balancer with HTTPS
- ECR repository with scan-on-push
- Bedrock and SSM permissions for the EC2 role
- GitHub Actions OIDC deployment role
- AWS WAF rate limiting and CloudWatch alarms
- Encrypted S3 Terraform state bootstrap

Terraform 1.10 or newer is required because the S3 backend uses native state locking.

## Bootstrap state

Run this once from `bootstrap_state/` with a globally unique bucket name:

```bash
terraform -chdir=bootstrap_state init
terraform -chdir=bootstrap_state apply \
  -var='state_bucket_name=your-unique-state-bucket'
```

Copy `backend.hcl.example` to `backend.hcl`, set the bucket name, and initialize
the main stack:

```bash
cp backend.hcl.example backend.hcl
terraform init -backend-config=backend.hcl
terraform validate
terraform plan -var-file=terraform.tfvars
```

## Application configuration

Create an SSM `SecureString` at the value of `app_config_parameter_name`. Its value
must be an environment-file payload containing at least:

```text
API_REQUIRE_AUTH=true
API_AUTH_MODE=local
JWT_SECRET=<random-value-at-least-32-characters>
API_ADMIN_PASSWORD_HASH=<PBKDF2 hash generated with python scripts/generate_password_hash.py>
RAG_PROVIDER=bedrock
AWS_REGION=<deployment-region>
BEDROCK_MODEL_ID=<approved-model-id>
AGENT_MEMORY_DB=/var/lib/agriculture-rag/agent-memory.sqlite3
AGENT_MEMORY_MAX_ENTRIES=20
AGENT_MEMORY_RETENTION_DAYS=90
```

For Cognito/Auth0/Okta, set `API_AUTH_MODE=oidc`, `OIDC_ISSUER`, and
`OIDC_AUDIENCE`; local `/auth/token` issuance is then disabled.

Do not commit this value or place it in Terraform variables. The EC2 role reads it
only during deployment through Systems Manager.
The deployment creates a named Docker volume, `agriculture-rag-memory`, mounted at
`/var/lib/agriculture-rag`, so bounded agent memory survives container replacement
while remaining local to the private EC2 host.

## GitHub environment

Deployment is currently disabled. The separate manual CD workflow has literal
`false` job conditions; CI never deploys on push. When ready, follow the activation
steps in the [CI/CD guide](../../docs/ci.md). Full CI validation and the runtime
dependency audit must pass before release.

Create a protected `production` environment with:

- Secret `AWS_DEPLOY_ROLE_ARN`: output `github_deploy_role_arn`
- Secret `EC2_INSTANCE_ID`: output `aws_instance.api.id`
- Variable `AWS_REGION`
- Variable `APP_CONFIG_PARAMETER`

Require an approval before the deployment job can run.

## Satellite farm monitoring

Set `farm_monitor_enabled = true` and provide two private database subnets in
different availability zones. Terraform provisions an encrypted, private,
Multi-AZ PostgreSQL 16 instance, a private SSM-managed worker, and a database
storage alarm. The API and worker security groups can reach the database on
port 5432. The worker subnet needs HTTPS egress through NAT for SSM, ECR,
Earth Search and the public Sentinel-2 assets. Review the Terraform plan and
estimated AWS costs before provisioning.

1. Use the RDS-managed administrator secret to create a dedicated application
   login. Give it ownership of a dedicated schema in the `farm_monitor`
   database and configure its search path to use that schema. Keep the
   administrator login out of application configuration.
2. Set `FARM_MONITOR_DATABASE_URL` in the API SecureString and in the worker
   SecureString. Both processes need access to the same database and schema.
   Use the RDS endpoint from `farm_monitor_db_endpoint`. The EC2 deployment
   mounts the official RDS CA bundle as `/etc/rds-ca.pem` and uses
   `verify-full` by default. Use a URI-encoded password for a PostgreSQL URL.
   Keep the API's existing environment values in the API parameter. The
   worker parameter only needs the database URL. If you encrypt the SSM
   parameter with a customer-managed key, grant the relevant host role
   decrypt access for that parameter.
3. For a fresh install, use the GitHub `production` environment to set
   `FARM_MONITOR_WORKER_INSTANCE_ID` from the Terraform output. Set
   `FARM_MONITOR_WORKER_CONFIG_PARAMETER` only if the default
   `/agriculture-rag/production/farm-worker-env` differs from the chosen
   SSM path. The workflow deploys both processes from the same commit-tagged
   image and waits for their SSM command results. The existing API instance
   is selected by `EC2_INSTANCE_ID`.
4. Open `/farm-monitor` through the existing HTTPS entry point. Verify one
   field can enqueue a short backfill, complete the job, and open the source
   imagery before onboarding growers.

For an existing SQLite pilot, stop writes from the old API and worker before
taking a backup or migrating. Run the following from a network location that
can reach RDS, with the new database URL and TLS CA in the environment. The
migration copies the source data and IDs to an empty target in one transaction.
Jobs interrupted during the source run are queued in the target. Keep the
SQLite backup until the PostgreSQL-backed API and worker are verified.

```bash
python -m src.infrastructure.satellite.migrate /path/to/farm-monitor.sqlite3
```

PostgreSQL stores the queue and compressed raster snapshots together with
observation evidence. Workers renew their claims while processing and another
worker can reclaim an expired job after ten minutes. A claim attempt must still
be current when publishing results. Track RDS storage before increasing the
field count or backfill limits. S3 raster storage and an external queue remain
separate scaling work.

[RDS certificate bundles](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/UsingWithRDS.SSL.html)
