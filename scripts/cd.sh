#!/usr/bin/env bash
# Publish one commit-tagged image and deploy it through Systems Manager.
# Disabled by default, including when this script is run directly.
set -euo pipefail

if [[ "${ENABLE_AWS_DEPLOY:-false}" != "true" ]]; then
  echo "CD is disabled. No image will be published and no deployment will run."
  exit 0
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${REGISTRY:?Set the authenticated ECR registry}"
: "${RELEASE_SHA:?Set the commit SHA to deploy}"
: "${EC2_INSTANCE_ID:?Set the API EC2 instance ID}"
: "${AWS_REGION:?Set the AWS region}"
config_parameter="${APP_CONFIG_PARAMETER:-/agriculture-rag/production/env}"
worker_parameter="${FARM_MONITOR_WORKER_CONFIG_PARAMETER:-/agriculture-rag/production/farm-worker-env}"
cd_python="${PYTHON:-python3}"
image="$REGISTRY/agriculture-rag:$RELEASE_SHA"

if ! aws ecr describe-images --region "$AWS_REGION" --repository-name agriculture-rag \
  --image-ids "imageTag=$RELEASE_SHA" >/dev/null 2>&1; then
  docker build -t "$image" .
  docker push "$image"
fi

"$cd_python" scripts/deploy_ssm.py api "$EC2_INSTANCE_ID" "$image" "$AWS_REGION" "$config_parameter"
if [[ -n "${FARM_MONITOR_WORKER_INSTANCE_ID:-}" ]]; then
  "$cd_python" scripts/deploy_ssm.py worker "$FARM_MONITOR_WORKER_INSTANCE_ID" \
    "$image" "$AWS_REGION" "$worker_parameter"
fi
