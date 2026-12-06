#!/usr/bin/env bash
# Executed on the target through SSM with component, image, region, and parameter as arguments.
set -euo pipefail
component=$1
image=$2
region=$3
parameter=$4

case "$component" in
  api)
    container=agriculture-rag
    runtime_options=(-p 8000:8000 --mount type=volume,source=agriculture-rag-memory,target=/var/lib/agriculture-rag)
    command=()
    ;;
  worker)
    container=agriculture-farm-monitor-worker
    runtime_options=()
    command=(python -m src.infrastructure.satellite.worker)
    ;;
  *) exit 2 ;;
esac

umask 077
env_file=$(mktemp "/opt/agriculture-rag/$component-env.XXXXXX")
ca_file=/opt/agriculture-rag/rds-ca.pem
trap 'rm -f "$env_file"' EXIT
aws ecr get-login-password --region "$region" |
  docker login --username AWS --password-stdin "${image%%/*}"
aws ssm get-parameter --region "$region" --name "$parameter" --with-decryption   --query Parameter.Value --output text > "$env_file"
docker pull "$image"

if grep -q '^FARM_MONITOR_DATABASE_URL=.' "$env_file"; then
  ca_download=$(mktemp /opt/agriculture-rag/rds-ca.XXXXXX)
  trap 'rm -f "$env_file" "$ca_download"' EXIT
  curl --fail --silent --show-error --retry 2 --max-time 30     https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem -o "$ca_download"
  chmod 644 "$ca_download"
  mv "$ca_download" "$ca_file"
  db_options=(--mount "type=bind,source=$ca_file,target=/etc/rds-ca.pem,readonly"
    -e PGSSLMODE=verify-full -e PGSSLROOTCERT=/etc/rds-ca.pem)
  docker run --rm --env-file "$env_file" "${db_options[@]}" --entrypoint python "$image" -c '
from src.infrastructure.satellite.store import MonitorStore

with MonitorStore.configured().connect() as db:
    db.execute("SELECT 1")
'
  runtime_options+=("${db_options[@]}")
elif [[ "$component" == worker ]]; then
  echo "The remote worker requires FARM_MONITOR_DATABASE_URL." >&2
  exit 1
fi

if [[ "$component" == api ]]; then
  docker volume create agriculture-rag-memory >/dev/null
  docker run --rm --env-file "$env_file" --entrypoint python "$image" -c     'from src.api.settings import APISettings; APISettings().validate()'
fi

previous=false
if docker container inspect "$container-previous" >/dev/null 2>&1; then
  echo "A previous deployment is awaiting recovery for $container." >&2
  exit 1
fi
if docker container inspect "$container" >/dev/null 2>&1; then
  docker stop "$container" >/dev/null
  docker rename "$container" "$container-previous"
  previous=true
fi
rollback() {
  docker rm -f "$container" >/dev/null 2>&1 || true
  if [[ "$previous" == true ]]; then
    docker rename "$container-previous" "$container"
    docker start "$container" >/dev/null
  fi
}
if ! docker run -d --name "$container" --restart unless-stopped --env-file "$env_file"   --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges   --log-opt max-size=20m --log-opt max-file=3 "${runtime_options[@]}" "$image" "${command[@]}"; then
  rollback
  exit 1
fi
ready=false
for attempt in {1..15}; do
  if [[ "$component" == api ]]; then
    if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      ready=true
      break
    fi
  elif [[ "$attempt" -ge 3 && "$(docker inspect -f '{{.State.Running}} {{.RestartCount}}' "$container")" == "true 0" ]]; then
    ready=true
    break
  fi
  sleep 2
done
if [[ "$ready" != true ]]; then
  rollback
  exit 1
fi
if [[ "$previous" == true ]]; then
  docker rm "$container-previous" >/dev/null
fi
