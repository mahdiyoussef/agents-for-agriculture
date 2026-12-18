"""Exercise deployment orchestration with stubbed tools; never contact AWS."""

import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cd.sh"


@pytest.fixture
def deployment_env(tmp_path):
    log = tmp_path / "calls.log"
    for tool in ("aws", "docker", "fake-python"):
        stub = tmp_path / tool
        stub.write_text(
            '#!/usr/bin/env bash\nset -eu\n'
            f'printf "%s\\n" "{tool} $*" >> "$CD_CALL_LOG"\n'
            'if [[ "$1" == "ecr" && "${IMAGE_EXISTS:-true}" == "false" ]]; then exit 1; fi\n'
        )
        stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", CD_CALL_LOG=str(log),
               PYTHON=str(tmp_path / "fake-python"), REGISTRY="example.ecr.test",
               RELEASE_SHA="abc123", EC2_INSTANCE_ID="i-api", AWS_REGION="us-east-1")
    env.pop("ENABLE_AWS_DEPLOY", None)
    env.pop("FARM_MONITOR_WORKER_INSTANCE_ID", None)
    return env, log


@pytest.mark.parametrize("enabled", [None, "false", "TRUE"])
def test_cd_is_disabled_without_explicit_opt_in(deployment_env, enabled):
    env, log = deployment_env
    if enabled is not None:
        env["ENABLE_AWS_DEPLOY"] = enabled
    result = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert result.returncode == 0
    assert "CD is disabled" in result.stdout
    assert not log.exists()


@pytest.mark.parametrize("image_exists", ["true", "false"])
def test_cd_reuses_or_publishes_image_then_deploys_both_components(deployment_env, image_exists):
    env, log = deployment_env
    env.update(ENABLE_AWS_DEPLOY="true", IMAGE_EXISTS=image_exists,
               FARM_MONITOR_WORKER_INSTANCE_ID="i-worker")
    subprocess.run(["bash", str(SCRIPT)], env=env, check=True, capture_output=True, text=True)
    calls = log.read_text().splitlines()
    assert calls[0].startswith("aws ecr describe-images")
    builds = [call for call in calls if call.startswith("docker ")]
    assert builds == ([] if image_exists == "true" else [
        "docker build -t example.ecr.test/agriculture-rag:abc123 .",
        "docker push example.ecr.test/agriculture-rag:abc123",
    ])
    assert calls[-2].startswith("fake-python scripts/deploy_ssm.py api i-api ")
    assert calls[-1].startswith("fake-python scripts/deploy_ssm.py worker i-worker ")
