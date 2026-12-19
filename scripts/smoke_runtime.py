"""Exercise actual production imports and authenticated deterministic routes offline."""

import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    """Require real geospatial/API libraries, but neither cloud access nor model weights."""
    from fastapi.testclient import TestClient
    from src.api.app import create_app
    from src.api.settings import APISettings
    from src.infrastructure.satellite import imagery, worker
    from src.api.providers import BedrockProvider

    with patch.dict(os.environ, {"AWS_ACCESS_KEY_ID": "offline-fixture", "AWS_SECRET_ACCESS_KEY": "offline-fixture",
                                 "AWS_SESSION_TOKEN": "offline-fixture", "AWS_EC2_METADATA_DISABLED": "true"}):
        provider = BedrockProvider("us-east-1", "offline-fixture-model")
        assert provider.client.meta.service_model.service_name == "bedrock-runtime"
        provider.close()

    with tempfile.TemporaryDirectory() as directory:
        settings = APISettings(jwt_secret="runtime-smoke-secret-at-least-32-characters", admin_password="smoke-only",
                               agent_memory_db=str(Path(directory) / "memory.sqlite3"), provider="bedrock")
        with TestClient(create_app(settings)) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/agents").status_code == 401
            token = client.post("/auth/token", json={"username": "admin", "password": "smoke-only"}).json()["access_token"]
            response = client.post("/agents/irrigation/run", headers={"Authorization": f"Bearer {token}"}, json={
                "question": "Estimate irrigation", "context": {"evapotranspiration_mm": 5, "rainfall_mm": 1, "efficiency": .8}})
            assert response.status_code == 200, response.text
            assert "5.0 mm" in response.json()["answer"]
            assert response.json()["requires_confirmation"]
        print(json.dumps({"status": "passed", "provider_calls": 0, "model_weights_loaded": False,
                          "checks": ["production_imports", "bedrock_client_initialization", "health", "authentication", "deterministic_irrigation"]}))


if __name__ == "__main__":
    main()
