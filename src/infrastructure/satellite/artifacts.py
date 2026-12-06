"""Private raster artifact storage adapter (inline database blobs or encrypted S3)."""

from __future__ import annotations

import logging
import os
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_S3_POINTER_PREFIX = b"s3://"


class ArtifactStore:
    """Store and retrieve compressed field raster archives with optional S3 backing."""

    def __init__(
        self,
        bucket: str = "",
        prefix: str = "",
        region: str = "",
        kms_key_id: str = "",
        s3_client: Any = None,
    ):
        self.bucket = bucket.strip()
        clean_prefix = prefix.strip().strip("/")
        self.prefix = f"{clean_prefix}/" if clean_prefix else ""
        self.region = region.strip()
        self.kms_key_id = kms_key_id.strip()
        self._s3_client = s3_client

    @classmethod
    def configured(cls) -> "ArtifactStore":
        return cls(
            bucket=os.getenv("FARM_MONITOR_ARTIFACT_BUCKET", ""),
            prefix=os.getenv("FARM_MONITOR_ARTIFACT_PREFIX", "farm-monitor"),
            region=os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "")),
            kms_key_id=os.getenv("FARM_MONITOR_ARTIFACT_KMS_KEY_ID", ""),
        )

    @property
    def uses_s3(self) -> bool:
        return bool(self.bucket)

    def _client(self):
        if self._s3_client is None:
            import boto3

            kwargs = {"region_name": self.region} if self.region else {}
            self._s3_client = boto3.client("s3", **kwargs)
        return self._s3_client

    def object_key(self, farm_id: str, field_id: str, version: int, observation_id: str) -> str:
        return f"{self.prefix}farms/{farm_id}/fields/{field_id}/v{version}/{observation_id}.npz"

    def put_raster(
        self, farm_id: str, field_id: str, version: int, observation_id: str, data: bytes,
    ) -> bytes:
        """Persist raster bytes to S3 when configured, or return inline bytes for DB storage."""
        if not self.uses_s3:
            return data
        key = self.object_key(farm_id, field_id, version, observation_id)
        extra: dict[str, Any] = {"ContentType": "application/octet-stream"}
        if self.kms_key_id:
            extra["ServerSideEncryption"] = "aws:kms"
            extra["SSEKMSKeyId"] = self.kms_key_id
        else:
            extra["ServerSideEncryption"] = "AES256"
        self._client().put_object(Bucket=self.bucket, Key=key, Body=data, **extra)
        return f"s3://{self.bucket}/{key}".encode("utf-8")

    def get_raster(self, stored: bytes) -> bytes:
        """Load raster bytes from either inline blob storage or an S3 pointer."""
        if not stored.startswith(_S3_POINTER_PREFIX):
            return stored
        parsed = urlsplit(stored.decode("utf-8"))
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        if self.bucket and bucket != self.bucket:
            raise ValueError("Raster artifact bucket mismatch")
        response = self._client().get_object(Bucket=bucket, Key=key)
        return response["Body"].read()

    def delete_farm(self, farm_id: str) -> int:
        """Remove all private raster artifacts stored for a deleted farm."""
        if not self.uses_s3:
            return 0
        prefix = f"{self.prefix}farms/{farm_id}/"
        client = self._client()
        deleted = 0
        continuation: str | None = None
        while True:
            params: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if continuation:
                params["ContinuationToken"] = continuation
            page = client.list_objects_v2(**params)
            objects = [{"Key": item["Key"]} for item in page.get("Contents", [])]
            if objects:
                client.delete_objects(Bucket=self.bucket, Delete={"Objects": objects, "Quiet": True})
                deleted += len(objects)
            if not page.get("IsTruncated"):
                break
            continuation = page.get("NextContinuationToken")
        return deleted
