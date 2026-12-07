"""Durable object storage primitives for Phase 5 uploads.

The local adapter is deliberately useful for development and tests. The S3 adapter uses the
standard multipart API, so it also works with S3-compatible providers when an endpoint URL is
configured. Credentials are read only from Settings and are never logged.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import BinaryIO, Protocol

from app.core.config import Settings


class ObjectStoreError(RuntimeError):
    """A safe-to-report object storage failure."""


@dataclass(frozen=True)
class MultipartUpload:
    upload_id: str
    object_key: str


class ObjectStore(Protocol):
    def start_multipart(self, object_key: str, content_type: str | None = None) -> MultipartUpload: ...
    def upload_part(self, upload: MultipartUpload, part_number: int, body: BinaryIO | bytes) -> str: ...
    def complete_multipart(self, upload: MultipartUpload, parts: list[tuple[int, str]]) -> None: ...
    def abort_multipart(self, upload: MultipartUpload) -> None: ...
    def open_object(self, object_key: str) -> BinaryIO: ...
    def delete_object(self, object_key: str) -> None: ...


class LocalObjectStore:
    """Filesystem adapter for local development; each completed object is immutable."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def start_multipart(self, object_key: str, content_type: str | None = None) -> MultipartUpload:
        # A full object key can exceed the filesystem's per-component limit.
        upload_id = hashlib.sha256(object_key.encode("utf-8")).hexdigest()
        staging = self.root / ".multipart" / upload_id
        staging.mkdir(parents=True, exist_ok=True)
        return MultipartUpload(upload_id, object_key)

    def upload_part(self, upload: MultipartUpload, part_number: int, body: BinaryIO | bytes) -> str:
        staging = self.root / ".multipart" / upload.upload_id
        path = staging / f"{part_number:08d}.part"
        data = body.read() if hasattr(body, "read") else body
        path.write_bytes(data)
        return str(part_number)

    def complete_multipart(self, upload: MultipartUpload, parts: list[tuple[int, str]]) -> None:
        target = self.root / upload.object_key
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = self.root / ".multipart" / upload.upload_id
        with target.open("wb") as output:
            for number, _etag in sorted(parts):
                output.write((staging / f"{number:08d}.part").read_bytes())
        for part in staging.glob("*.part"):
            part.unlink(missing_ok=True)
        staging.rmdir()

    def abort_multipart(self, upload: MultipartUpload) -> None:
        staging = self.root / ".multipart" / upload.upload_id
        if staging.exists():
            for part in staging.glob("*.part"):
                part.unlink(missing_ok=True)
            staging.rmdir()

    def open_object(self, object_key: str) -> BinaryIO:
        try:
            return (self.root / object_key).open("rb")
        except OSError as exc:
            raise ObjectStoreError("Stored upload is unavailable.") from exc

    def delete_object(self, object_key: str) -> None:
        try:
            (self.root / object_key).unlink(missing_ok=True)
        except OSError as exc:
            raise ObjectStoreError("Stored upload could not be deleted.") from exc


class S3ObjectStore:
    """S3-compatible multipart adapter; boto3 is imported only when this backend is selected."""

    def __init__(self, settings: Settings):
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover - depends on deployment extras
            raise ObjectStoreError("S3 object storage requires the boto3 dependency.") from exc
        if not settings.s3_bucket or not settings.s3_access_key_id or not settings.s3_secret_access_key:
            raise ObjectStoreError("S3_BUCKET, S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY are required.")
        self.bucket = settings.s3_bucket
        self.client = boto3.client(
            "s3", endpoint_url=settings.s3_endpoint_url, region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key_id, aws_secret_access_key=settings.s3_secret_access_key,
        )

    def start_multipart(self, object_key: str, content_type: str | None = None) -> MultipartUpload:
        args = {"Bucket": self.bucket, "Key": object_key}
        if content_type:
            args["ContentType"] = content_type
        response = self.client.create_multipart_upload(**args)
        return MultipartUpload(response["UploadId"], object_key)

    def upload_part(self, upload: MultipartUpload, part_number: int, body: BinaryIO | bytes) -> str:
        response = self.client.upload_part(Bucket=self.bucket, Key=upload.object_key, UploadId=upload.upload_id, PartNumber=part_number, Body=body)
        return response["ETag"]

    def complete_multipart(self, upload: MultipartUpload, parts: list[tuple[int, str]]) -> None:
        self.client.complete_multipart_upload(Bucket=self.bucket, Key=upload.object_key, UploadId=upload.upload_id, MultipartUpload={"Parts":[{"PartNumber":n,"ETag":etag} for n,etag in sorted(parts)]})

    def abort_multipart(self, upload: MultipartUpload) -> None:
        self.client.abort_multipart_upload(Bucket=self.bucket, Key=upload.object_key, UploadId=upload.upload_id)

    def open_object(self, object_key: str) -> BinaryIO:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=object_key)["Body"]
        except Exception as exc:  # boto3 exceptions vary across providers
            raise ObjectStoreError("Stored upload is unavailable.") from exc

    def delete_object(self, object_key: str) -> None:
        try:
            self.client.delete_object(Bucket=self.bucket, Key=object_key)
        except Exception as exc:  # boto3 exceptions vary by provider
            raise ObjectStoreError("Stored upload could not be deleted.") from exc


def create_object_store(settings: Settings) -> ObjectStore:
    backend = settings.object_storage_backend.strip().lower()
    if backend == "local":
        return LocalObjectStore(settings.object_storage_path)
    if backend == "s3":
        return S3ObjectStore(settings)
    raise ObjectStoreError("OBJECT_STORAGE_BACKEND must be 'local' or 's3'.")
