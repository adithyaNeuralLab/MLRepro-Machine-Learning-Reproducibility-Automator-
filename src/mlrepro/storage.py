"""Cloud and network storage backends (Local/Network, AWS S3, Google Cloud Storage, Azure Blob)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List


class StorageBackend:
    """Abstract interface for syncing experiment directories and artifacts."""

    def upload_file(self, local_path: Path, remote_key: str) -> str:
        raise NotImplementedError

    def download_file(self, remote_key: str, local_path: Path) -> Path:
        raise NotImplementedError

    def sync_run_dir(self, run_dir: Path | str, remote_prefix: str = "") -> List[str]:
        base = Path(run_dir)
        prefix = remote_prefix.strip("/") or base.name
        uploaded: List[str] = []
        for file_path in sorted(p for p in base.rglob("*") if p.is_file()):
            rel = file_path.relative_to(base).as_posix()
            key = f"{prefix}/{rel}"
            uploaded.append(self.upload_file(file_path, key))
        return uploaded


class LocalStorageBackend(StorageBackend):
    """Syncs experiment runs to a local or mounted network directory."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def upload_file(self, local_path: Path, remote_key: str) -> str:
        dest = self.root_dir / remote_key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)
        return str(dest)

    def download_file(self, remote_key: str, local_path: Path) -> Path:
        src = self.root_dir / remote_key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_path)
        return local_path


class S3StorageBackend(StorageBackend):
    """AWS S3 storage backend powered by ``boto3``."""

    def __init__(self, bucket: str, prefix: str = "mlrepro", client: Any = None) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        if client is not None:
            self._client = client
        else:
            import boto3  # type: ignore

            self._client = boto3.client("s3")

    def upload_file(self, local_path: Path, remote_key: str) -> str:
        key = f"{self.prefix}/{remote_key}" if self.prefix else remote_key
        self._client.upload_file(str(local_path), self.bucket, key)
        return f"s3://{self.bucket}/{key}"

    def download_file(self, remote_key: str, local_path: Path) -> Path:
        key = f"{self.prefix}/{remote_key}" if self.prefix else remote_key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.bucket, key, str(local_path))
        return local_path


class GCSStorageBackend(StorageBackend):
    """Google Cloud Storage backend powered by ``google-cloud-storage``."""

    def __init__(self, bucket: str, prefix: str = "mlrepro", client: Any = None) -> None:
        self.bucket_name = bucket
        self.prefix = prefix.strip("/")
        if client is not None:
            self._client = client
        else:
            from google.cloud import storage  # type: ignore

            self._client = storage.Client()
        self._bucket = self._client.bucket(bucket)

    def upload_file(self, local_path: Path, remote_key: str) -> str:
        key = f"{self.prefix}/{remote_key}" if self.prefix else remote_key
        blob = self._bucket.blob(key)
        blob.upload_from_filename(str(local_path))
        return f"gs://{self.bucket_name}/{key}"

    def download_file(self, remote_key: str, local_path: Path) -> Path:
        key = f"{self.prefix}/{remote_key}" if self.prefix else remote_key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        blob = self._bucket.blob(key)
        blob.download_to_filename(str(local_path))
        return local_path


class AzureBlobStorageBackend(StorageBackend):
    """Azure Blob Storage backend powered by ``azure-storage-blob``."""

    def __init__(
        self,
        container: str,
        connection_string: str = "",
        prefix: str = "mlrepro",
        container_client: Any = None,
    ) -> None:
        self.container = container
        self.prefix = prefix.strip("/")
        if container_client is not None:
            self._container = container_client
        else:
            from azure.storage.blob import BlobServiceClient  # type: ignore

            svc = BlobServiceClient.from_connection_string(connection_string)
            self._container = svc.get_container_client(container)

    def upload_file(self, local_path: Path, remote_key: str) -> str:
        key = f"{self.prefix}/{remote_key}" if self.prefix else remote_key
        with local_path.open("rb") as data:
            self._container.upload_blob(name=key, data=data, overwrite=True)
        return f"az://{self.container}/{key}"

    def download_file(self, remote_key: str, local_path: Path) -> Path:
        key = f"{self.prefix}/{remote_key}" if self.prefix else remote_key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        downloader = self._container.download_blob(key)
        local_path.write_bytes(downloader.readall())
        return local_path


def create_storage_backend(uri: str, **kwargs: Any) -> StorageBackend:
    """Factory creating a storage backend from a URI (``local://``, ``s3://``, ``gs://``, ``az://``)."""
    if uri.startswith("s3://"):
        bucket, _, prefix = uri[5:].partition("/")
        return S3StorageBackend(bucket=bucket, prefix=prefix, **kwargs)
    if uri.startswith("gs://"):
        bucket, _, prefix = uri[5:].partition("/")
        return GCSStorageBackend(bucket=bucket, prefix=prefix, **kwargs)
    if uri.startswith("az://"):
        container, _, prefix = uri[5:].partition("/")
        return AzureBlobStorageBackend(container=container, prefix=prefix, **kwargs)
    if uri.startswith("file://"):
        return LocalStorageBackend(uri[7:])
    return LocalStorageBackend(uri)
