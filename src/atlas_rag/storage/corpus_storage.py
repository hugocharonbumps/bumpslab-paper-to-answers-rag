"""File storage for corpus documents: local disk or an S3-compatible bucket.

A key is a relative path. The local backend resolves it under a root
directory; the S3 backend uses it as an object key, optionally under a prefix.
Nothing here is tenant-aware: :mod:`atlas_rag.storage.tenant_scoped_corpus_storage`
wraps a storage so that a tenant can only reach its own keys.
"""

from __future__ import annotations

import shutil
from typing import IO, TYPE_CHECKING, Protocol, cast, runtime_checkable

from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from atlas_rag.config import Settings

logger = get_logger(__name__)


class CorpusStorageError(Exception):
    """A corpus object cannot be read, written or deleted."""


@runtime_checkable
class CorpusStorage(Protocol):
    """Read and write access to corpus files by key."""

    def exists(self, key: str) -> bool:
        """Whether an object is stored under ``key``."""

    def read_bytes(self, key: str) -> bytes:
        """The whole object. Raises :class:`CorpusStorageError` when it is missing."""

    def write_bytes(self, key: str, data: bytes) -> None:
        """Store ``data`` under ``key``, replacing what was there."""

    def delete(self, key: str) -> None:
        """Remove the object. A missing object is not an error."""

    def delete_prefix(self, prefix: str) -> None:
        """Remove every object under the folder ``prefix``. None is not an error."""


class LocalCorpusStorage:
    """Corpus files in a directory on disk."""

    def __init__(self, base_path: Path) -> None:
        self._base = base_path.resolve()

    def _resolve(self, key: str) -> Path:
        # Path traversal guard: the resolved target must stay under the root.
        target = (self._base / key).resolve()
        if self._base not in target.parents and target != self._base:
            raise CorpusStorageError(f"key escapes corpus root: {key!r}")
        return target

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def read_bytes(self, key: str) -> bytes:
        path = self._resolve(key)
        if not path.is_file():
            raise CorpusStorageError(f"missing corpus file: {key!r}")
        return path.read_bytes()

    def write_bytes(self, key: str, data: bytes) -> None:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def delete(self, key: str) -> None:
        self._resolve(key).unlink(missing_ok=True)

    def delete_prefix(self, prefix: str) -> None:
        folder = self._resolve(prefix)
        if folder == self._base:
            raise CorpusStorageError("refusing to delete the whole corpus folder")
        if folder.is_dir():
            shutil.rmtree(folder)


class S3CorpusStorage:
    """Corpus files in an S3-compatible bucket.

    boto3 is imported lazily, so it is only needed when this backend is used.
    """

    def __init__(
        self,
        *,
        endpoint_url: str | None,
        bucket: str,
        access_key_id: str,
        secret_access_key: str,
        region: str | None = None,
        prefix: str = "",
    ) -> None:
        import boto3
        from botocore.config import Config

        self._bucket = bucket
        self._prefix = prefix.strip("/")
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region,
            # Most S3-compatible backends only serve path-style addressing
            # (``endpoint/bucket/key``), and boto3 would pick virtual-hosted
            # style for DNS-style endpoints. ``when_required`` turns off the
            # aws-chunked checksum payloads that some of them reject.
            config=Config(
                s3={"addressing_style": "path"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    def _object_key(self, key: str) -> str:
        return f"{self._prefix}/{key}" if self._prefix else key

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self._client.head_object(Bucket=self._bucket, Key=self._object_key(key))
        except ClientError:
            return False
        return True

    def read_bytes(self, key: str) -> bytes:
        body = self._get(key)
        try:
            return body.read()
        finally:
            body.close()

    def write_bytes(self, key: str, data: bytes) -> None:
        from botocore.exceptions import ClientError

        try:
            self._client.put_object(Bucket=self._bucket, Key=self._object_key(key), Body=data)
        except ClientError as exc:
            raise CorpusStorageError(f"S3 put failed for {key!r}: {exc}") from exc

    def delete(self, key: str) -> None:
        from botocore.exceptions import ClientError

        try:
            self._client.delete_object(Bucket=self._bucket, Key=self._object_key(key))
        except ClientError as exc:
            raise CorpusStorageError(f"S3 delete failed for {key!r}: {exc}") from exc

    def delete_prefix(self, prefix: str) -> None:
        from botocore.exceptions import ClientError

        folder = self._object_key(prefix).rstrip("/") + "/"
        try:
            pages = self._client.get_paginator("list_objects_v2").paginate(
                Bucket=self._bucket, Prefix=folder
            )
            for page in pages:
                keys = [{"Key": item["Key"]} for item in page.get("Contents", [])]
                if keys:
                    self._client.delete_objects(Bucket=self._bucket, Delete={"Objects": keys})
        except ClientError as exc:
            raise CorpusStorageError(f"S3 delete failed under {prefix!r}: {exc}") from exc

    def _get(self, key: str) -> IO[bytes]:
        from botocore.exceptions import ClientError

        try:
            resp = self._client.get_object(Bucket=self._bucket, Key=self._object_key(key))
        except ClientError as exc:
            raise CorpusStorageError(f"S3 get failed for {key!r}: {exc}") from exc
        return cast("IO[bytes]", resp["Body"])


def build_corpus_storage(settings: Settings) -> CorpusStorage | None:
    """Build the corpus storage the settings describe.

    Returns:
        The local or S3 storage, or None when the local backend has no
        ``corpus_path``: the caller then picks a folder.

    Raises:
        ValueError: If the S3 backend has no bucket. Falling back to the local
            disk would put the files where nobody looks for them.
    """
    backend = settings.corpus_storage_backend
    if backend == "s3":
        if not settings.s3_bucket:
            raise ValueError("CORPUS_STORAGE_BACKEND=s3 needs S3_BUCKET")
        logger.info(
            "corpus_storage_built",
            backend="s3",
            bucket=settings.s3_bucket,
            prefix=settings.s3_prefix,
        )
        return S3CorpusStorage(
            # No endpoint is AWS itself: boto3 derives it from the region.
            endpoint_url=settings.s3_endpoint_url or None,
            bucket=settings.s3_bucket,
            access_key_id=settings.s3_access_key_id.get_secret_value(),
            secret_access_key=settings.s3_secret_access_key.get_secret_value(),
            region=settings.s3_region,
            prefix=settings.s3_prefix,
        )
    if settings.corpus_path is None:
        logger.info("corpus_storage_skipped", reason="no_corpus_path")
        return None
    logger.info("corpus_storage_built", backend="local", path=str(settings.corpus_path))
    return LocalCorpusStorage(settings.corpus_path)
