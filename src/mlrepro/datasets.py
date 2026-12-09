"""Dataset versioning, content hashing, and metadata extraction."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import DatasetRecord, to_json_safe
from .plugins import default_registry

_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_HASH_CACHE: Dict[str, Tuple[int, int, str]] = {}


def hash_file_sha256(path: Path, use_cache: bool = True) -> str:
    """Compute streaming SHA-256 hex digest of a file with optional mtime/size caching."""
    resolved = str(path.resolve())
    if use_cache:
        try:
            st = path.stat()
            cached = _HASH_CACHE.get(resolved)
            if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
                return cached[2]
        except OSError:
            pass

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    hex_digest = digest.hexdigest()

    if use_cache:
        try:
            st = path.stat()
            _HASH_CACHE[resolved] = (st.st_size, st.st_mtime_ns, hex_digest)
        except OSError:
            pass
    return hex_digest


def _read_dvc_md5(target: Path) -> Optional[str]:
    """Extract MD5 from a sibling `<name>.dvc` file if present."""
    dvc_path = Path(f"{target}.dvc")
    if not dvc_path.is_file():
        return None
    try:
        text = dvc_path.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("-"):
                stripped = stripped.lstrip("-").strip()
            if stripped.startswith("md5:"):
                return stripped.split(":", 1)[1].strip().strip("'\"")
    except Exception:
        return None
    return None


def _hash_directory(
    directory: Path,
    ignore_patterns: Sequence[str] = (".git", "__pycache__", ".DS_Store"),
    max_workers: int = 4,
) -> tuple[str, int, int]:
    """Compute deterministic SHA-256 over all non-ignored files in parallel."""
    files: List[Path] = []
    for root, dirs, filenames in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if d not in ignore_patterns)
        for fname in sorted(filenames):
            if fname in ignore_patterns:
                continue
            files.append(Path(root) / fname)

    files.sort(key=lambda p: p.relative_to(directory).as_posix())
    manifest_hash = hashlib.sha256()
    total_bytes = sum(f.stat().st_size for f in files)

    if len(files) > 4 and max_workers > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as pool:
            digests = list(pool.map(hash_file_sha256, files))
    else:
        digests = [hash_file_sha256(f) for f in files]

    for file_path, file_digest in zip(files, digests):
        rel = file_path.relative_to(directory).as_posix()
        size = file_path.stat().st_size
        manifest_hash.update(f"{rel}|{size}|{file_digest}\n".encode("utf-8"))

    return manifest_hash.hexdigest(), len(files), total_bytes


def _fingerprint_path(
    path: Path,
    name: Optional[str],
    version: Optional[str],
    split: Optional[str],
    metadata: Dict[str, Any],
) -> DatasetRecord:
    resolved = path.resolve()
    dataset_name = name or resolved.name
    dvc_md5 = _read_dvc_md5(resolved)

    if resolved.is_file():
        digest = hash_file_sha256(resolved)
        size = resolved.stat().st_size
        auto_version = version or f"sha256:{digest[:12]}"
        return DatasetRecord(
            name=dataset_name,
            version=auto_version,
            source=str(resolved),
            digest=digest,
            digest_algorithm="sha256",
            num_files=1,
            total_bytes=size,
            split=split,
            dvc_md5=dvc_md5,
            metadata=metadata,
        )

    if resolved.is_dir():
        digest, num_files, total_bytes = _hash_directory(resolved)
        auto_version = version or f"sha256:{digest[:12]}"
        return DatasetRecord(
            name=dataset_name,
            version=auto_version,
            source=str(resolved),
            digest=digest,
            digest_algorithm="sha256",
            num_files=num_files,
            total_bytes=total_bytes,
            split=split,
            dvc_md5=dvc_md5,
            metadata=metadata,
        )

    raise FileNotFoundError(f"Dataset path does not exist: {resolved}")


def _is_numpy_array(obj: Any) -> bool:
    return type(obj).__module__.startswith("numpy") and hasattr(obj, "tobytes") and hasattr(obj, "shape")


def _is_pandas_object(obj: Any) -> bool:
    return type(obj).__module__.startswith("pandas") and (
        hasattr(obj, "to_numpy") or hasattr(obj, "values")
    )


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch") and hasattr(obj, "detach") and hasattr(obj, "shape")


def _hash_bytes_like(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint_dataset(
    dataset: Any,
    name: Optional[str] = None,
    version: Optional[str] = None,
    split: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> DatasetRecord:
    """Create a versioned, content-hashed :class:`DatasetRecord` for a dataset.

    Supports custom plugins, file paths, directories, NumPy arrays, Pandas
    DataFrames/Series, PyTorch Tensors/Datasets, and Python collections.
    """
    for plugin in default_registry.iter_plugins("dataset_fingerprinter").values():
        try:
            res = plugin(dataset, name=name, version=version, split=split, metadata=metadata)
            if isinstance(res, DatasetRecord):
                return res
        except Exception:
            pass
    extra_meta: Dict[str, Any] = dict(metadata or {})

    if isinstance(dataset, (str, Path)):
        candidate = Path(dataset)
        if candidate.exists():
            return _fingerprint_path(candidate, name, version, split, extra_meta)
        # Treat non-existent string as a dataset identifier/URI (e.g., HF hub ID).
        digest = _hash_bytes_like(str(dataset).encode("utf-8"))
        return DatasetRecord(
            name=name or str(dataset),
            version=version or f"uri:{digest[:12]}",
            source=str(dataset),
            digest=digest,
            digest_algorithm="sha256-identifier",
            split=split,
            metadata=extra_meta,
        )

    if _is_numpy_array(dataset):
        shape = [int(d) for d in dataset.shape]
        extra_meta.setdefault("dtype", str(dataset.dtype))
        hasher = hashlib.sha256()
        hasher.update(f"ndarray|{shape}|{dataset.dtype}|".encode("utf-8"))
        hasher.update(dataset.tobytes())
        digest = hasher.hexdigest()
        return DatasetRecord(
            name=name or "numpy_array",
            version=version or f"sha256:{digest[:12]}",
            source=f"in-memory:{type(dataset).__module__}.{type(dataset).__name__}",
            digest=digest,
            digest_algorithm="sha256",
            total_bytes=int(getattr(dataset, "nbytes", len(dataset.tobytes()))),
            shape=shape,
            num_samples=shape[0] if shape else 1,
            split=split,
            metadata=extra_meta,
        )

    if _is_pandas_object(dataset):
        import pandas as pd  # type: ignore

        shape = [int(d) for d in getattr(dataset, "shape", (len(dataset),))]
        if hasattr(dataset, "columns"):
            extra_meta.setdefault("columns", [str(c) for c in dataset.columns])
        if hasattr(dataset, "dtypes"):
            extra_meta.setdefault("dtypes", to_json_safe(dict(dataset.dtypes.astype(str))) if hasattr(dataset.dtypes, "items") else str(dataset.dtypes))

        hasher = hashlib.sha256()
        hasher.update(f"pandas|{shape}|{extra_meta.get('columns', '')}|".encode("utf-8"))
        try:
            row_hashes = pd.util.hash_pandas_object(dataset, index=True).to_numpy()
            hasher.update(row_hashes.tobytes())
        except Exception:
            hasher.update(repr(dataset).encode("utf-8"))
        digest = hasher.hexdigest()
        return DatasetRecord(
            name=name or "pandas_dataset",
            version=version or f"sha256:{digest[:12]}",
            source=f"in-memory:{type(dataset).__module__}.{type(dataset).__name__}",
            digest=digest,
            digest_algorithm="sha256",
            shape=shape,
            num_samples=int(len(dataset)),
            split=split,
            metadata=extra_meta,
        )

    if _is_torch_tensor(dataset):
        arr = dataset.detach().cpu().contiguous().numpy()
        shape = [int(d) for d in dataset.shape]
        extra_meta.setdefault("dtype", str(dataset.dtype))
        hasher = hashlib.sha256()
        hasher.update(f"tensor|{shape}|{dataset.dtype}|".encode("utf-8"))
        hasher.update(arr.tobytes())
        digest = hasher.hexdigest()
        return DatasetRecord(
            name=name or "torch_tensor",
            version=version or f"sha256:{digest[:12]}",
            source=f"in-memory:{type(dataset).__module__}.{type(dataset).__name__}",
            digest=digest,
            digest_algorithm="sha256",
            total_bytes=int(arr.nbytes),
            shape=shape,
            num_samples=shape[0] if shape else 1,
            split=split,
            metadata=extra_meta,
        )

    # Generic sized dataset (e.g., torch.utils.data.Dataset, list, dict, tuple).
    num_samples: Optional[int] = None
    if hasattr(dataset, "__len__"):
        try:
            num_samples = int(len(dataset))
        except Exception:
            num_samples = None

    hasher = hashlib.sha256()
    hasher.update(f"{type(dataset).__module__}.{type(dataset).__name__}|{num_samples}|".encode("utf-8"))

    # Inspect wrapped PyTorch Subset / Dataset attributes if present.
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        indices = list(getattr(dataset, "indices"))
        extra_meta.setdefault("subset_indices_count", len(indices))
        hasher.update(json.dumps(to_json_safe(indices)).encode("utf-8"))
        inner = getattr(dataset, "dataset")
        inner_rec = fingerprint_dataset(inner, name=name, version=version, split=split)
        hasher.update(inner_rec.digest.encode("utf-8"))
    elif hasattr(dataset, "tensors") and isinstance(getattr(dataset, "tensors"), Iterable):
        tensors = list(getattr(dataset, "tensors"))
        for idx, t in enumerate(tensors):
            t_rec = fingerprint_dataset(t, name=f"tensor_{idx}")
            hasher.update(t_rec.digest.encode("utf-8"))
    else:
        try:
            serialized = json.dumps(to_json_safe(dataset), sort_keys=True)
            hasher.update(serialized.encode("utf-8"))
        except Exception:
            hasher.update(repr(dataset).encode("utf-8"))

    digest = hasher.hexdigest()
    return DatasetRecord(
        name=name or type(dataset).__name__,
        version=version or f"sha256:{digest[:12]}",
        source=f"in-memory:{type(dataset).__module__}.{type(dataset).__name__}",
        digest=digest,
        digest_algorithm="sha256",
        num_samples=num_samples,
        split=split,
        metadata=extra_meta,
    )
