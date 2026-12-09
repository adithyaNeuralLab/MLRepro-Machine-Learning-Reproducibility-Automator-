"""Benchmark dataset registry with provenance, checksums, licenses, and split tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .datasets import fingerprint_dataset, hash_file_sha256
from .models import to_json_safe


@dataclass
class BenchmarkDatasetSpec:
    """Metadata specification for a registered benchmark dataset."""

    name: str
    version: str
    task: str
    description: str
    license: str
    citation: str
    source_url: Optional[str] = None
    expected_sha256: Optional[str] = None
    num_samples: Optional[int] = None
    num_features: Optional[int] = None
    num_classes: Optional[int] = None
    default_splits: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


class BenchmarkDatasetRegistry:
    """Registry of standard open-source and custom benchmark datasets."""

    def __init__(self) -> None:
        self._specs: Dict[str, BenchmarkDatasetSpec] = {}
        self._register_builtin_benchmarks()

    def _register_builtin_benchmarks(self) -> None:
        builtins = [
            BenchmarkDatasetSpec(
                name="breast_cancer_wisconsin",
                version="uci-1.0",
                task="binary-classification",
                description="Breast Cancer Wisconsin (Diagnostic) dataset from UCI / scikit-learn.",
                license="CC BY 4.0",
                citation="Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository.",
                source_url="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
                num_samples=569,
                num_features=30,
                num_classes=2,
                default_splits={"train": 0.8, "test": 0.2},
                tags=["tabular", "medical", "classification"],
            ),
            BenchmarkDatasetSpec(
                name="wine_uci",
                version="uci-1.0",
                task="multiclass-classification",
                description="UCI Wine chemical analysis classification dataset.",
                license="CC BY 4.0",
                citation="Aeberhard, S., & Forina, M. (1991). Wine. UCI Machine Learning Repository.",
                source_url="https://archive.ics.uci.edu/dataset/109/wine",
                num_samples=178,
                num_features=13,
                num_classes=3,
                default_splits={"train": 0.8, "test": 0.2},
                tags=["tabular", "classification"],
            ),
            BenchmarkDatasetSpec(
                name="digits_uci",
                version="uci-1.0",
                task="multiclass-classification",
                description="Optical Recognition of Handwritten Digits (8x8) dataset.",
                license="CC BY 4.0",
                citation="Alpaydin, E., & Kaynak, C. (1998). Optical Recognition of Handwritten Digits. UCI Machine Learning Repository.",
                source_url="https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
                num_samples=1797,
                num_features=64,
                num_classes=10,
                default_splits={"train": 0.8, "test": 0.2},
                tags=["vision", "classification"],
            ),
            BenchmarkDatasetSpec(
                name="iris_uci",
                version="uci-1.0",
                task="multiclass-classification",
                description="Fisher's Iris flower classification benchmark dataset.",
                license="CC BY 4.0",
                citation="Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. Annals of Eugenics.",
                source_url="https://archive.ics.uci.edu/dataset/53/iris",
                num_samples=150,
                num_features=4,
                num_classes=3,
                default_splits={"train": 0.8, "test": 0.2},
                tags=["tabular", "classification"],
            ),
        ]
        for spec in builtins:
            self._specs[spec.name] = spec

    def register(self, spec: BenchmarkDatasetSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> Optional[BenchmarkDatasetSpec]:
        return self._specs.get(name)

    def list_benchmarks(self) -> List[str]:
        return sorted(self._specs.keys())

    def verify_download(self, name: str, file_path: Path | str) -> Dict[str, Any]:
        """Verify a downloaded dataset file against its registered SHA-256 checksum."""
        spec = self.get(name)
        if spec is None:
            raise KeyError(f"Dataset {name!r} is not registered")
        path = Path(file_path)
        if not path.is_file():
            return {"name": name, "verified": False, "reason": "file_missing"}
        actual = hash_file_sha256(path)
        if spec.expected_sha256:
            matched = actual.lower() == spec.expected_sha256.lower()
            return {
                "name": name,
                "verified": matched,
                "expected_sha256": spec.expected_sha256,
                "actual_sha256": actual,
            }
        return {"name": name, "verified": True, "actual_sha256": actual, "note": "no_expected_sha256_configured"}

    def load_sklearn_benchmark(
        self,
        name: str,
        test_size: float = 0.2,
        val_size: float = 0.0,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Load a built-in open-source benchmark dataset with standardized split fingerprinting."""
        from sklearn import datasets as sk_datasets  # type: ignore
        from sklearn.model_selection import train_test_split  # type: ignore

        loaders = {
            "breast_cancer_wisconsin": sk_datasets.load_breast_cancer,
            "wine_uci": sk_datasets.load_wine,
            "digits_uci": sk_datasets.load_digits,
            "iris_uci": sk_datasets.load_iris,
        }
        if name not in loaders:
            raise KeyError(f"No built-in sklearn loader for {name!r}")

        bunch = loaders[name]()
        X, y = bunch.data, bunch.target
        strat = y if len(set(y.tolist())) > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=strat
        )
        splits: Dict[str, Any] = {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        }
        if val_size > 0.0:
            rel_val = val_size / max(1e-9, (1.0 - test_size))
            strat_tr = y_train if len(set(y_train.tolist())) > 1 else None
            X_tr2, X_val, y_tr2, y_val = train_test_split(
                X_train, y_train, test_size=rel_val, random_state=random_state, stratify=strat_tr
            )
            splits.update({"X_train": X_tr2, "X_val": X_val, "y_train": y_tr2, "y_val": y_val})

        spec = self.get(name)
        feature_names = [str(f) for f in getattr(bunch, "feature_names", [])]
        target_names = [str(t) for t in getattr(bunch, "target_names", [])]

        fingerprints = {
            split_name: fingerprint_dataset(arr, name=f"{name}_{split_name}", split=split_name)
            for split_name, arr in splits.items()
        }
        return {
            "spec": spec.to_dict() if spec else {"name": name},
            "feature_names": feature_names,
            "target_names": target_names,
            "splits": splits,
            "fingerprints": fingerprints,
        }


default_dataset_registry = BenchmarkDatasetRegistry()
