"""Model checkpoint saving, hashing, and tracking helpers."""

from __future__ import annotations

import hashlib
import os
import pickle
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .datasets import hash_file_sha256
from .models import CheckpointRecord

_EXT_TO_FRAMEWORK = {
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".ckpt": "pytorch",
    ".safetensors": "safetensors",
    ".h5": "keras",
    ".keras": "keras",
    ".pb": "tensorflow",
    ".onnx": "onnx",
    ".joblib": "sklearn/joblib",
    ".pkl": "pickle",
    ".pickle": "pickle",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _infer_framework(path: Path) -> str:
    if path.is_dir():
        if (path / "saved_model.pb").exists():
            return "tensorflow-savedmodel"
        return "directory"
    return _EXT_TO_FRAMEWORK.get(path.suffix.lower(), "unknown")


def _hash_checkpoint_dir(directory: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total_bytes = 0
    files = sorted(
        (Path(r) / f for r, _, fs in os.walk(directory) for f in fs),
        key=lambda p: p.relative_to(directory).as_posix(),
    )
    for file_path in files:
        rel = file_path.relative_to(directory).as_posix()
        size = file_path.stat().st_size
        total_bytes += size
        digest.update(f"{rel}|{size}|{hash_file_sha256(file_path)}\n".encode("utf-8"))
    return digest.hexdigest(), total_bytes


def record_checkpoint(
    path: Path | str,
    step: Optional[int] = None,
    epoch: Optional[int] = None,
    framework: Optional[str] = None,
    is_best: bool = False,
    metric_name: Optional[str] = None,
    metric_value: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> CheckpointRecord:
    """Register an existing checkpoint file or directory with SHA-256 verification."""
    ckpt_path = Path(path).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")

    detected_fw = framework or _infer_framework(ckpt_path)
    if ckpt_path.is_dir():
        digest, size_bytes = _hash_checkpoint_dir(ckpt_path)
    else:
        digest = hash_file_sha256(ckpt_path)
        size_bytes = ckpt_path.stat().st_size

    return CheckpointRecord(
        path=str(ckpt_path),
        step=step,
        epoch=epoch,
        framework=detected_fw,
        digest=digest,
        size_bytes=size_bytes,
        is_best=is_best,
        metric_name=metric_name,
        metric_value=float(metric_value) if metric_value is not None else None,
        created_at=_utc_now_iso(),
        metadata=dict(metadata or {}),
    )


def save_checkpoint(
    model: Any,
    path: Path | str,
    step: Optional[int] = None,
    epoch: Optional[int] = None,
    is_best: bool = False,
    metric_name: Optional[str] = None,
    metric_value: Optional[float] = None,
    extra_state: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> CheckpointRecord:
    """Serialize a model (PyTorch, Keras/TF, sklearn/joblib, or pickle) and record it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mod = type(model).__module__
    framework = "unknown"

    if mod.startswith("torch"):
        import torch  # type: ignore

        framework = "pytorch"
        payload: Any
        if hasattr(model, "state_dict") and callable(model.state_dict):
            if extra_state:
                payload = {"model_state_dict": model.state_dict(), **extra_state}
            else:
                payload = model.state_dict()
        else:
            payload = model
        torch.save(payload, str(target))

    elif mod.startswith("keras") or mod.startswith("tensorflow"):
        framework = "keras" if target.suffix.lower() in {".keras", ".h5"} else "tensorflow"
        if hasattr(model, "save") and callable(model.save):
            model.save(str(target))
        else:
            with target.open("wb") as handle:
                pickle.dump(model, handle)
            framework = "pickle"

    elif target.suffix.lower() == ".joblib":
        import joblib  # type: ignore

        framework = "sklearn/joblib"
        joblib.dump(model, str(target))

    else:
        if mod.startswith("sklearn"):
            try:
                import joblib  # type: ignore

                framework = "sklearn/joblib"
                joblib.dump(model, str(target))
            except ImportError:
                with target.open("wb") as handle:
                    pickle.dump(model, handle)
                framework = "sklearn/pickle"
        else:
            with target.open("wb") as handle:
                pickle.dump(model, handle)
            framework = "pickle"

    return record_checkpoint(
        path=target,
        step=step,
        epoch=epoch,
        framework=framework,
        is_best=is_best,
        metric_name=metric_name,
        metric_value=metric_value,
        metadata=metadata,
    )


def capture_rng_states() -> Dict[str, Any]:
    """Capture Python, NumPy, and PyTorch CPU/CUDA RNG states for exact resume."""
    states: Dict[str, Any] = {"python_random": random.getstate()}
    if "numpy" in sys.modules:
        try:
            states["numpy"] = sys.modules["numpy"].random.get_state()
        except Exception:
            pass
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        try:
            states["torch_cpu"] = torch.get_rng_state()
            if torch.cuda.is_available():
                states["torch_cuda_all"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    """Restore previously captured Python, NumPy, and PyTorch RNG states."""
    if "python_random" in states:
        random.setstate(states["python_random"])
    if "numpy" in states:
        import numpy as np  # type: ignore

        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        import torch  # type: ignore

        torch.set_rng_state(states["torch_cpu"])
        if "torch_cuda_all" in states and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(states["torch_cuda_all"])


def save_training_state(
    path: Path | str,
    model: Any,
    optimizer: Any = None,
    scheduler: Any = None,
    scaler: Any = None,
    epoch: int = 0,
    step: int = 0,
    dataloader_pos: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> CheckpointRecord:
    """Save complete resumable training state (weights, optimizer, scheduler, scaler, RNGs, dataloader index)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "step": step,
        "dataloader_pos": dataloader_pos,
        "rng_states": capture_rng_states(),
        "extra": dict(extra or {}),
    }
    is_torch = type(model).__module__.startswith("torch")
    if is_torch:
        import torch  # type: ignore

        payload["model_state_dict"] = model.state_dict() if hasattr(model, "state_dict") else model
        if optimizer is not None and hasattr(optimizer, "state_dict"):
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None and hasattr(scheduler, "state_dict"):
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None and hasattr(scaler, "state_dict"):
            payload["scaler_state_dict"] = scaler.state_dict()
        torch.save(payload, str(target))
        fw = "pytorch-state"
    else:
        payload["model"] = model
        payload["optimizer"] = optimizer
        payload["scheduler"] = scheduler
        with target.open("wb") as handle:
            pickle.dump(payload, handle)
        fw = "pickle-state"

    return record_checkpoint(
        path=target,
        step=step,
        epoch=epoch,
        framework=fw,
        metadata={"resumable": True, "dataloader_pos": dataloader_pos},
    )


def restore_training_state(
    path: Path | str,
    model: Any = None,
    optimizer: Any = None,
    scheduler: Any = None,
    scaler: Any = None,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Load a resumable checkpoint and restore model, optimizer, scheduler, scaler, and RNG states."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint not found: {src}")

    if model is not None and type(model).__module__.startswith("torch"):
        import torch  # type: ignore

        try:
            payload = torch.load(str(src), map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(str(src), map_location="cpu")
        if hasattr(model, "load_state_dict") and "model_state_dict" in payload:
            model.load_state_dict(payload["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in payload:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in payload:
            scaler.load_state_dict(payload["scaler_state_dict"])
    else:
        with src.open("rb") as handle:
            payload = pickle.load(handle)

    if restore_rng and "rng_states" in payload:
        restore_rng_states(payload["rng_states"])

    return {
        "epoch": payload.get("epoch", 0),
        "step": payload.get("step", 0),
        "dataloader_pos": payload.get("dataloader_pos", 0),
        "extra": payload.get("extra", {}),
        "model": payload.get("model", model),
    }


class CheckpointManager:
    """Manages checkpoint rotation, retention policies, integrity checks, and interrupted-run detection."""

    def __init__(
        self,
        directory: Path | str,
        max_keep: int = 3,
        keep_best: bool = True,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_keep = max(1, int(max_keep))
        self.keep_best = keep_best
        self.records: List[CheckpointRecord] = []

    def add(self, record: CheckpointRecord) -> List[Path]:
        """Register a checkpoint and rotate out older non-best checkpoints beyond ``max_keep``."""
        if record.is_best:
            for prev in self.records:
                prev.is_best = False
        self.records.append(record)
        return self._apply_retention()

    def _apply_retention(self) -> List[Path]:
        removed: List[Path] = []
        non_best = [r for r in self.records if not (self.keep_best and r.is_best)]
        while len(non_best) > self.max_keep:
            victim = non_best.pop(0)
            self.records.remove(victim)
            p = Path(victim.path)
            if p.is_file():
                p.unlink()
                removed.append(p)
        return removed

    def latest(self) -> Optional[CheckpointRecord]:
        return self.records[-1] if self.records else None

    def best(self) -> Optional[CheckpointRecord]:
        for r in reversed(self.records):
            if r.is_best:
                return r
        return None

    def verify_all(self) -> List[Dict[str, Any]]:
        """Verify SHA-256 integrity of all managed checkpoints."""
        results: List[Dict[str, Any]] = []
        for r in self.records:
            p = Path(r.path)
            if not p.exists():
                results.append({"path": r.path, "valid": False, "reason": "missing"})
            elif p.is_file() and r.digest:
                actual = hash_file_sha256(p)
                results.append(
                    {
                        "path": r.path,
                        "valid": actual == r.digest,
                        "expected": r.digest,
                        "actual": actual,
                    }
                )
            else:
                results.append({"path": r.path, "valid": True})
        return results

    def detect_interrupted(self, expected_final_epoch: Optional[int] = None) -> Dict[str, Any]:
        """Detect whether training stopped prematurely and return the latest resumable checkpoint."""
        latest = self.latest()
        if latest is None:
            return {"interrupted": False, "resume_checkpoint": None}
        if expected_final_epoch is not None and (latest.epoch or 0) < expected_final_epoch:
            return {
                "interrupted": True,
                "last_epoch": latest.epoch,
                "expected_final_epoch": expected_final_epoch,
                "resume_checkpoint": latest.path,
            }
        return {"interrupted": False, "resume_checkpoint": latest.path}
