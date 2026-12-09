"""Framework integrations and hyperparameter extraction helpers."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Optional

from .models import to_json_safe


def extract_hyperparameters(obj: Any, prefix: str = "") -> Dict[str, Any]:
    """Extract a flat-friendly hyperparameter dictionary from common Python objects.

    Supports ``dict``, ``argparse.Namespace``, dataclasses, scikit-learn estimators
    (via ``get_params``), Pydantic models (``model_dump``/``dict``), and generic objects.
    """
    if obj is None:
        return {}

    raw: Dict[str, Any]
    if isinstance(obj, dict):
        raw = dict(obj)
    elif is_dataclass(obj) and not isinstance(obj, type):
        raw = asdict(obj)
    elif hasattr(obj, "get_params") and callable(obj.get_params):
        try:
            raw = dict(obj.get_params(deep=False))
        except TypeError:
            raw = dict(obj.get_params())
    elif hasattr(obj, "model_dump") and callable(obj.model_dump):
        raw = dict(obj.model_dump())
    elif hasattr(obj, "dict") and callable(obj.dict):
        raw = dict(obj.dict())
    elif hasattr(obj, "__dict__"):
        raw = {
            k: v
            for k, v in vars(obj).items()
            if not str(k).startswith("_") and not callable(v)
        }
    else:
        raise TypeError(
            f"Cannot extract hyperparameters from object of type {type(obj).__name__}"
        )

    result: Dict[str, Any] = {}
    for key, val in raw.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        result[full_key] = to_json_safe(val)
    return result


def inspect_model_metadata(model: Any) -> Dict[str, Any]:
    """Extract parameter counts and architecture metadata from ML models."""
    mod = type(model).__module__
    info: Dict[str, Any] = {
        "model_class": f"{mod}.{type(model).__name__}",
    }

    if mod.startswith("torch") and hasattr(model, "parameters"):
        try:
            params = list(model.parameters())
            total = sum(p.numel() for p in params)
            trainable = sum(p.numel() for p in params if getattr(p, "requires_grad", False))
            info["framework"] = "pytorch"
            info["total_parameters"] = int(total)
            info["trainable_parameters"] = int(trainable)
            if params:
                info["device"] = str(params[0].device)
                info["dtype"] = str(params[0].dtype)
        except Exception:
            pass
        return info

    if (mod.startswith("keras") or mod.startswith("tensorflow")) and hasattr(
        model, "count_params"
    ):
        try:
            info["framework"] = "keras"
            info["total_parameters"] = int(model.count_params())
        except Exception:
            pass
        return info

    if mod.startswith("sklearn") and hasattr(model, "get_params"):
        info["framework"] = "scikit-learn"
        try:
            info["estimator_params"] = to_json_safe(model.get_params(deep=False))
        except Exception:
            pass
        return info

    return info


def create_keras_callback(tracker: Any) -> Any:
    """Create a Keras ``Callback`` bound to an ``ExperimentTracker`` instance."""
    try:
        from tensorflow.keras.callbacks import Callback  # type: ignore
    except ImportError:
        from keras.callbacks import Callback  # type: ignore

    class _MLReproKerasCallback(Callback):
        def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
            if not logs:
                return
            for key, val in logs.items():
                split = "val" if str(key).startswith("val_") else "train"
                metric_name = str(key)[4:] if split == "val" else str(key)
                tracker.log_metric(metric_name, val, epoch=epoch + 1, split=split)

    return _MLReproKerasCallback()
