"""Multi-framework adapters for ML/DL libraries (PyTorch, Lightning, FastAI, HF, JAX, GBDTs, ONNX, Keras, Sklearn)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import to_json_safe
from .plugins import default_registry


class FrameworkAdapter:
    """Base interface for framework-specific model inspection, saving, and prediction."""

    name: str = "base"

    def matches(self, model: Any) -> bool:
        return False

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        return {"framework": self.name, "model_class": f"{type(model).__module__}.{type(model).__name__}"}

    def save(self, model: Any, path: Path) -> str:
        with path.open("wb") as handle:
            pickle.dump(model, handle)
        return self.name

    def predict(self, model: Any, X: Any) -> Any:
        if hasattr(model, "predict"):
            return model.predict(X)
        if callable(model):
            return model(X)
        raise NotImplementedError(f"{self.name} adapter cannot predict for {type(model).__name__}")


class PyTorchAdapter(FrameworkAdapter):
    name = "pytorch"

    def matches(self, model: Any) -> bool:
        mod = type(model).__module__
        return mod.startswith("torch") and not mod.startswith(("pytorch_lightning", "lightning"))

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        meta = super().extract_metadata(model)
        if hasattr(model, "parameters"):
            params = list(model.parameters())
            meta["total_parameters"] = int(sum(p.numel() for p in params))
            meta["trainable_parameters"] = int(sum(p.numel() for p in params if p.requires_grad))
        return meta

    def save(self, model: Any, path: Path) -> str:
        import torch  # type: ignore

        payload = model.state_dict() if hasattr(model, "state_dict") else model
        torch.save(payload, str(path))
        return self.name

    def predict(self, model: Any, X: Any) -> Any:
        import torch  # type: ignore

        was_training = getattr(model, "training", False)
        if hasattr(model, "eval"):
            model.eval()
        try:
            with torch.no_grad():
                tensor_x = X if isinstance(X, torch.Tensor) else torch.as_tensor(X, dtype=torch.float32)
                out = model(tensor_x)
                return out.detach().cpu().numpy() if hasattr(out, "detach") else out
        finally:
            if was_training and hasattr(model, "train"):
                model.train()


class LightningAdapter(PyTorchAdapter):
    name = "pytorch-lightning"

    def matches(self, model: Any) -> bool:
        mod = type(model).__module__
        return mod.startswith("pytorch_lightning") or mod.startswith("lightning")

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        meta = super().extract_metadata(model)
        if hasattr(model, "hparams"):
            meta["hparams"] = to_json_safe(dict(model.hparams))
        return meta


class FastAIAdapter(FrameworkAdapter):
    name = "fastai"

    def matches(self, model: Any) -> bool:
        return type(model).__module__.startswith("fastai")

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        meta = super().extract_metadata(model)
        if hasattr(model, "model"):
            meta["inner_model"] = type(model.model).__name__
        return meta


class HuggingFaceAdapter(FrameworkAdapter):
    name = "huggingface-transformers"

    def matches(self, model: Any) -> bool:
        return type(model).__module__.startswith("transformers")

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        meta = super().extract_metadata(model)
        if hasattr(model, "config") and hasattr(model.config, "to_dict"):
            meta["hf_config"] = to_json_safe(model.config.to_dict())
        if hasattr(model, "num_parameters"):
            try:
                meta["total_parameters"] = int(model.num_parameters())
            except Exception:
                pass
        return meta

    def save(self, model: Any, path: Path) -> str:
        if hasattr(model, "save_pretrained"):
            path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(path))
            return self.name
        return super().save(model, path)


class JAXAdapter(FrameworkAdapter):
    name = "jax"

    def matches(self, model: Any) -> bool:
        mod = type(model).__module__
        return mod.startswith(("jax", "flax", "equinox", "haiku"))

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        meta = super().extract_metadata(model)
        try:
            import jax  # type: ignore

            meta["jax_devices"] = [str(d) for d in jax.devices()]
        except Exception:
            pass
        return meta


class GBDTAdapter(FrameworkAdapter):
    name = "gbdt"

    def matches(self, model: Any) -> bool:
        return type(model).__module__.startswith(("xgboost", "lightgbm", "catboost"))

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        mod = type(model).__module__
        fw = mod.split(".")[0]
        meta = {"framework": fw, "model_class": f"{mod}.{type(model).__name__}"}
        if hasattr(model, "get_params"):
            meta["params"] = to_json_safe(model.get_params())
        return meta

    def save(self, model: Any, path: Path) -> str:
        mod = type(model).__module__.split(".")[0]
        if hasattr(model, "save_model"):
            model.save_model(str(path))
            return mod
        return super().save(model, path)


class ONNXAdapter(FrameworkAdapter):
    name = "onnx"

    def matches(self, model: Any) -> bool:
        return type(model).__module__.startswith(("onnx", "onnxruntime"))

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        meta = super().extract_metadata(model)
        if hasattr(model, "graph") and hasattr(model.graph, "node"):
            meta["op_types"] = sorted({n.op_type for n in model.graph.node})
            meta["num_nodes"] = len(model.graph.node)
        elif hasattr(model, "get_inputs"):
            meta["inputs"] = [i.name for i in model.get_inputs()]
            meta["outputs"] = [o.name for o in model.get_outputs()]
        return meta

    def predict(self, model: Any, X: Any) -> Any:
        if hasattr(model, "run") and hasattr(model, "get_inputs"):
            inp_name = model.get_inputs()[0].name
            return model.run(None, {inp_name: X})[0]
        raise NotImplementedError("ONNX prediction requires an onnxruntime.InferenceSession")


class KerasAdapter(FrameworkAdapter):
    name = "keras"

    def matches(self, model: Any) -> bool:
        return type(model).__module__.startswith(("keras", "tensorflow.keras", "tf_keras"))

    def save(self, model: Any, path: Path) -> str:
        if hasattr(model, "save"):
            model.save(str(path))
            return self.name
        return super().save(model, path)


class SklearnAdapter(FrameworkAdapter):
    name = "scikit-learn"

    def matches(self, model: Any) -> bool:
        return type(model).__module__.startswith("sklearn")

    def extract_metadata(self, model: Any) -> Dict[str, Any]:
        meta = super().extract_metadata(model)
        if hasattr(model, "get_params"):
            meta["params"] = to_json_safe(model.get_params(deep=False))
        return meta

    def save(self, model: Any, path: Path) -> str:
        try:
            import joblib  # type: ignore

            joblib.dump(model, str(path))
            return "sklearn/joblib"
        except ImportError:
            return super().save(model, path)


BUILTIN_ADAPTERS: List[FrameworkAdapter] = [
    LightningAdapter(),
    HuggingFaceAdapter(),
    FastAIAdapter(),
    PyTorchAdapter(),
    JAXAdapter(),
    GBDTAdapter(),
    ONNXAdapter(),
    KerasAdapter(),
    SklearnAdapter(),
]


def resolve_framework_adapter(model: Any) -> FrameworkAdapter:
    """Find a matching registered or built-in FrameworkAdapter for ``model``."""
    for plugin in default_registry.iter_plugins("framework_adapter").values():
        try:
            if hasattr(plugin, "matches") and plugin.matches(model):
                return plugin
        except Exception:
            pass
    for adapter in BUILTIN_ADAPTERS:
        if adapter.matches(model):
            return adapter
    return FrameworkAdapter()
