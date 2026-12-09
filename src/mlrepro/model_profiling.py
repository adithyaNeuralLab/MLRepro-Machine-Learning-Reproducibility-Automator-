"""Model architecture fingerprinting, distributed training, and mixed-precision tracking."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional

from .models import to_json_safe


_TORCH_ACTIVATIONS = (
    "ReLU",
    "LeakyReLU",
    "GELU",
    "SiLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "LogSoftmax",
    "ELU",
    "SELU",
    "Mish",
)


def _estimate_torch_flops(model: Any, sample_input: Any = None) -> Optional[int]:
    """Estimate MACs/FLOPs for PyTorch models (hook-based with sample_input or static Linear)."""
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
    except ImportError:
        return None

    if sample_input is not None:
        total_flops = 0
        hooks: List[Any] = []

        def _linear_hook(mod: Any, inp: Any, out: Any) -> None:
            nonlocal total_flops
            if hasattr(out, "numel") and hasattr(mod, "in_features"):
                # 2 * MACs for multiply-add
                batch = out.numel() // max(1, mod.out_features)
                total_flops += int(2 * batch * mod.in_features * mod.out_features)

        def _conv2d_hook(mod: Any, inp: Any, out: Any) -> None:
            nonlocal total_flops
            if hasattr(out, "shape") and len(out.shape) == 4:
                b, c_out, h_out, w_out = out.shape
                kh, kw = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
                macs_per_out = (mod.in_channels // max(1, mod.groups)) * kh * kw
                total_flops += int(2 * b * c_out * h_out * w_out * macs_per_out)

        for m in model.modules():
            if isinstance(m, nn.Linear):
                hooks.append(m.register_forward_hook(_linear_hook))
            elif isinstance(m, nn.Conv2d):
                hooks.append(m.register_forward_hook(_conv2d_hook))

        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                model(sample_input)
        finally:
            for h in hooks:
                h.remove()
            model.train(was_training)
        return total_flops

    # Fallback static estimate for a single sample across Linear layers
    static_flops = 0
    for m in model.modules():
        if type(m).__name__ == "Linear" and hasattr(m, "in_features") and hasattr(m, "out_features"):
            static_flops += int(2 * m.in_features * m.out_features)
    return static_flops or None


def fingerprint_model_architecture(
    model: Any,
    optimizer: Any = None,
    loss_fn: Any = None,
    scheduler: Any = None,
    sample_input: Any = None,
) -> Dict[str, Any]:
    """Capture layer configs, parameter counts, activations, optimizer/loss/scheduler, and FLOPs."""
    mod = type(model).__module__
    spec: Dict[str, Any] = {
        "model_class": f"{mod}.{type(model).__name__}",
        "framework": "unknown",
        "layers": [],
        "activations": [],
        "total_parameters": None,
        "trainable_parameters": None,
        "estimated_flops": None,
        "optimizer": None,
        "loss_function": None,
        "scheduler": None,
    }

    if mod.startswith("torch") and hasattr(model, "named_modules"):
        spec["framework"] = "pytorch"
        params = list(model.parameters())
        spec["total_parameters"] = int(sum(p.numel() for p in params))
        spec["trainable_parameters"] = int(
            sum(p.numel() for p in params if getattr(p, "requires_grad", False))
        )
        layers: List[Dict[str, Any]] = []
        activations: List[str] = []
        for name, sub in model.named_modules():
            if name == "":
                continue
            cls_name = type(sub).__name__
            if cls_name in _TORCH_ACTIVATIONS and cls_name not in activations:
                activations.append(cls_name)
            layer_info: Dict[str, Any] = {"name": name, "type": cls_name}
            for attr in ("in_features", "out_features", "in_channels", "out_channels", "kernel_size", "stride", "padding", "p", "num_features"):
                if hasattr(sub, attr):
                    layer_info[attr] = to_json_safe(getattr(sub, attr))
            sub_params = sum(p.numel() for p in sub.parameters(recurse=False))
            if sub_params:
                layer_info["params"] = int(sub_params)
            layers.append(layer_info)
        spec["layers"] = layers
        spec["activations"] = activations
        spec["model_graph_summary"] = repr(model)
        spec["estimated_flops"] = _estimate_torch_flops(model, sample_input=sample_input)

    elif (mod.startswith("keras") or mod.startswith("tensorflow")) and hasattr(model, "layers"):
        spec["framework"] = "keras"
        if hasattr(model, "count_params"):
            spec["total_parameters"] = int(model.count_params())
        spec["layers"] = [
            {"name": l.name, "type": type(l).__name__, "config": to_json_safe(l.get_config())}
            for l in getattr(model, "layers", [])
        ]
        if getattr(model, "optimizer", None) is not None:
            optimizer = model.optimizer
        if getattr(model, "loss", None) is not None and loss_fn is None:
            loss_fn = model.loss

    elif mod.startswith("sklearn"):
        spec["framework"] = "scikit-learn"
        if hasattr(model, "get_params"):
            spec["layers"] = [{"name": type(model).__name__, "params": to_json_safe(model.get_params(deep=False))}]
        if hasattr(model, "coef_"):
            try:
                spec["total_parameters"] = int(model.coef_.size + getattr(model, "intercept_", 0).size)
            except Exception:
                pass
        if hasattr(model, "activation"):
            spec["activations"] = [str(model.activation)]

    if optimizer is not None:
        opt_info: Dict[str, Any] = {"type": f"{type(optimizer).__module__}.{type(optimizer).__name__}"}
        if hasattr(optimizer, "defaults"):
            opt_info["defaults"] = to_json_safe(optimizer.defaults)
        if hasattr(optimizer, "param_groups"):
            opt_info["num_param_groups"] = len(optimizer.param_groups)
        elif hasattr(optimizer, "get_config"):
            opt_info["config"] = to_json_safe(optimizer.get_config())
        spec["optimizer"] = opt_info

    if loss_fn is not None:
        if isinstance(loss_fn, str):
            spec["loss_function"] = {"type": loss_fn}
        else:
            spec["loss_function"] = {"type": f"{type(loss_fn).__module__}.{type(loss_fn).__name__}"}

    if scheduler is not None:
        sch_info: Dict[str, Any] = {"type": f"{type(scheduler).__module__}.{type(scheduler).__name__}"}
        if hasattr(scheduler, "state_dict"):
            try:
                sch_info["state"] = to_json_safe(scheduler.state_dict())
            except Exception:
                pass
        spec["scheduler"] = sch_info

    canonical = json.dumps(to_json_safe(spec), sort_keys=True)
    spec["architecture_digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return to_json_safe(spec)


def capture_distributed_config(
    strategy: Optional[str] = None,
    gradient_accumulation_steps: Optional[int] = None,
    sampler_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Capture multi-GPU, multi-node, DDP, FSDP, DeepSpeed, and Horovod runtime config."""
    env = os.environ
    world_size = int(env.get("WORLD_SIZE", env.get("OMPI_COMM_WORLD_SIZE", "1")))
    rank = int(env.get("RANK", env.get("OMPI_COMM_WORLD_RANK", "0")))
    local_rank = int(env.get("LOCAL_RANK", env.get("OMPI_COMM_WORLD_LOCAL_RANK", "0")))

    backend = None
    is_initialized = False
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "distributed"):
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                is_initialized = True
                world_size = torch.distributed.get_world_size()
                rank = torch.distributed.get_rank()
                backend = str(torch.distributed.get_backend())
        except Exception:
            pass

    detected_strategy = strategy
    if detected_strategy is None:
        if any(k.startswith("DEEPSPEED") for k in env):
            detected_strategy = "deepspeed"
        elif any(k.startswith("HOROVOD") for k in env):
            detected_strategy = "horovod"
        elif is_initialized or world_size > 1:
            detected_strategy = "ddp"
        else:
            detected_strategy = "single-process"

    return {
        "distributed": world_size > 1 or is_initialized,
        "strategy": detected_strategy,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "node_rank": int(env.get("GROUP_RANK", env.get("NODE_RANK", "0"))),
        "master_addr": env.get("MASTER_ADDR"),
        "master_port": env.get("MASTER_PORT"),
        "backend": backend,
        "torch_distributed_initialized": is_initialized,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "sampler_seed": sampler_seed,
        "nccl_debug": env.get("NCCL_DEBUG"),
        "nccl_deterministic": env.get("NCCL_ALGO"),
    }


def capture_precision_config(
    precision_mode: Optional[str] = None,
    scaler: Any = None,
    model: Any = None,
) -> Dict[str, Any]:
    """Capture FP16/BF16/FP32/TF32, GradScaler, and quantization settings."""
    info: Dict[str, Any] = {
        "precision_mode": precision_mode or "fp32",
        "tf32_matmul_allowed": None,
        "tf32_cudnn_allowed": None,
        "autocast_gpu_dtype": None,
        "autocast_cpu_dtype": None,
        "grad_scaler": None,
        "quantized": False,
        "parameter_dtypes": [],
    }

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                info["tf32_matmul_allowed"] = bool(torch.backends.cuda.matmul.allow_tf32)
            if hasattr(torch.backends, "cudnn"):
                info["tf32_cudnn_allowed"] = bool(torch.backends.cudnn.allow_tf32)
            if hasattr(torch, "get_autocast_dtype"):
                info["autocast_gpu_dtype"] = str(torch.get_autocast_dtype("cuda"))
                info["autocast_cpu_dtype"] = str(torch.get_autocast_dtype("cpu"))
            else:
                if hasattr(torch, "get_autocast_gpu_dtype"):
                    info["autocast_gpu_dtype"] = str(torch.get_autocast_gpu_dtype())
                if hasattr(torch, "get_autocast_cpu_dtype"):
                    info["autocast_cpu_dtype"] = str(torch.get_autocast_cpu_dtype())
        except Exception:
            pass

    if scaler is not None and hasattr(scaler, "state_dict"):
        try:
            info["grad_scaler"] = to_json_safe(scaler.state_dict())
        except Exception:
            info["grad_scaler"] = {"enabled": getattr(scaler, "is_enabled", lambda: True)()}

    if model is not None and hasattr(model, "parameters"):
        try:
            dtypes = sorted({str(p.dtype) for p in model.parameters()})
            info["parameter_dtypes"] = dtypes
            if any("int8" in d or "int4" in d or "qint" in d for d in dtypes):
                info["quantized"] = True
            if precision_mode is None and dtypes:
                if any("bfloat16" in d for d in dtypes):
                    info["precision_mode"] = "bf16"
                elif any("float16" in d for d in dtypes):
                    info["precision_mode"] = "fp16"
        except Exception:
            pass

    return info
