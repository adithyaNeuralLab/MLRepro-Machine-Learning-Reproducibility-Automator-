"""Random seed configuration and determinism capture utilities."""

from __future__ import annotations

import importlib.util
import os
import random
import sys
from typing import Optional

from .models import SeedRecord


def _is_available(module_name: str) -> bool:
    return module_name in sys.modules or importlib.util.find_spec(module_name) is not None


def set_global_seed(
    seed: int,
    deterministic: bool = True,
    seed_numpy: bool = True,
    seed_torch: bool = True,
    seed_tensorflow: bool = False,
) -> SeedRecord:
    """Set random seeds and deterministic flags across Python and ML frameworks.

    Args:
        seed: Non-negative integer seed applied across libraries.
        deterministic: Enable deterministic execution settings where supported.
        seed_numpy: Seed NumPy's legacy RNG if available.
        seed_torch: Seed PyTorch CPU/CUDA RNGs and cuDNN flags if available.
        seed_tensorflow: Seed TensorFlow if available (off by default unless TF is
            already imported to avoid slow TF startup in non-TF runs; set True or
            import tensorflow beforehand to seed TF automatically).

    Returns:
        A populated :class:`SeedRecord` describing what was configured.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")

    record = SeedRecord(master_seed=seed, deterministic_mode=deterministic)

    os.environ["PYTHONHASHSEED"] = str(seed)
    record.python_hash_seed = str(seed)

    random.seed(seed)
    record.python_random_seeded = True

    if seed_numpy and _is_available("numpy"):
        try:
            import numpy as np  # type: ignore

            np.random.seed(seed)
            record.numpy_seeded = True
        except Exception as exc:  # pragma: no cover
            record.notes.append(f"NumPy seeding skipped: {exc}")

    if seed_torch and ("torch" in sys.modules or _is_available("torch")):
        try:
            import torch  # type: ignore

            torch.manual_seed(seed)
            record.torch_seeded = True

            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                record.torch_cuda_seeded = True

            if deterministic:
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
                if hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
                    record.cudnn_deterministic = True
                    record.cudnn_benchmark = False
                if hasattr(torch, "use_deterministic_algorithms"):
                    try:
                        torch.use_deterministic_algorithms(True, warn_only=True)
                    except TypeError:
                        torch.use_deterministic_algorithms(True)
                    except Exception as exc:
                        record.notes.append(f"torch deterministic algorithms note: {exc}")
            else:
                if hasattr(torch.backends, "cudnn"):
                    record.cudnn_deterministic = bool(torch.backends.cudnn.deterministic)
                    record.cudnn_benchmark = bool(torch.backends.cudnn.benchmark)
        except Exception as exc:  # pragma: no cover
            record.notes.append(f"PyTorch seeding skipped: {exc}")

    should_seed_tf = seed_tensorflow or ("tensorflow" in sys.modules)
    if should_seed_tf and _is_available("tensorflow"):
        try:
            import tensorflow as tf  # type: ignore

            tf.random.set_seed(seed)
            record.tensorflow_seeded = True
            if deterministic and hasattr(tf.config, "experimental"):
                enable_det = getattr(
                    tf.config.experimental, "enable_op_determinism", None
                )
                if callable(enable_det):
                    enable_det()
        except Exception as exc:  # pragma: no cover
            record.notes.append(f"TensorFlow seeding skipped: {exc}")

    return record


def capture_seed_state(existing: Optional[SeedRecord] = None) -> SeedRecord:
    """Inspect current runtime seed and determinism flags without mutating RNGs."""
    record = existing if existing is not None else SeedRecord()
    record.python_hash_seed = os.environ.get("PYTHONHASHSEED")

    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        try:
            if hasattr(torch.backends, "cudnn"):
                record.cudnn_deterministic = bool(torch.backends.cudnn.deterministic)
                record.cudnn_benchmark = bool(torch.backends.cudnn.benchmark)
            if hasattr(torch, "are_deterministic_algorithms_enabled"):
                record.deterministic_mode = bool(
                    record.deterministic_mode
                    or torch.are_deterministic_algorithms_enabled()
                )
        except Exception:
            pass

    return record
