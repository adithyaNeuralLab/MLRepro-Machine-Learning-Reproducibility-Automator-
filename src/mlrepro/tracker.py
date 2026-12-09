"""Core ExperimentTracker, context manager, and @reproducible decorator."""

from __future__ import annotations

import functools
import inspect
import re
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, TypeVar, Union, overload

from .checkpoints import record_checkpoint, save_checkpoint
from .datasets import fingerprint_dataset
from .environment import capture_environment
from .gpu import capture_gpu_config
from .hardware import HardwareMonitor
from .integrations import extract_hyperparameters, inspect_model_metadata
from .lineage import LineageGraph, capture_git_extended
from .metrics import MetricLogger
from .model_profiling import (
    capture_distributed_config,
    capture_precision_config,
    fingerprint_model_architecture,
)
from .models import (
    CheckpointRecord,
    DatasetRecord,
    ExperimentRecord,
    MetricEntry,
    to_json_safe,
)
from .privacy import PrivacyConfig, sanitize_record_dict
from .reports import write_reports
from .scoring import compute_reproducibility_score
from .seeds import capture_seed_state, set_global_seed

F = TypeVar("F", bound=Callable[..., Any])


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return slug or "experiment"


@dataclass
class ReproConfig:
    """Configuration options for :class:`ExperimentTracker`."""

    output_dir: Union[Path, str] = "mlrepro_runs"
    monitor_hardware: bool = True
    hardware_interval: float = 1.0
    max_hardware_samples: int = 2000
    include_all_packages: bool = True
    report_formats: tuple[str, ...] = ("json", "md", "html")
    write_frozen_requirements: bool = True
    deterministic: bool = True
    seed_tensorflow: bool = False
    privacy: Optional[PrivacyConfig] = None
    save_lineage: bool = True
    capture_git_diff: bool = False


class ExperimentTracker:
    """Tracks all reproducibility metadata and generates reports for an ML run."""

    def __init__(
        self,
        name: str = "experiment",
        output_dir: Optional[Union[Path, str]] = None,
        run_dir: Optional[Union[Path, str]] = None,
        seed: Optional[int] = None,
        deterministic: Optional[bool] = None,
        datasets: Optional[Union[Dict[str, Any], Sequence[Any]]] = None,
        hyperparameters: Any = None,
        tags: Sequence[str] = (),
        description: Optional[str] = None,
        monitor_hardware: Optional[bool] = None,
        hardware_interval: Optional[float] = None,
        report_formats: Optional[Sequence[str]] = None,
        config: Optional[ReproConfig] = None,
    ) -> None:
        self.config = config or ReproConfig()
        if output_dir is not None:
            self.config.output_dir = output_dir
        if deterministic is not None:
            self.config.deterministic = deterministic
        if monitor_hardware is not None:
            self.config.monitor_hardware = monitor_hardware
        if hardware_interval is not None:
            self.config.hardware_interval = hardware_interval
        if report_formats is not None:
            self.config.report_formats = tuple(report_formats)

        now = _utc_now()
        short_uid = uuid.uuid4().hex[:8]
        self.experiment_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{short_uid}"
        self.name = name

        if run_dir is not None:
            self.run_dir = Path(run_dir).resolve()
        else:
            base = Path(self.config.output_dir).resolve()
            self.run_dir = base / f"{now.strftime('%Y%m%d_%H%M%S')}_{_slugify(name)}_{short_uid}"

        self._seed_arg = seed
        self._initial_datasets = datasets
        self._initial_hyperparameters = hyperparameters
        self._started = False
        self._finished = False
        self._start_monotonic: Optional[float] = None
        self._monitor: Optional[HardwareMonitor] = None
        self._metric_logger = MetricLogger()
        self._written_reports: Dict[str, Path] = {}

        self.record = ExperimentRecord(
            experiment_id=self.experiment_id,
            name=name,
            status="initialized",
            description=description,
            tags=list(tags),
            created_at=now.isoformat(),
            output_dir=str(self.run_dir),
        )

    @property
    def report_paths(self) -> Dict[str, Path]:
        """Mapping of generated report types (``json``, ``md``, ``html``) to paths."""
        return dict(self._written_reports)

    def _elapsed(self) -> Optional[float]:
        if self._start_monotonic is None:
            return None
        return round(time.monotonic() - self._start_monotonic, 3)

    def start(self) -> "ExperimentTracker":
        """Initialize the run directory, capture environment/GPU, set seeds, and start monitoring."""
        if self._started:
            return self
        self._started = True
        self.run_dir.mkdir(parents=True, exist_ok=True)

        now = _utc_now()
        self._start_monotonic = time.monotonic()
        self.record.started_at = now.isoformat()
        self.record.status = "running"

        if self._seed_arg is not None:
            self.record.seeds = set_global_seed(
                self._seed_arg,
                deterministic=self.config.deterministic,
                seed_tensorflow=self.config.seed_tensorflow,
            )
        else:
            self.record.seeds = capture_seed_state()

        self.record.environment = capture_environment(
            include_all_packages=self.config.include_all_packages
        )
        self.record.gpu_config = capture_gpu_config()

        if self._initial_hyperparameters is not None:
            self.log_hyperparameters(self._initial_hyperparameters)

        if self._initial_datasets is not None:
            if isinstance(self._initial_datasets, dict):
                for ds_name, ds_obj in self._initial_datasets.items():
                    self.log_dataset(ds_obj, name=str(ds_name))
            elif isinstance(self._initial_datasets, (list, tuple)):
                for idx, ds_obj in enumerate(self._initial_datasets):
                    self.log_dataset(ds_obj, name=f"dataset_{idx}")
            else:
                self.log_dataset(self._initial_datasets)

        if self.config.monitor_hardware:
            self._monitor = HardwareMonitor(
                interval_seconds=self.config.hardware_interval,
                max_samples=self.config.max_hardware_samples,
            )
            self._monitor.start()

        return self

    def __enter__(self) -> "ExperimentTracker":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is not None:
            err = {
                "type": exc_type.__name__,
                "message": str(exc_val),
                "traceback": "".join(traceback.format_exception(exc_type, exc_val, exc_tb)),
            }
            self.finish(status="failed", error=err)
        else:
            self.finish(status="completed")
        return False

    def set_seed(self, seed: int, deterministic: Optional[bool] = None) -> None:
        """Apply and record a global random seed."""
        det = self.config.deterministic if deterministic is None else deterministic
        self.record.seeds = set_global_seed(
            seed,
            deterministic=det,
            seed_tensorflow=self.config.seed_tensorflow,
        )

    def log_dataset(
        self,
        dataset: Any,
        name: Optional[str] = None,
        version: Optional[str] = None,
        split: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DatasetRecord:
        """Fingerprint and record a dataset version."""
        ds_rec = fingerprint_dataset(
            dataset=dataset,
            name=name,
            version=version,
            split=split,
            metadata=metadata,
        )
        self.record.datasets.append(ds_rec)
        return ds_rec

    def log_hyperparameters(self, params: Any, prefix: str = "") -> Dict[str, Any]:
        """Log hyperparameters from a dict, Namespace, dataclass, or estimator."""
        extracted = extract_hyperparameters(params, prefix=prefix)
        self.record.hyperparameters.update(extracted)
        return extracted

    def log_param(self, key: str, value: Any) -> None:
        """Log a single hyperparameter key-value pair."""
        self.record.hyperparameters[str(key)] = to_json_safe(value)

    def log_metric(
        self,
        name: str,
        value: Any,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        split: str = "train",
    ) -> MetricEntry:
        """Log a single training or evaluation metric."""
        entry = self._metric_logger.log(
            name=name,
            value=value,
            step=step,
            epoch=epoch,
            split=split,
            elapsed_seconds=self._elapsed(),
        )
        self.record.metrics_history = self._metric_logger.entries
        self.record.metrics_summary = self._metric_logger.summary
        return entry

    def log_metrics(
        self,
        metrics: Dict[str, Any],
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        split: str = "train",
    ) -> list[MetricEntry]:
        """Log a dictionary of metrics."""
        entries = self._metric_logger.log_dict(
            metrics=metrics,
            step=step,
            epoch=epoch,
            split=split,
            elapsed_seconds=self._elapsed(),
        )
        self.record.metrics_history = self._metric_logger.entries
        self.record.metrics_summary = self._metric_logger.summary
        return entries

    def log_eval_metrics(
        self,
        metrics: Dict[str, Any],
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        split: str = "eval",
    ) -> list[MetricEntry]:
        """Convenience helper for logging evaluation metrics."""
        return self.log_metrics(metrics=metrics, step=step, epoch=epoch, split=split)

    def _apply_checkpoint_record(
        self, ckpt: CheckpointRecord, exclusive_best: bool
    ) -> CheckpointRecord:
        if ckpt.is_best and exclusive_best:
            for prev in self.record.checkpoints:
                prev.is_best = False
        self.record.checkpoints.append(ckpt)
        return ckpt

    def save_checkpoint(
        self,
        model: Any,
        filename: Optional[str] = None,
        path: Optional[Union[Path, str]] = None,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        is_best: bool = False,
        metric_name: Optional[str] = None,
        metric_value: Optional[float] = None,
        extra_state: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        exclusive_best: bool = True,
    ) -> CheckpointRecord:
        """Save a model checkpoint and record its hash, size, and metrics."""
        if path is not None:
            target = Path(path)
        else:
            if filename is None:
                mod = type(model).__module__
                ext = ".pt" if mod.startswith("torch") else ".keras" if mod.startswith(("keras", "tensorflow")) else ".joblib"
                tag = f"step_{step}" if step is not None else f"epoch_{epoch}" if epoch is not None else f"ckpt_{len(self.record.checkpoints) + 1}"
                filename = f"model_{tag}{ext}"
            target = self.run_dir / "checkpoints" / filename

        ckpt = save_checkpoint(
            model=model,
            path=target,
            step=step,
            epoch=epoch,
            is_best=is_best,
            metric_name=metric_name,
            metric_value=metric_value,
            extra_state=extra_state,
            metadata=metadata,
        )
        return self._apply_checkpoint_record(ckpt, exclusive_best=exclusive_best)

    def register_checkpoint(
        self,
        path: Union[Path, str],
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        framework: Optional[str] = None,
        is_best: bool = False,
        metric_name: Optional[str] = None,
        metric_value: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        exclusive_best: bool = True,
    ) -> CheckpointRecord:
        """Record an already-saved model checkpoint file or directory."""
        ckpt = record_checkpoint(
            path=path,
            step=step,
            epoch=epoch,
            framework=framework,
            is_best=is_best,
            metric_name=metric_name,
            metric_value=metric_value,
            metadata=metadata,
        )
        return self._apply_checkpoint_record(ckpt, exclusive_best=exclusive_best)

    def log_model_info(self, model: Any) -> Dict[str, Any]:
        """Inspect and log model architecture / parameter count metadata."""
        info = inspect_model_metadata(model)
        self.record.hyperparameters["_model_info"] = info
        return info

    def log_architecture(
        self,
        model: Any,
        optimizer: Any = None,
        loss_fn: Any = None,
        scheduler: Any = None,
        sample_input: Any = None,
    ) -> Dict[str, Any]:
        """Fingerprint model architecture, layers, activations, optimizer, and FLOPs."""
        arch = fingerprint_model_architecture(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            scheduler=scheduler,
            sample_input=sample_input,
        )
        self.record.hyperparameters["_architecture"] = arch
        return arch

    def log_distributed(
        self,
        strategy: Optional[str] = None,
        gradient_accumulation_steps: Optional[int] = None,
        sampler_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Capture distributed training configuration (DDP/FSDP/DeepSpeed/Horovod)."""
        dist = capture_distributed_config(
            strategy=strategy,
            gradient_accumulation_steps=gradient_accumulation_steps,
            sampler_seed=sampler_seed,
        )
        self.record.hyperparameters["_distributed"] = dist
        return dist

    def log_precision(
        self,
        precision_mode: Optional[str] = None,
        scaler: Any = None,
        model: Any = None,
    ) -> Dict[str, Any]:
        """Capture mixed-precision and quantization configuration."""
        prec = capture_precision_config(
            precision_mode=precision_mode,
            scaler=scaler,
            model=model,
        )
        self.record.hyperparameters["_precision"] = prec
        return prec

    def get_reproducibility_score(self) -> Dict[str, Any]:
        """Compute current reproducibility score (0-100) for this experiment."""
        return compute_reproducibility_score(self.record)

    def log_artifact(
        self,
        path: Union[Path, str],
        name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record an arbitrary output artifact path."""
        resolved = Path(path).resolve()
        entry = {
            "name": name or resolved.name,
            "path": str(resolved),
            "exists": resolved.exists(),
            "metadata": to_json_safe(metadata or {}),
        }
        self.record.artifacts.append(entry)
        return entry

    def add_note(self, note: str) -> None:
        """Append a human-readable note to the experiment record."""
        self.record.notes.append(str(note))

    def finish(
        self,
        status: str = "completed",
        error: Optional[Dict[str, str]] = None,
    ) -> ExperimentRecord:
        """Finalize timing, stop hardware monitoring, refresh state, and generate reports."""
        if self._finished:
            return self.record

        if not self._started:
            self.start()

        self._finished = True
        now = _utc_now()
        self.record.ended_at = now.isoformat()
        self.record.duration_seconds = self._elapsed()
        self.record.status = status
        if error is not None:
            self.record.error = error

        if self._monitor is not None:
            self.record.hardware = self._monitor.stop()

        # Refresh seed determinism flags and GPU config in case frameworks were imported during run.
        self.record.seeds = capture_seed_state(self.record.seeds)
        self.record.gpu_config = capture_gpu_config()
        self.record.metrics_history = self._metric_logger.entries
        self.record.metrics_summary = self._metric_logger.summary

        if self.config.capture_git_diff and self.record.environment and self.record.environment.git.is_git_repo:
            self.record.hyperparameters["_git_extended"] = capture_git_extended(
                self.record.environment.working_directory
            )

        manifest_dict = self.record.to_dict()
        manifest_dict = sanitize_record_dict(manifest_dict, config=self.config.privacy)
        manifest_dict["_reproducibility_score"] = compute_reproducibility_score(manifest_dict)

        self._written_reports = write_reports(
            record=manifest_dict,
            output_dir=self.run_dir,
            formats=self.config.report_formats,
            write_frozen_requirements=self.config.write_frozen_requirements,
        )
        if self.config.save_lineage:
            lineage_path = self.run_dir / "lineage.json"
            LineageGraph.from_manifest(manifest_dict).save(lineage_path)
            self._written_reports["lineage"] = lineage_path

        return self.record


def track_experiment(
    name: str = "experiment",
    **kwargs: Any,
) -> ExperimentTracker:
    """Create a context-managed :class:`ExperimentTracker`."""
    return ExperimentTracker(name=name, **kwargs)


@overload
def reproducible(func: F) -> F: ...


@overload
def reproducible(
    func: None = None,
    *,
    name: Optional[str] = None,
    output_dir: Optional[Union[Path, str]] = None,
    seed: Optional[int] = None,
    deterministic: bool = True,
    monitor_hardware: bool = True,
    hardware_interval: float = 1.0,
    capture_args: bool = True,
    tags: Sequence[str] = (),
) -> Callable[[F], F]: ...


def reproducible(
    func: Optional[F] = None,
    *,
    name: Optional[str] = None,
    output_dir: Optional[Union[Path, str]] = None,
    seed: Optional[int] = None,
    deterministic: bool = True,
    monitor_hardware: bool = True,
    hardware_interval: float = 1.0,
    capture_args: bool = True,
    tags: Sequence[str] = (),
) -> Union[F, Callable[[F], F]]:
    """Decorator that wraps a training function with automatic MLRepro tracking.

    Automatically binds function arguments as hyperparameters (excluding an optional
    ``tracker`` parameter if the function accepts one), applies seeds, monitors hardware,
    logs returned numeric dictionary entries as ``eval`` metrics, and writes reports.
    """

    def decorator(target: F) -> F:
        sig = inspect.signature(target)
        accepts_tracker = "tracker" in sig.parameters

        @functools.wraps(target)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            exp_name = name or target.__name__
            tracker = ExperimentTracker(
                name=exp_name,
                output_dir=output_dir,
                seed=seed,
                deterministic=deterministic,
                monitor_hardware=monitor_hardware,
                hardware_interval=hardware_interval,
                tags=tags,
            )

            with tracker:
                if capture_args:
                    try:
                        bound = sig.bind_partial(*args, **kwargs)
                        bound.apply_defaults()
                        hparams = {
                            k: v
                            for k, v in bound.arguments.items()
                            if k != "tracker"
                        }
                        if hparams:
                            tracker.log_hyperparameters(hparams)
                    except Exception:
                        pass

                call_kwargs = dict(kwargs)
                if accepts_tracker and "tracker" not in call_kwargs:
                    call_kwargs["tracker"] = tracker

                result = target(*args, **call_kwargs)
                if isinstance(result, dict):
                    numeric_metrics = {}
                    for k, v in result.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            numeric_metrics[str(k)] = float(v)
                    if numeric_metrics:
                        tracker.log_eval_metrics(numeric_metrics)
                return result

        return wrapper  # type: ignore[return-value]

    if func is not None:
        return decorator(func)
    return decorator
