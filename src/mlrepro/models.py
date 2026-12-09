"""Structured data models for MLRepro experiment reproducibility records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


def to_json_safe(value: Any) -> Any:
    """Recursively convert arbitrary Python objects into JSON-serializable values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_safe(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return to_json_safe(value.to_dict())
    if hasattr(value, "item") and callable(value.item):
        # Handles numpy/torch scalar values cleanly.
        try:
            return to_json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return {
            str(k): to_json_safe(v)
            for k, v in vars(value).items()
            if not str(k).startswith("_")
        }
    return repr(value)


@dataclass
class DatasetRecord:
    """Version and integrity metadata for a dataset used in an experiment."""

    name: str
    version: str
    source: str
    digest: str
    digest_algorithm: str = "sha256"
    num_files: Optional[int] = None
    total_bytes: Optional[int] = None
    shape: Optional[List[int]] = None
    num_samples: Optional[int] = None
    split: Optional[str] = None
    dvc_md5: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class SeedRecord:
    """Random seed and deterministic execution settings."""

    master_seed: Optional[int] = None
    python_hash_seed: Optional[str] = None
    python_random_seeded: bool = False
    numpy_seeded: bool = False
    torch_seeded: bool = False
    torch_cuda_seeded: bool = False
    tensorflow_seeded: bool = False
    deterministic_mode: bool = False
    cudnn_deterministic: Optional[bool] = None
    cudnn_benchmark: Optional[bool] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class GitInfo:
    """Git repository state at the time of the experiment."""

    is_git_repo: bool = False
    commit: Optional[str] = None
    branch: Optional[str] = None
    is_dirty: Optional[bool] = None
    remote_url: Optional[str] = None
    dirty_files: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class EnvironmentRecord:
    """Software, OS, CPU, and library version snapshot."""

    python_version: str
    python_executable: str
    os_name: str
    os_release: str
    platform: str
    machine: str
    processor: str
    hostname: str
    working_directory: str
    command: List[str] = field(default_factory=list)
    cpu_count_logical: Optional[int] = None
    cpu_count_physical: Optional[int] = None
    total_ram_gb: Optional[float] = None
    key_libraries: Dict[str, Optional[str]] = field(default_factory=dict)
    installed_packages: Dict[str, str] = field(default_factory=dict)
    git: GitInfo = field(default_factory=GitInfo)
    env_vars: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class GPUDeviceInfo:
    """Hardware details for a single GPU device."""

    index: int
    name: str
    backend: str
    total_memory_mb: Optional[float] = None
    compute_capability: Optional[str] = None
    uuid: Optional[str] = None
    multi_processor_count: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class GPUConfigRecord:
    """GPU availability, driver/CUDA/cuDNN versions, and device inventory."""

    cuda_available: bool = False
    mps_available: bool = False
    gpu_count: int = 0
    driver_version: Optional[str] = None
    cuda_version: Optional[str] = None
    cudnn_version: Optional[str] = None
    tf_gpu_count: int = 0
    tf32_matmul_allowed: Optional[bool] = None
    tf32_cudnn_allowed: Optional[bool] = None
    devices: List[GPUDeviceInfo] = field(default_factory=list)
    detection_sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class HardwareSample:
    """Point-in-time hardware utilization sample."""

    timestamp: float
    elapsed_seconds: float
    cpu_percent: Optional[float] = None
    process_cpu_percent: Optional[float] = None
    ram_used_gb: Optional[float] = None
    ram_percent: Optional[float] = None
    process_rss_mb: Optional[float] = None
    gpu_utilization_percent: Optional[float] = None
    gpu_memory_used_mb: Optional[float] = None
    gpu_memory_total_mb: Optional[float] = None
    gpu_temperature_c: Optional[float] = None
    gpu_power_w: Optional[float] = None
    per_gpu: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class HardwareSummary:
    """Aggregated hardware utilization statistics across the training run."""

    sample_count: int = 0
    sampling_interval_seconds: float = 1.0
    cpu_percent_avg: Optional[float] = None
    cpu_percent_max: Optional[float] = None
    ram_percent_avg: Optional[float] = None
    ram_percent_max: Optional[float] = None
    ram_used_gb_max: Optional[float] = None
    process_rss_mb_max: Optional[float] = None
    gpu_utilization_avg: Optional[float] = None
    gpu_utilization_max: Optional[float] = None
    gpu_memory_used_mb_max: Optional[float] = None
    torch_cuda_peak_memory_mb: Optional[float] = None
    gpu_temperature_max_c: Optional[float] = None
    gpu_power_avg_w: Optional[float] = None
    samples: List[HardwareSample] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class CheckpointRecord:
    """Saved or registered model checkpoint metadata."""

    path: str
    step: Optional[int] = None
    epoch: Optional[int] = None
    framework: str = "unknown"
    digest: Optional[str] = None
    size_bytes: Optional[int] = None
    is_best: bool = False
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    created_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class MetricEntry:
    """Individual metric observation logged during training or evaluation."""

    name: str
    value: float
    step: Optional[int] = None
    epoch: Optional[int] = None
    split: str = "train"
    timestamp: Optional[str] = None
    elapsed_seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))


@dataclass
class ExperimentRecord:
    """Complete reproducibility manifest for a single ML experiment."""

    experiment_id: str
    name: str
    status: str = "running"
    description: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    output_dir: Optional[str] = None
    datasets: List[DatasetRecord] = field(default_factory=list)
    seeds: SeedRecord = field(default_factory=SeedRecord)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    environment: Optional[EnvironmentRecord] = None
    gpu_config: Optional[GPUConfigRecord] = None
    hardware: HardwareSummary = field(default_factory=HardwareSummary)
    checkpoints: List[CheckpointRecord] = field(default_factory=list)
    metrics_summary: Dict[str, Any] = field(default_factory=dict)
    metrics_history: List[MetricEntry] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    error: Optional[Dict[str, str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(asdict(self))
