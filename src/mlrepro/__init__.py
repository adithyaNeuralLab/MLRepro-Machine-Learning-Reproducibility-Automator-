"""MLRepro - Machine Learning Reproducibility Automator."""

from .analysis import (
    AblationStudy,
    benchmark_performance,
    compare_against_baseline,
    run_repeated_experiment,
    summarize_metric_samples,
    test_inference_reproducibility,
)
from .artifacts import ArtifactManager
from .checkpoints import (
    CheckpointManager,
    capture_rng_states,
    record_checkpoint,
    restore_rng_states,
    restore_training_state,
    save_checkpoint,
    save_training_state,
)
from .cicd import (
    generate_github_actions_workflow,
    generate_gitlab_ci_config,
    generate_jenkinsfile,
    run_ci_checks,
    write_cicd_template,
)
from .collaboration import (
    WorkspaceConfig,
    WorkspaceManager,
    export_experiment_bundle,
    import_experiment_bundle,
)
from .data_quality import (
    advanced_fingerprint_dataset,
    analyze_data_quality,
    compare_dataset_versions,
    detect_data_leakage,
    detect_dataset_drift,
)
from .datasets import fingerprint_dataset
from .docs_gen import (
    generate_dataset_card,
    generate_model_card,
    generate_paper_methodology,
    validate_paper_reproducibility,
)
from .environment import capture_environment, capture_git_info
from .explainability import compute_feature_importance, log_explanation_artifact
from .external_trackers import export_to_tracker, import_from_tracker
from .fairness import evaluate_fairness
from .frameworks import FrameworkAdapter, resolve_framework_adapter
from .gpu import capture_gpu_config
from .hardware import HardwareMonitor
from .hpo import (
    MLReproOptunaCallback,
    log_hyperopt_trials,
    log_optuna_study,
    log_ray_tune_results,
    log_sklearn_search,
)
from .integrations import (
    create_keras_callback,
    extract_hyperparameters,
    inspect_model_metadata,
)
from .lineage import (
    LineageGraph,
    capture_git_extended,
    create_experiment_git_tag,
)
from .metrics import AsyncMetricBuffer, MetricLogger
from .model_profiling import (
    capture_distributed_config,
    capture_precision_config,
    fingerprint_model_architecture,
)
from .models import (
    CheckpointRecord,
    DatasetRecord,
    EnvironmentRecord,
    ExperimentRecord,
    GPUConfigRecord,
    GPUDeviceInfo,
    HardwareSample,
    HardwareSummary,
    MetricEntry,
    SeedRecord,
)
from .plugins import PluginRegistry, default_registry, register_plugin
from .privacy import (
    PrivacyConfig,
    decrypt_bytes,
    decrypt_file,
    detect_secrets_in_text,
    encrypt_bytes,
    encrypt_file,
    redact_value,
    sanitize_record_dict,
)
from .registry import BenchmarkDatasetRegistry, BenchmarkDatasetSpec, default_dataset_registry
from .reports import (
    compare_experiments,
    format_comparison_markdown,
    render_html_report,
    render_markdown_report,
    write_reports,
)
from .reproduce import (
    RerunEngine,
    generate_conda_env_yaml,
    generate_docker_compose,
    generate_dockerfile,
    generate_venv_scripts,
    write_environment_bundle,
)
from .scoring import (
    analyze_dependency_impact,
    check_reproducibility_alerts,
    compute_reproducibility_score,
)
from .seeds import capture_seed_state, set_global_seed
from .server import create_server, render_dashboard_html, serve_dashboard
from .storage import (
    AzureBlobStorageBackend,
    GCSStorageBackend,
    LocalStorageBackend,
    S3StorageBackend,
    StorageBackend,
    create_storage_backend,
)
from .tracker import ExperimentTracker, ReproConfig, reproducible, track_experiment

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AblationStudy",
    "ArtifactManager",
    "AsyncMetricBuffer",
    "AzureBlobStorageBackend",
    "BenchmarkDatasetRegistry",
    "BenchmarkDatasetSpec",
    "CheckpointManager",
    "CheckpointRecord",
    "DatasetRecord",
    "EnvironmentRecord",
    "ExperimentRecord",
    "ExperimentTracker",
    "FrameworkAdapter",
    "GCSStorageBackend",
    "GPUConfigRecord",
    "GPUDeviceInfo",
    "HardwareMonitor",
    "HardwareSample",
    "HardwareSummary",
    "LineageGraph",
    "LocalStorageBackend",
    "MLReproOptunaCallback",
    "MetricEntry",
    "MetricLogger",
    "PluginRegistry",
    "PrivacyConfig",
    "ReproConfig",
    "RerunEngine",
    "S3StorageBackend",
    "SeedRecord",
    "StorageBackend",
    "WorkspaceConfig",
    "WorkspaceManager",
    "advanced_fingerprint_dataset",
    "analyze_data_quality",
    "analyze_dependency_impact",
    "benchmark_performance",
    "capture_distributed_config",
    "capture_environment",
    "capture_git_extended",
    "capture_git_info",
    "capture_gpu_config",
    "capture_precision_config",
    "capture_rng_states",
    "capture_seed_state",
    "check_reproducibility_alerts",
    "compare_against_baseline",
    "compare_dataset_versions",
    "compare_experiments",
    "compute_feature_importance",
    "compute_reproducibility_score",
    "create_experiment_git_tag",
    "create_keras_callback",
    "create_server",
    "create_storage_backend",
    "decrypt_bytes",
    "decrypt_file",
    "default_dataset_registry",
    "default_registry",
    "detect_data_leakage",
    "detect_dataset_drift",
    "detect_secrets_in_text",
    "encrypt_bytes",
    "encrypt_file",
    "evaluate_fairness",
    "export_experiment_bundle",
    "export_to_tracker",
    "extract_hyperparameters",
    "fingerprint_dataset",
    "fingerprint_model_architecture",
    "format_comparison_markdown",
    "generate_conda_env_yaml",
    "generate_dataset_card",
    "generate_docker_compose",
    "generate_dockerfile",
    "generate_github_actions_workflow",
    "generate_gitlab_ci_config",
    "generate_jenkinsfile",
    "generate_model_card",
    "generate_paper_methodology",
    "generate_venv_scripts",
    "import_experiment_bundle",
    "import_from_tracker",
    "inspect_model_metadata",
    "log_explanation_artifact",
    "log_hyperopt_trials",
    "log_optuna_study",
    "log_ray_tune_results",
    "log_sklearn_search",
    "record_checkpoint",
    "redact_value",
    "register_plugin",
    "render_dashboard_html",
    "render_html_report",
    "render_markdown_report",
    "reproducible",
    "resolve_framework_adapter",
    "restore_rng_states",
    "restore_training_state",
    "run_ci_checks",
    "run_repeated_experiment",
    "sanitize_record_dict",
    "save_checkpoint",
    "save_training_state",
    "serve_dashboard",
    "set_global_seed",
    "summarize_metric_samples",
    "test_inference_reproducibility",
    "track_experiment",
    "validate_paper_reproducibility",
    "write_cicd_template",
    "write_environment_bundle",
    "write_reports",
]
