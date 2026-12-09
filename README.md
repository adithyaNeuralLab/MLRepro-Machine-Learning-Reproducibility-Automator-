# MLRepro — Machine Learning Reproducibility Automator

`mlrepro` is a local-first, minimal-dependency Python package that automates end-to-end machine learning reproducibility: tracking datasets, seeds, hyperparameters, environments, GPUs, checkpoints, metrics, hardware utilization, lineage, drift/leakage checks, statistical analysis, and generating publication-ready reproducibility reports.

## Key Capabilities (v0.2.0)

### Core Experiment Tracking & Reporting
- **Automatic Metadata Capture:** Dataset versions & SHA-256 digests, random seeds & determinism flags, hyperparameters (`dict`, `argparse.Namespace`, dataclasses, Pydantic models, sklearn estimators), library versions & `requirements-frozen.txt`, Git state (commit, branch, dirty files, diff patches, experiment Git tags), GPU config, training duration, checkpoints, evaluation metrics, and background hardware utilization (CPU/RAM/RSS/GPU/VRAM/temp/power).
- **Rich Reports:** Generates `manifest.json`, `reproducibility_report.md`, self-contained `reproducibility_report.html` (with inline SVG sparklines), `requirements-frozen.txt`, and `lineage.json` for every run.

### Reproducibility & Environment Reconstruction
- **Automated Rerun Engine:** `RerunEngine` reconstructs and re-executes previous experiments from saved manifests (`mlrepro rerun <run_dir>`).
- **Docker, Conda & Virtualenv Reproduction:** Automatically generates `Dockerfile`, `docker-compose.yml`, `environment.yml`, `recreate_venv.sh`, and `recreate_venv.ps1` (`mlrepro repro-env <run_dir>`).
- **Experiment Versioning & Lineage:** `LineageGraph` tracks datasets, preprocessing pipelines, code commits, configs, checkpoints, and evaluation artifacts.
- **Reproducibility Scoring & Alerts:** `compute_reproducibility_score` (0–100 weighted grade `A`–`F`), `check_reproducibility_alerts` (missing/changed datasets, corrupted checkpoints, dependency drift), and `analyze_dependency_impact`.

### Data Quality, Drift & Leakage Protection
- **Advanced Dataset Fingerprinting:** Column-level SHA-256 hashes, deterministic row sampling hashes, feature statistics, distribution signatures, and similarity comparison (`compare_dataset_versions`).
- **Dataset Drift & Quality Monitoring:** Missingness, IQR/Z-score outliers, duplicate rows, class imbalance/entropy, PSI (quantile-binned) & Kolmogorov-Smirnov drift detection.
- **Automatic Data Leakage Detection:** Train/test row overlap, cross-split duplicates, target leakage correlation check, temporal leakage, and pre-split global standardization detection.
- **Benchmark Dataset Registry:** Built-in UCI/sklearn benchmark registry with license, citation, checksum verification, and standardized splits.

### Frameworks, Distributed, Precision & External Trackers
- **Framework Adapters:** PyTorch, PyTorch Lightning, FastAI, Hugging Face Transformers, JAX, XGBoost, LightGBM, CatBoost, ONNX, Keras/TensorFlow, and Scikit-learn.
- **Model Architecture Fingerprinting:** Layer configs, parameter counts, activations, optimizer/loss/scheduler configs, and FLOPs estimation (`fingerprint_model_architecture`).
- **Distributed & Mixed-Precision Tracking:** Multi-GPU/multi-node, DDP/FSDP/DeepSpeed/Horovod settings (`capture_distributed_config`) and FP16/BF16/FP32/TF32/GradScaler/quantization tracking (`capture_precision_config`).
- **External Tracker Interchange:** Export/import adapters for MLflow, Weights & Biases, TensorBoard, Neptune, ClearML, and Aim.

### Evaluation, Statistics, Interpretability & Governance
- **Statistical & Ablation Analysis:** `run_repeated_experiment` (mean, std, variance, 95% CI, p-value), `compare_against_baseline`, `benchmark_performance` (latency p50/p95/p99, throughput, energy), `test_inference_reproducibility`, and `AblationStudy`.
- **HPO Integrations:** Optuna (`MLReproOptunaCallback`, `log_optuna_study`), Scikit-learn `GridSearchCV`/`RandomizedSearchCV`, Ray Tune, and Hyperopt.
- **Explainability & Fairness:** Native & permutation feature importance, SHAP/LIME/Captum/Grad-CAM artifact logging, subgroup metrics, Demographic Parity, and Equalized Odds monitoring.
- **Artifacts, Cards & Paper Validation:** `ArtifactManager` (confusion matrices, ROC/PR curves, classification reports, prediction samples), automated Model Cards, Dataset Cards, paper methodology sections, and `validate_paper_reproducibility`.
- **Checkpointing & Recovery:** `CheckpointManager` (rotation, retention policies, SHA-256 integrity checks) and `save_training_state`/`restore_training_state` (weights, optimizer, scheduler, scaler, RNG states, dataloader position).
- **Cloud Storage, Collaboration, CI/CD, Plugins, Privacy & Web UI:** `S3StorageBackend`, `GCSStorageBackend`, `AzureBlobStorageBackend`, `LocalStorageBackend`, `WorkspaceManager` (search, tagging, RBAC, portable `.mlrepro.zip` bundles), GitHub Actions / GitLab CI / Jenkins generators & policy checks, `PluginRegistry`, secret redaction & authenticated artifact encryption, and `mlrepro serve` lightweight REST API + Web Dashboard.

## Installation

```bash
pip install -e .
# With optional system, GPU, and YAML telemetry extras:
pip install -e ".[full]"
```

## Quick Start

```python
from mlrepro import ExperimentTracker, ArtifactManager, compute_reproducibility_score

with ExperimentTracker(
    name="baseline_experiment",
    seed=42,
    hyperparameters={"lr": 0.001, "epochs": 10},
    tags=["baseline"],
) as tracker:
    tracker.log_metrics({"loss": 0.25, "acc": 0.91}, epoch=1, split="train")
    tracker.log_eval_metrics({"accuracy": 0.94}, epoch=10)

print(compute_reproducibility_score(tracker.run_dir))
```

## CLI Commands

```bash
mlrepro env                                        # Inspect Python, libraries, Git, and GPUs
mlrepro run --name exp1 --seed 42 -- python train.py
mlrepro list                                       # List recorded experiments
mlrepro show <run_dir>                             # Print Markdown reproducibility report
mlrepro score <run_dir>                            # Compute 0-100 reproducibility score
mlrepro alerts <run_dir>                           # Check dataset/checkpoint/dependency health
mlrepro repro-env <run_dir>                        # Generate Dockerfile, Conda YAML, venv scripts
mlrepro rerun <run_dir>                            # Re-execute experiment from manifest
mlrepro compare <run_a> <run_b>                    # Diff two experiment runs
mlrepro bundle export <run_dir>                    # Export portable .mlrepro.zip bundle
mlrepro search --query baseline --status completed # Search workspace runs
mlrepro ci-init github                             # Generate CI reproducibility workflow
mlrepro ci-check --dir mlrepro_runs --min-score 70 # Enforce CI reproducibility policy
mlrepro serve --dir mlrepro_runs --port 8765       # Launch web dashboard and REST API
```

## Open-Source Dataset Validation Results

Validated via `examples/validate_open_source.py` and `tests/test_open_source_validation.py` on UCI/scikit-learn open-source datasets:
- **UCI Breast Cancer Wisconsin (569 samples, 30 features):** Random Forest achieved `accuracy = 0.9561`, `f1 = 0.9655`, `roc_auc = 0.9950`; `RerunEngine` reproduced exact `0.0` metric delta; `detect_data_leakage` verified clean splits (`leakage_detected=False`) and caught deliberately injected pre-split global standardization (`leakage_detected=True`); Optuna & `GridSearchCV` trials logged accurately.
- **UCI Wine (178 samples, 13 features, 3 classes):** Deterministic PyTorch MLP runs with `seed=123` achieved exact bitwise prediction parity (`exact_bitwise_match=True`) via `test_inference_reproducibility`.

## GitHub Repository Metadata

- **Suggested Description:** `Automated ML reproducibility engine: dataset versioning, drift/leakage checks, seed & environment capture, Docker/Conda export, scoring, rerun verification, and experiment dashboard.`
- **Suggested Topics:** `machine-learning`, `reproducibility`, `mlops`, `experiment-tracking`, `data-drift`, `data-leakage`, `pytorch`, `scikit-learn`, `python`
- **Publish Local Branches & Tags to GitHub:**
  ```bash
  git remote add origin https://github.com/adithyaNeuralLab/MLRepro-Machine-Learning-Reproducibility-Automator-.git
  git push -u origin main
  git push origin --all
  git push origin --tags
  ```
