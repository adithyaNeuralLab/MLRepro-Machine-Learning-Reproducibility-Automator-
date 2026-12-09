"""Automated Model Cards, Dataset Cards, publication-ready paper methodology, and paper validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .models import ExperimentRecord, to_json_safe

ManifestLike = Union[ExperimentRecord, Dict[str, Any], Path, str]


def _load(manifest: ManifestLike) -> Dict[str, Any]:
    if isinstance(manifest, ExperimentRecord):
        return manifest.to_dict()
    if isinstance(manifest, (str, Path)):
        p = Path(manifest)
        if p.is_dir():
            p = p / "manifest.json"
        return json.loads(p.read_text(encoding="utf-8"))
    return to_json_safe(manifest)


def generate_dataset_card(
    dataset_record_or_spec: Dict[str, Any],
    intended_use: str = "Machine learning model training and evaluation.",
    limitations: str = "Verify domain shift and subgroup representation before production deployment.",
    ethical_considerations: str = "Review dataset provenance, consent, and sensitive attributes.",
) -> str:
    """Generate a standardized Markdown Dataset Card."""
    d = to_json_safe(dataset_record_or_spec)
    lines = [
        f"# Dataset Card: {d.get('name', 'dataset')}",
        "",
        "## Dataset Summary",
        f"- **Version:** `{d.get('version', '-')}`",
        f"- **Task / Split:** `{d.get('task') or d.get('split') or '-'}`",
        f"- **License:** {d.get('license', 'See source repository')}",
        f"- **Source:** `{d.get('source') or d.get('source_url') or '-'}`",
        f"- **SHA-256 Digest:** `{d.get('digest') or d.get('expected_sha256') or '-'}`",
        f"- **Samples / Shape:** {d.get('num_samples', '-')} / {d.get('shape', '-')}",
        "",
        "## Description",
        d.get("description") or "Tracked dataset recorded automatically by MLRepro.",
        "",
        "## Intended Use",
        intended_use,
        "",
        "## Limitations & Bias",
        limitations,
        "",
        "## Ethical Considerations",
        ethical_considerations,
        "",
    ]
    if d.get("citation"):
        lines.extend(["## Citation", f"```text\n{d['citation']}\n```", ""])
    return "\n".join(lines)


def generate_model_card(
    manifest: ManifestLike,
    intended_use: str = "Research and benchmark evaluation.",
    limitations: str = "Evaluated only on the recorded splits; validate on out-of-distribution inputs.",
    ethical_considerations: str = "Monitor subgroup fairness metrics and avoid deployment without domain validation.",
) -> str:
    """Generate a standardized Markdown Model Card from an experiment manifest."""
    data = _load(manifest)
    hparams = data.get("hyperparameters") or {}
    model_info = hparams.get("_model_info") or {}
    metrics = data.get("metrics_summary") or {}
    datasets = data.get("datasets") or []

    lines = [
        f"# Model Card: {data.get('name', 'model')}",
        "",
        "## Model Details",
        f"- **Experiment ID:** `{data.get('experiment_id')}`",
        f"- **Framework:** `{model_info.get('framework', 'auto-detected')}`",
        f"- **Model Class:** `{model_info.get('model_class', '-')}`",
        f"- **Parameters:** {model_info.get('total_parameters', '-')} total / {model_info.get('trainable_parameters', '-')} trainable",
        f"- **Random Seed:** `{((data.get('seeds') or {}).get('master_seed'))}`",
        "",
        "## Intended Use",
        intended_use,
        "",
        "## Training Data",
    ]
    if datasets:
        for ds in datasets:
            lines.append(f"- `{ds.get('name')}` (version `{ds.get('version')}`, split `{ds.get('split') or '-'}`)")
    else:
        lines.append("- No dataset records attached.")

    lines.extend(["", "## Evaluation Results", "", "| Metric | Last | Min | Max |", "| --- | --- | --- | --- |"])
    if metrics:
        for k in sorted(metrics.keys()):
            m = metrics[k]
            lines.append(f"| `{k}` | {m.get('last'):.4f} | {m.get('min'):.4f} | {m.get('max'):.4f} |")
    else:
        lines.append("| - | - | - | - |")

    lines.extend(
        [
            "",
            "## Limitations",
            limitations,
            "",
            "## Ethical Considerations",
            ethical_considerations,
            "",
        ]
    )
    return "\n".join(lines)


def generate_paper_methodology(manifest: ManifestLike) -> str:
    """Generate publication-ready methodology, hardware, hyperparameter, and results sections."""
    data = _load(manifest)
    env = data.get("environment") or {}
    gpu = data.get("gpu_config") or {}
    seeds = data.get("seeds") or {}
    hparams = {k: v for k, v in (data.get("hyperparameters") or {}).items() if not str(k).startswith("_")}
    metrics = data.get("metrics_summary") or {}
    datasets = data.get("datasets") or []

    gpu_desc = (
        ", ".join(f"{d.get('name')} ({d.get('total_memory_mb')} MB)" for d in (gpu.get("devices") or []))
        if gpu.get("devices")
        else "CPU-only execution"
    )
    ds_desc = (
        ", ".join(f"{d.get('name')} (`{d.get('version')}`)" for d in datasets)
        if datasets
        else "the configured dataset"
    )

    lines = [
        f"# Experimental Setup & Methodology: {data.get('name')}",
        "",
        "## Methodology",
        (
            f"All experiments were tracked using MLRepro (`{data.get('experiment_id')}`). "
            f"Models were trained and evaluated on {ds_desc} using Python {env.get('python_version')} "
            f"on `{env.get('platform')}` ({env.get('cpu_count_logical')} logical CPU cores, "
            f"{env.get('total_ram_gb')} GB RAM; accelerator: {gpu_desc}). "
            f"Deterministic execution was configured with global seed `{seeds.get('master_seed')}` "
            f"(`deterministic_mode={seeds.get('deterministic_mode')}`). "
            f"Total training runtime was `{data.get('duration_seconds')}s`."
        ),
        "",
        "## Hyperparameter Configuration",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
    ]
    for k in sorted(hparams.keys()):
        lines.append(f"| `{k}` | `{hparams[k]}` |")

    lines.extend(
        [
            "",
            "## Quantitative Results",
            "",
            "| Metric | Value |",
            "| --- | --- |",
        ]
    )
    for k in sorted(metrics.keys()):
        lines.append(f"| `{k}` | {metrics[k].get('last'):.4f} |")

    lines.append("")
    return "\n".join(lines)


def validate_paper_reproducibility(
    reported_claims: Dict[str, Any],
    reproduced_manifest: ManifestLike,
    metric_tolerance: float = 0.02,
) -> Dict[str, Any]:
    """Compare published paper metrics, hyperparameters, and datasets against a reproduced manifest."""
    data = _load(reproduced_manifest)
    summary = data.get("metrics_summary") or {}
    actual_metrics: Dict[str, float] = {}
    for full_k, info in summary.items():
        if isinstance(info, dict) and info.get("last") is not None:
            actual_metrics[full_k] = float(info["last"])
            actual_metrics.setdefault(full_k.split("/", 1)[-1], float(info["last"]))

    metric_checks: Dict[str, Dict[str, Any]] = {}
    discrepancies: List[str] = []

    for m_name, claimed_val in (reported_claims.get("metrics") or {}).items():
        if m_name not in actual_metrics:
            metric_checks[m_name] = {"status": "missing", "claimed": claimed_val}
            discrepancies.append(f"Metric '{m_name}' missing in reproduced run.")
            continue
        actual_val = actual_metrics[m_name]
        diff = abs(actual_val - float(claimed_val))
        within_tol = diff <= metric_tolerance
        metric_checks[m_name] = {
            "claimed": float(claimed_val),
            "reproduced": round(actual_val, 6),
            "abs_diff": round(diff, 6),
            "tolerance": metric_tolerance,
            "matched": within_tol,
        }
        if not within_tol:
            discrepancies.append(
                f"Metric '{m_name}' differs beyond tolerance ({diff:.4f} > {metric_tolerance}): "
                f"claimed={claimed_val}, reproduced={actual_val:.4f}"
            )

    hp_actual = data.get("hyperparameters") or {}
    hp_mismatches: Dict[str, Any] = {}
    for k, claimed_hp in (reported_claims.get("hyperparameters") or {}).items():
        if hp_actual.get(k) != claimed_hp:
            hp_mismatches[k] = {"claimed": claimed_hp, "reproduced": hp_actual.get(k)}
            discrepancies.append(f"Hyperparameter '{k}' mismatch: claimed={claimed_hp}, reproduced={hp_actual.get(k)}")

    ds_actual = {d.get("name"): d for d in (data.get("datasets") or [])}
    missing_datasets: List[str] = []
    for ds_name in reported_claims.get("datasets") or []:
        if ds_name not in ds_actual:
            missing_datasets.append(ds_name)
            discrepancies.append(f"Claimed dataset '{ds_name}' not found in reproduced manifest.")

    return {
        "reproduced_successfully": len(discrepancies) == 0,
        "metric_tolerance": metric_tolerance,
        "metric_checks": metric_checks,
        "hyperparameter_mismatches": hp_mismatches,
        "missing_datasets": missing_datasets,
        "discrepancies": discrepancies,
    }
