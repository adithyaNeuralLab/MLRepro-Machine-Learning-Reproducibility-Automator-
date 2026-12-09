"""Reproducibility scoring, dependency impact analysis, and reproducibility alerts."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .datasets import hash_file_sha256
from .models import ExperimentRecord, to_json_safe
from .reports import compare_experiments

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


def compute_reproducibility_score(manifest: ManifestLike) -> Dict[str, Any]:
    """Calculate a 0-100 reproducibility score across 7 weighted pillars."""
    data = _load(manifest)
    env = data.get("environment") or {}
    git = env.get("git") or {}
    seeds = data.get("seeds") or {}
    datasets = data.get("datasets") or []
    checkpoints = data.get("checkpoints") or []
    hparams = data.get("hyperparameters") or {}
    pkgs = env.get("installed_packages") or {}

    recommendations: List[str] = []

    # 1. Environment completeness (15 pts)
    env_score = 0.0
    if env.get("python_version"):
        env_score += 5.0
    if env.get("platform"):
        env_score += 5.0
    if env.get("command"):
        env_score += 5.0
    if env_score < 15.0:
        recommendations.append("Capture complete Python, OS, and CLI command metadata.")

    # 2. Dependency pinning (15 pts)
    dep_score = 15.0 if len(pkgs) >= 1 else 0.0
    if dep_score == 0.0:
        recommendations.append("Enable full installed package capture for dependency pinning.")

    # 3. Dataset availability & checksums (20 pts)
    ds_score = 0.0
    if datasets:
        hashed = sum(1 for d in datasets if d.get("digest"))
        ds_score = 20.0 * (hashed / len(datasets))
    else:
        recommendations.append("Record dataset versions/checksums via tracker.log_dataset().")

    # 4. Seed & determinism configuration (15 pts)
    seed_score = 0.0
    if seeds.get("master_seed") is not None:
        seed_score += 10.0
        if seeds.get("deterministic_mode"):
            seed_score += 5.0
        else:
            recommendations.append("Enable deterministic_mode=True for strict bitwise reproducibility.")
    else:
        recommendations.append("Set and record a global random seed (seed=...).")

    # 5. Code & Git availability (15 pts)
    code_score = 0.0
    if git.get("is_git_repo") and git.get("commit"):
        code_score += 10.0
        if git.get("is_dirty") is False:
            code_score += 5.0
        else:
            recommendations.append("Commit local changes before running experiments (dirty Git tree).")
    else:
        recommendations.append("Track experiments inside a committed Git repository.")

    # 6. Checkpoint integrity (10 pts)
    ckpt_score = 0.0
    if checkpoints:
        valid_hashes = sum(1 for c in checkpoints if c.get("digest"))
        ckpt_score = 10.0 * (valid_hashes / len(checkpoints))
    else:
        recommendations.append("Save or register model checkpoints with SHA-256 verification.")

    # 7. Experimental metadata (hyperparameters + metrics + duration) (10 pts)
    meta_score = 0.0
    if hparams:
        meta_score += 4.0
    if data.get("metrics_summary"):
        meta_score += 3.0
    if data.get("duration_seconds") is not None:
        meta_score += 3.0
    if meta_score < 10.0:
        recommendations.append("Log hyperparameters and evaluation metrics for complete experiment records.")

    total = round(
        env_score + dep_score + ds_score + seed_score + code_score + ckpt_score + meta_score,
        2,
    )
    grade = (
        "A" if total >= 90 else
        "B" if total >= 80 else
        "C" if total >= 70 else
        "D" if total >= 60 else
        "F"
    )

    return {
        "score": total,
        "max_score": 100.0,
        "grade": grade,
        "breakdown": {
            "environment_completeness": round(env_score, 2),
            "dependency_pinning": round(dep_score, 2),
            "dataset_availability": round(ds_score, 2),
            "seed_configuration": round(seed_score, 2),
            "code_availability": round(code_score, 2),
            "checkpoint_integrity": round(ckpt_score, 2),
            "experimental_metadata": round(meta_score, 2),
        },
        "recommendations": recommendations,
    }


def analyze_dependency_impact(run_a: ManifestLike, run_b: ManifestLike) -> Dict[str, Any]:
    """Identify which code, dependency, config, seed, or dataset changes correlate with metric shifts."""
    a = _load(run_a)
    b = _load(run_b)
    diff = compare_experiments(a, b)

    pkgs_a = (a.get("environment") or {}).get("installed_packages") or {}
    pkgs_b = (b.get("environment") or {}).get("installed_packages") or {}
    all_pkg_diff: Dict[str, Tuple[Any, Any]] = {}
    for k in sorted(set(pkgs_a.keys()) | set(pkgs_b.keys())):
        if pkgs_a.get(k) != pkgs_b.get(k):
            all_pkg_diff[k] = (pkgs_a.get(k, "<missing>"), pkgs_b.get(k, "<missing>"))

    likely_causes: List[Dict[str, Any]] = []
    if diff["dataset_diff"]:
        likely_causes.append({
            "category": "dataset",
            "impact_weight": 0.95,
            "details": diff["dataset_diff"],
        })
    if diff["hyperparameter_diff"]:
        likely_causes.append({
            "category": "hyperparameters",
            "impact_weight": 0.85,
            "details": diff["hyperparameter_diff"],
        })
    if diff["git_diff"]:
        likely_causes.append({
            "category": "code",
            "impact_weight": 0.80,
            "details": diff["git_diff"],
        })
    if diff["library_diff"] or all_pkg_diff:
        likely_causes.append({
            "category": "dependencies",
            "impact_weight": 0.70,
            "details": diff["library_diff"] or all_pkg_diff,
        })
    if diff["seed_diff"]:
        likely_causes.append({
            "category": "random_seed",
            "impact_weight": 0.50,
            "details": diff["seed_diff"],
        })

    likely_causes.sort(key=lambda x: x["impact_weight"], reverse=True)
    return {
        "run_a": diff["run_a"],
        "run_b": diff["run_b"],
        "metric_variations": diff["metric_diff"],
        "package_version_changes": all_pkg_diff,
        "likely_causes": likely_causes,
    }


def check_reproducibility_alerts(manifest: ManifestLike) -> Dict[str, Any]:
    """Audit a previous experiment against current filesystem, Git, and Python environment."""
    data = _load(manifest)
    alerts: List[Dict[str, str]] = []

    # 1. Check dataset availability & checksums
    for ds in data.get("datasets") or []:
        src = ds.get("source")
        if src and not str(src).startswith(("in-memory:", "hf://", "http://", "https://", "hashed:")):
            p = Path(src)
            if not p.exists():
                alerts.append({
                    "severity": "critical",
                    "category": "dataset_missing",
                    "message": f"Dataset '{ds.get('name')}' path no longer exists: {src}",
                })
            elif p.is_file() and ds.get("digest"):
                actual = hash_file_sha256(p)
                if actual != ds.get("digest"):
                    alerts.append({
                        "severity": "critical",
                        "category": "dataset_changed",
                        "message": f"Dataset '{ds.get('name')}' SHA-256 changed since recording.",
                    })

    # 2. Check checkpoint integrity
    for ckpt in data.get("checkpoints") or []:
        cpath = Path(str(ckpt.get("path", "")))
        if not cpath.exists():
            alerts.append({
                "severity": "warning",
                "category": "checkpoint_missing",
                "message": f"Checkpoint missing: {cpath}",
            })
        elif cpath.is_file() and ckpt.get("digest"):
            actual = hash_file_sha256(cpath)
            if actual != ckpt.get("digest"):
                alerts.append({
                    "severity": "critical",
                    "category": "checkpoint_corrupted",
                    "message": f"Checkpoint SHA-256 mismatch (corrupted or overwritten): {cpath}",
                })

    # 3. Check key dependency availability / version drift
    env = data.get("environment") or {}
    key_libs = env.get("key_libraries") or {}
    for pkg, expected_ver in key_libs.items():
        if expected_ver is None:
            continue
        try:
            current_ver = importlib_metadata.version(pkg)
            if current_ver != expected_ver:
                alerts.append({
                    "severity": "warning",
                    "category": "dependency_drift",
                    "message": f"Package '{pkg}' version changed: recorded={expected_ver}, current={current_ver}",
                })
        except importlib_metadata.PackageNotFoundError:
            alerts.append({
                "severity": "critical",
                "category": "dependency_unavailable",
                "message": f"Package '{pkg}=={expected_ver}' is no longer installed.",
            })

    # 4. Check Git commit accessibility
    git = env.get("git") or {}
    if git.get("is_git_repo") and git.get("commit"):
        cwd = env.get("working_directory") or "."
        if Path(cwd).exists():
            try:
                proc = subprocess.run(
                    ["git", "cat-file", "-t", str(git["commit"])],
                    cwd=str(cwd),
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if proc.returncode != 0:
                    alerts.append({
                        "severity": "warning",
                        "category": "git_commit_unavailable",
                        "message": f"Git commit {git['commit']} is not reachable in {cwd}.",
                    })
            except Exception:
                pass

    return {
        "reproducible_healthy": len([a for a in alerts if a["severity"] == "critical"]) == 0,
        "alert_count": len(alerts),
        "alerts": alerts,
    }
