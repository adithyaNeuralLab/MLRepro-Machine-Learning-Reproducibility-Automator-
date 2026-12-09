"""Repeated-run statistical analysis, baseline comparison, benchmarking, inference testing, and ablation studies."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from .frameworks import resolve_framework_adapter
from .models import ExperimentRecord, to_json_safe
from .tracker import ExperimentTracker

# Two-tailed 95% Student-t critical values by degrees of freedom (df=1..30)
_T95_TABLE = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042,
}


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return 1.96
    if df in _T95_TABLE:
        return _T95_TABLE[df]
    if df < 30:
        keys = sorted(_T95_TABLE.keys())
        for k in keys:
            if k >= df:
                return _T95_TABLE[k]
    return 1.96


def _normal_two_tailed_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def summarize_metric_samples(
    values: Sequence[float],
    baseline_value: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute mean, std, variance, 95% CI, and optional significance vs a baseline value."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / max(1, n - 1) if n > 1 else 0.0
    std = math.sqrt(var)
    se = std / math.sqrt(n) if n > 0 else 0.0
    t_crit = _t_critical_95(n - 1)
    ci_half = t_crit * se

    summary: Dict[str, Any] = {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "variance": round(var, 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "ci_95_lower": round(mean - ci_half, 6),
        "ci_95_upper": round(mean + ci_half, 6),
    }
    if baseline_value is not None and se > 0:
        t_stat = (mean - baseline_value) / se
        p_val = _normal_two_tailed_p(t_stat)
        summary["baseline_value"] = baseline_value
        summary["delta_vs_baseline"] = round(mean - baseline_value, 6)
        summary["t_statistic"] = round(t_stat, 4)
        summary["approx_p_value"] = round(p_val, 6)
        summary["statistically_significant_0_05"] = p_val < 0.05
    return summary


def run_repeated_experiment(
    train_fn: Callable[..., Dict[str, Any]],
    seeds: Sequence[int] = (42, 43, 44),
    name: str = "repeated_experiment",
    output_dir: Union[Path, str] = "mlrepro_runs",
    hyperparameters: Optional[Dict[str, Any]] = None,
    baseline_metrics: Optional[Dict[str, float]] = None,
    monitor_hardware: bool = False,
) -> Dict[str, Any]:
    """Execute ``train_fn(seed=s, tracker=t)`` over multiple seeds and compute statistical summaries."""
    collected: Dict[str, List[float]] = {}
    run_dirs: List[str] = []

    for seed in seeds:
        tracker = ExperimentTracker(
            name=f"{name}_seed{seed}",
            output_dir=output_dir,
            seed=seed,
            hyperparameters=hyperparameters,
            tags=["repeated-run"],
            monitor_hardware=monitor_hardware,
        )
        with tracker:
            res = train_fn(seed=seed, tracker=tracker)
            if isinstance(res, dict):
                numeric = {
                    str(k): float(v)
                    for k, v in res.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if numeric:
                    tracker.log_eval_metrics(numeric)
                for k, v in numeric.items():
                    collected.setdefault(k, []).append(v)
        run_dirs.append(str(tracker.run_dir))

    stats: Dict[str, Any] = {}
    for metric_name, vals in collected.items():
        base_val = (baseline_metrics or {}).get(metric_name)
        stats[metric_name] = summarize_metric_samples(vals, baseline_value=base_val)

    return {
        "name": name,
        "seeds": list(seeds),
        "run_dirs": run_dirs,
        "metric_statistics": stats,
    }


def compare_against_baseline(
    manifest: Union[ExperimentRecord, Dict[str, Any], Path, str],
    baseline_metrics: Dict[str, float],
    higher_is_better: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """Evaluate an experiment's metrics against reference/baseline benchmark scores."""
    if isinstance(manifest, ExperimentRecord):
        data = manifest.to_dict()
    elif isinstance(manifest, (str, Path)):
        p = Path(manifest)
        if p.is_dir():
            p = p / "manifest.json"
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = to_json_safe(manifest)

    summary = data.get("metrics_summary") or {}
    # Allow matching either "eval/accuracy" or "accuracy"
    flat: Dict[str, float] = {}
    for full_k, info in summary.items():
        if isinstance(info, dict) and info.get("last") is not None:
            flat[full_k] = float(info["last"])
            short = full_k.split("/", 1)[-1]
            flat.setdefault(short, float(info["last"]))

    comparisons: Dict[str, Dict[str, Any]] = {}
    regressions: List[str] = []
    for metric, base_val in baseline_metrics.items():
        if metric not in flat:
            comparisons[metric] = {"status": "missing", "baseline": base_val}
            continue
        actual = flat[metric]
        delta = actual - base_val
        rel = (delta / abs(base_val)) * 100.0 if base_val != 0 else None
        hib = (higher_is_better or {}).get(metric, "loss" not in metric.lower() and "error" not in metric.lower())
        improved = delta >= 0 if hib else delta <= 0
        if not improved:
            regressions.append(metric)
        comparisons[metric] = {
            "actual": round(actual, 6),
            "baseline": round(base_val, 6),
            "delta": round(delta, 6),
            "relative_percent": round(rel, 3) if rel is not None else None,
            "higher_is_better": hib,
            "status": "improved_or_matched" if improved else "regressed",
        }

    return {
        "experiment_id": data.get("experiment_id"),
        "passed": len(regressions) == 0,
        "regressions": regressions,
        "comparisons": comparisons,
    }


def benchmark_performance(
    model: Any,
    X_sample: Any,
    tracker: Optional[ExperimentTracker] = None,
    warmup: int = 2,
    runs: int = 10,
    flops_per_sample: Optional[int] = None,
) -> Dict[str, Any]:
    """Benchmark inference latency (p50/p95/p99), throughput, resource metrics, and energy estimate."""
    adapter = resolve_framework_adapter(model)
    n_samples = len(X_sample) if hasattr(X_sample, "__len__") else 1

    for _ in range(max(0, warmup)):
        adapter.predict(model, X_sample)

    latencies_ms: List[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        adapter.predict(model, X_sample)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    sorted_lat = sorted(latencies_ms)
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    p50 = sorted_lat[int(0.50 * (len(sorted_lat) - 1))]
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))]
    p99 = sorted_lat[int(0.99 * (len(sorted_lat) - 1))]
    throughput = (n_samples / (mean_ms / 1000.0)) if mean_ms > 0 else None

    result: Dict[str, Any] = {
        "batch_size": n_samples,
        "runs": len(latencies_ms),
        "latency_mean_ms": round(mean_ms, 4),
        "latency_p50_ms": round(p50, 4),
        "latency_p95_ms": round(p95, 4),
        "latency_p99_ms": round(p99, 4),
        "throughput_samples_per_sec": round(throughput, 2) if throughput else None,
        "flops_per_sample": flops_per_sample,
    }

    if tracker is not None:
        hw = tracker.record.hardware
        if hw and hw.gpu_power_avg_w is not None and tracker.record.duration_seconds is not None:
            wh = hw.gpu_power_avg_w * (tracker.record.duration_seconds / 3600.0)
            result["estimated_gpu_energy_wh"] = round(wh, 6)
        result["training_duration_seconds"] = tracker.record.duration_seconds
        tracker.log_param("_benchmark", result)

    return result


def _flatten_numeric(obj: Any) -> List[float]:
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu().numpy()
    if hasattr(obj, "ravel"):
        return [float(x) for x in obj.ravel().tolist()]
    if isinstance(obj, (list, tuple)):
        out: List[float] = []
        for item in obj:
            out.extend(_flatten_numeric(item))
        return out
    return [float(obj)]


def test_inference_reproducibility(
    predictions_a: Any,
    predictions_b: Any,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> Dict[str, Any]:
    """Compare prediction outputs across runs/machines/precisions and report numerical deviations."""
    va = _flatten_numeric(predictions_a)
    vb = _flatten_numeric(predictions_b)
    if len(va) != len(vb):
        return {
            "compatible": False,
            "tolerance_passed": False,
            "reason": f"Length mismatch: {len(va)} != {len(vb)}",
        }
    if not va:
        return {"compatible": True, "tolerance_passed": True, "count": 0}

    diffs = [abs(a - b) for a, b in zip(va, vb)]
    sq_diffs = [(a - b) ** 2 for a, b in zip(va, vb)]
    violations = sum(1 for a, b in zip(va, vb) if abs(a - b) > (atol + rtol * abs(b)))

    na = math.sqrt(sum(a * a for a in va))
    nb = math.sqrt(sum(b * b for b in vb))
    cos_sim = (sum(a * b for a, b in zip(va, vb)) / (na * nb)) if (na > 0 and nb > 0) else 1.0

    return {
        "compatible": True,
        "count": len(va),
        "exact_bitwise_match": all(a == b for a, b in zip(va, vb)),
        "tolerance_passed": violations == 0,
        "tolerance_violations": violations,
        "atol": atol,
        "rtol": rtol,
        "max_abs_diff": round(max(diffs), 10),
        "mean_abs_diff": round(sum(diffs) / len(diffs), 10),
        "rmse": round(math.sqrt(sum(sq_diffs) / len(sq_diffs)), 10),
        "cosine_similarity": round(cos_sim, 8),
    }


class AblationStudy:
    """Runs and consolidates multi-variant ablation experiments against a baseline variant."""

    def __init__(
        self,
        name: str,
        train_fn: Callable[..., Dict[str, Any]],
        output_dir: Union[Path, str] = "mlrepro_runs",
        seed: int = 42,
    ) -> None:
        self.name = name
        self.train_fn = train_fn
        self.output_dir = Path(output_dir)
        self.seed = seed

    def run(
        self,
        variants: Dict[str, Dict[str, Any]],
        baseline_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute each ablation variant and generate a consolidated comparison summary."""
        if not variants:
            raise ValueError("At least one ablation variant must be provided")

        base_key = baseline_name or next(iter(variants.keys()))
        results: Dict[str, Dict[str, Any]] = {}

        for var_name, config in variants.items():
            tracker = ExperimentTracker(
                name=f"{self.name}_{var_name}",
                output_dir=self.output_dir,
                seed=self.seed,
                hyperparameters={"ablation_variant": var_name, **config},
                tags=["ablation", self.name, var_name],
                monitor_hardware=False,
            )
            with tracker:
                metrics = self.train_fn(config=config, tracker=tracker)
                numeric = {
                    str(k): float(v)
                    for k, v in (metrics or {}).items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if numeric:
                    tracker.log_eval_metrics(numeric)
            results[var_name] = {
                "experiment_id": tracker.experiment_id,
                "run_dir": str(tracker.run_dir),
                "config": to_json_safe(config),
                "metrics": numeric,
            }

        base_metrics = results[base_key]["metrics"]
        deltas: Dict[str, Dict[str, float]] = {}
        for var_name, info in results.items():
            deltas[var_name] = {
                k: round(info["metrics"][k] - base_metrics[k], 6)
                for k in base_metrics
                if k in info["metrics"]
            }

        study_dir = self.output_dir / f"ablation_{self.name}"
        study_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "study_name": self.name,
            "baseline_variant": base_key,
            "variants": results,
            "deltas_vs_baseline": deltas,
        }
        (study_dir / "ablation_summary.json").write_text(
            json.dumps(to_json_safe(summary), indent=2), encoding="utf-8"
        )

        md_lines = [f"# Ablation Study: `{self.name}` (Baseline: `{base_key}`)", ""]
        all_metrics = sorted({k for r in results.values() for k in r["metrics"]})
        if all_metrics:
            header = "| Variant | " + " | ".join(all_metrics) + " |"
            sep = "| --- | " + " | ".join("---" for _ in all_metrics) + " |"
            md_lines.extend([header, sep])
            for var_name, info in results.items():
                cells = []
                for m in all_metrics:
                    val = info["metrics"].get(m)
                    d = deltas[var_name].get(m)
                    if val is None:
                        cells.append("-")
                    elif var_name == base_key or d is None:
                        cells.append(f"{val:.4f}")
                    else:
                        cells.append(f"{val:.4f} ({d:+.4f})")
                md_lines.append(f"| `{var_name}` | " + " | ".join(cells) + " |")
        (study_dir / "ablation_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        summary["report_path"] = str(study_dir / "ablation_report.md")
        return summary
