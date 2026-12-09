"""Reproducibility report generation (JSON, Markdown, HTML) and run comparison."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .models import ExperimentRecord, to_json_safe

ManifestLike = Union[ExperimentRecord, Dict[str, Any], Path, str]


def _as_dict(record: ManifestLike) -> Dict[str, Any]:
    if isinstance(record, ExperimentRecord):
        return record.to_dict()
    if isinstance(record, (str, Path)):
        path = Path(record)
        if path.is_dir():
            path = path / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))
    if isinstance(record, dict):
        return to_json_safe(record)
    raise TypeError(f"Unsupported manifest type: {type(record).__name__}")


def _fmt_bytes(num_bytes: Optional[int]) -> str:
    if num_bytes is None:
        return "-"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.3f}s"
    mins, rem = divmod(seconds, 60)
    if mins < 60:
        return f"{int(mins)}m {rem:.2f}s"
    hours, mins = divmod(mins, 60)
    return f"{int(hours)}h {int(mins)}m {rem:.1f}s"


def _fmt_val(val: Any, suffix: str = "") -> str:
    if val is None or val == "":
        return "-"
    return f"{val}{suffix}"


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown_report(manifest: ManifestLike) -> str:
    """Render a comprehensive human-readable Markdown reproducibility report."""
    data = _as_dict(manifest)
    env = data.get("environment") or {}
    git = env.get("git") or {}
    seeds = data.get("seeds") or {}
    gpu = data.get("gpu_config") or {}
    hw = data.get("hardware") or {}
    datasets = data.get("datasets") or []
    hparams = data.get("hyperparameters") or {}
    checkpoints = data.get("checkpoints") or []
    metrics_summary = data.get("metrics_summary") or {}
    error = data.get("error")

    lines: List[str] = []
    lines.append(f"# MLRepro Reproducibility Report: `{data.get('name', 'experiment')}`")
    lines.append("")
    if data.get("description"):
        lines.append(f"> {data['description']}")
        lines.append("")

    # 1. Overview
    lines.append("## 1. Experiment Overview")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Experiment ID | `{_fmt_val(data.get('experiment_id'))}` |")
    lines.append(f"| Status | `{_fmt_val(data.get('status'))}` |")
    lines.append(f"| Started (UTC) | `{_fmt_val(data.get('started_at'))}` |")
    lines.append(f"| Ended (UTC) | `{_fmt_val(data.get('ended_at'))}` |")
    lines.append(f"| Training Duration | `{_fmt_duration(data.get('duration_seconds'))}` |")
    repro_score = data.get("_reproducibility_score")
    if isinstance(repro_score, dict):
        lines.append(
            f"| Reproducibility Score | `{repro_score.get('score')}/100` (Grade `{repro_score.get('grade')}`) |"
        )
    lines.append(f"| Tags | `{', '.join(data.get('tags') or []) or '-'}` |")
    if git.get("is_git_repo"):
        dirty_label = "DIRTY" if git.get("is_dirty") else "clean"
        lines.append(
            f"| Git Commit | `{_fmt_val(git.get('commit'))}` (`{_fmt_val(git.get('branch'))}`, {dirty_label}) |"
        )
    else:
        lines.append("| Git Commit | Not a Git repository |")
    lines.append("")

    if error:
        lines.append(f"**Run Error:** `{error.get('type')}`: {error.get('message')}")
        lines.append("")

    # 2. Dataset Versions
    lines.append("## 2. Dataset Versions")
    lines.append("")
    if datasets:
        lines.append("| Name | Version | Split | Samples / Files | Size | Digest (SHA-256) | Source |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for ds in datasets:
            samples_files = []
            if ds.get("num_samples") is not None:
                samples_files.append(f"{ds['num_samples']} samples")
            if ds.get("num_files") is not None:
                samples_files.append(f"{ds['num_files']} files")
            if ds.get("shape"):
                samples_files.append(f"shape={ds['shape']}")
            sf_str = ", ".join(samples_files) if samples_files else "-"
            digest = str(ds.get("digest") or "")
            short_digest = f"`{digest[:16]}...`" if len(digest) > 16 else f"`{digest}`"
            lines.append(
                f"| {_md_escape(ds.get('name'))} | `{_md_escape(ds.get('version'))}` | "
                f"{_md_escape(_fmt_val(ds.get('split')))} | {_md_escape(sf_str)} | "
                f"{_fmt_bytes(ds.get('total_bytes'))} | {short_digest} | `{_md_escape(ds.get('source'))}` |"
            )
    else:
        lines.append("_No datasets recorded._")
    lines.append("")

    # 3. Random Seeds & Determinism
    lines.append("## 3. Random Seeds & Determinism")
    lines.append("")
    lines.append("| Setting | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Master Seed | `{_fmt_val(seeds.get('master_seed'))}` |")
    lines.append(f"| `PYTHONHASHSEED` | `{_fmt_val(seeds.get('python_hash_seed'))}` |")
    lines.append(f"| Python `random` Seeded | `{seeds.get('python_random_seeded')}` |")
    lines.append(f"| NumPy Seeded | `{seeds.get('numpy_seeded')}` |")
    lines.append(f"| PyTorch CPU / CUDA Seeded | `{seeds.get('torch_seeded')}` / `{seeds.get('torch_cuda_seeded')}` |")
    lines.append(f"| TensorFlow Seeded | `{seeds.get('tensorflow_seeded')}` |")
    lines.append(f"| Deterministic Mode | `{seeds.get('deterministic_mode')}` |")
    lines.append(f"| cuDNN Deterministic / Benchmark | `{_fmt_val(seeds.get('cudnn_deterministic'))}` / `{_fmt_val(seeds.get('cudnn_benchmark'))}` |")
    lines.append("")

    # 4. Hyperparameters
    lines.append("## 4. Hyperparameters")
    lines.append("")
    if hparams:
        lines.append("| Hyperparameter | Value |")
        lines.append("| --- | --- |")
        for key in sorted(hparams.keys()):
            val = hparams[key]
            val_str = json.dumps(val) if isinstance(val, (dict, list)) else str(val)
            lines.append(f"| `{_md_escape(key)}` | `{_md_escape(val_str)}` |")
    else:
        lines.append("_No hyperparameters recorded._")
    lines.append("")

    # 5. Environment & Library Versions
    lines.append("## 5. Environment & Library Versions")
    lines.append("")
    lines.append(f"- **Python:** `{_fmt_val(env.get('python_version'))}` (`{_fmt_val(env.get('python_executable'))}`)")
    lines.append(f"- **Platform:** `{_fmt_val(env.get('platform'))}` (`{_fmt_val(env.get('machine'))}`)")
    lines.append(
        f"- **CPU / RAM:** `{_fmt_val(env.get('cpu_count_logical'))}` logical cores "
        f"(`{_fmt_val(env.get('cpu_count_physical'))}` physical) | `{_fmt_val(env.get('total_ram_gb'), ' GB')}` RAM"
    )
    lines.append(f"- **Working Directory:** `{_fmt_val(env.get('working_directory'))}`")
    if env.get("command"):
        lines.append(f"- **Command:** `{' '.join(str(x) for x in env['command'])}`")
    lines.append("")
    key_libs = env.get("key_libraries") or {}
    installed_libs = {k: v for k, v in key_libs.items() if v is not None}
    if installed_libs:
        lines.append("### Key ML Libraries")
        lines.append("")
        lines.append("| Package | Version |")
        lines.append("| --- | --- |")
        for pkg, ver in installed_libs.items():
            lines.append(f"| `{pkg}` | `{ver}` |")
        lines.append("")
    all_pkgs = env.get("installed_packages") or {}
    lines.append(f"_Total installed Python packages recorded: {len(all_pkgs)}_")
    lines.append("")

    # 6. GPU Configuration
    lines.append("## 6. GPU Configuration")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| CUDA Available | `{gpu.get('cuda_available')}` |")
    lines.append(f"| MPS Available | `{gpu.get('mps_available')}` |")
    lines.append(f"| GPU Count | `{gpu.get('gpu_count', 0)}` |")
    lines.append(f"| Driver Version | `{_fmt_val(gpu.get('driver_version'))}` |")
    lines.append(f"| CUDA Version | `{_fmt_val(gpu.get('cuda_version'))}` |")
    lines.append(f"| cuDNN Version | `{_fmt_val(gpu.get('cudnn_version'))}` |")
    lines.append(f"| TF32 Matmul / cuDNN Allowed | `{_fmt_val(gpu.get('tf32_matmul_allowed'))}` / `{_fmt_val(gpu.get('tf32_cudnn_allowed'))}` |")
    lines.append("")
    gpu_devices = gpu.get("devices") or []
    if gpu_devices:
        lines.append("| Index | Name | Backend | Total VRAM (MB) | Compute Cap. | UUID |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for dev in gpu_devices:
            lines.append(
                f"| {dev.get('index')} | {_md_escape(dev.get('name'))} | "
                f"`{_fmt_val(dev.get('backend'))}` | {_fmt_val(dev.get('total_memory_mb'))} | "
                f"{_fmt_val(dev.get('compute_capability'))} | `{_fmt_val(dev.get('uuid'))}` |"
            )
        lines.append("")

    # 7. Hardware Utilization
    lines.append("## 7. Hardware Utilization")
    lines.append("")
    lines.append(
        f"_Collected {hw.get('sample_count', 0)} samples at "
        f"{_fmt_val(hw.get('sampling_interval_seconds'), 's')} interval._"
    )
    lines.append("")
    lines.append("| Resource Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| CPU Utilization (Avg / Max) | {_fmt_val(hw.get('cpu_percent_avg'), '%')} / {_fmt_val(hw.get('cpu_percent_max'), '%')} |")
    lines.append(f"| System RAM Utilization (Avg / Max) | {_fmt_val(hw.get('ram_percent_avg'), '%')} / {_fmt_val(hw.get('ram_percent_max'), '%')} |")
    lines.append(f"| System RAM Peak Used | {_fmt_val(hw.get('ram_used_gb_max'), ' GB')} |")
    lines.append(f"| Process Peak RSS | {_fmt_val(hw.get('process_rss_mb_max'), ' MB')} |")
    lines.append(f"| GPU Utilization (Avg / Max) | {_fmt_val(hw.get('gpu_utilization_avg'), '%')} / {_fmt_val(hw.get('gpu_utilization_max'), '%')} |")
    lines.append(f"| GPU Memory Peak (Device) | {_fmt_val(hw.get('gpu_memory_used_mb_max'), ' MB')} |")
    lines.append(f"| PyTorch CUDA Peak Allocated | {_fmt_val(hw.get('torch_cuda_peak_memory_mb'), ' MB')} |")
    lines.append(f"| GPU Max Temp / Avg Power | {_fmt_val(hw.get('gpu_temperature_max_c'), ' C')} / {_fmt_val(hw.get('gpu_power_avg_w'), ' W')} |")
    lines.append("")

    # 8. Model Checkpoints
    lines.append("## 8. Model Checkpoints")
    lines.append("")
    if checkpoints:
        lines.append("| Path | Framework | Step / Epoch | Best | Metric | Size | SHA-256 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for ckpt in checkpoints:
            se = f"{_fmt_val(ckpt.get('step'))} / {_fmt_val(ckpt.get('epoch'))}"
            metric_str = (
                f"{ckpt['metric_name']}={ckpt['metric_value']:.6g}"
                if ckpt.get("metric_name") and ckpt.get("metric_value") is not None
                else "-"
            )
            digest = str(ckpt.get("digest") or "")
            short_d = f"`{digest[:16]}...`" if len(digest) > 16 else f"`{digest}`"
            lines.append(
                f"| `{_md_escape(ckpt.get('path'))}` | `{_md_escape(ckpt.get('framework'))}` | "
                f"{se} | {'yes' if ckpt.get('is_best') else 'no'} | {_md_escape(metric_str)} | "
                f"{_fmt_bytes(ckpt.get('size_bytes'))} | {short_d} |"
            )
    else:
        lines.append("_No checkpoints recorded._")
    lines.append("")

    # 9. Evaluation Metrics
    lines.append("## 9. Evaluation Metrics")
    lines.append("")
    if metrics_summary:
        lines.append("| Split / Metric | Last | Min | Max | Count | Last Step / Epoch |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for key in sorted(metrics_summary.keys()):
            m = metrics_summary[key]
            se = f"{_fmt_val(m.get('last_step'))} / {_fmt_val(m.get('last_epoch'))}"
            lines.append(
                f"| `{_md_escape(key)}` | {m.get('last'):.6g} | {m.get('min'):.6g} | "
                f"{m.get('max'):.6g} | {m.get('count')} | {se} |"
            )
    else:
        lines.append("_No evaluation metrics recorded._")
    lines.append("")

    # 10. Reproduction Checklist
    lines.append("## 10. Reproduction Steps")
    lines.append("")
    lines.append("```bash")
    if git.get("is_git_repo") and git.get("commit"):
        lines.append(f"git checkout {git['commit']}")
        if git.get("is_dirty"):
            lines.append("# WARNING: Working tree had uncommitted changes during this run.")
    lines.append("pip install -r requirements-frozen.txt")
    if seeds.get("master_seed") is not None:
        lines.append(f"export PYTHONHASHSEED={seeds['master_seed']}")
    if env.get("command"):
        lines.append(" ".join(str(x) for x in env["command"]))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _svg_sparkline(
    values: Sequence[Optional[float]],
    color: str = "#2563eb",
    width: int = 240,
    height: int = 44,
) -> str:
    clean = [float(v) for v in values if v is not None]
    if len(clean) < 2:
        return '<span class="muted">Insufficient samples</span>'
    vmin, vmax = min(clean), max(clean)
    span = vmax - vmin if vmax > vmin else 1.0
    n = len(clean)
    points: List[str] = []
    for idx, val in enumerate(clean):
        x = (idx / (n - 1)) * (width - 8) + 4
        y = height - 4 - ((val - vmin) / span) * (height - 8)
        points.append(f"{x:.1f},{y:.1f}")
    pts_str = " ".join(points)
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts_str}" />'
        f"</svg>"
    )


def _html_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    head_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{cell}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    if not body_rows:
        return '<p class="muted">None recorded.</p>'
    return f"<table><thead><tr>{head_html}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def render_html_report(manifest: ManifestLike) -> str:
    """Render a self-contained HTML reproducibility report with inline sparklines."""
    data = _as_dict(manifest)
    env = data.get("environment") or {}
    git = env.get("git") or {}
    seeds = data.get("seeds") or {}
    gpu = data.get("gpu_config") or {}
    hw = data.get("hardware") or {}
    samples = hw.get("samples") or []
    datasets = data.get("datasets") or []
    hparams = data.get("hyperparameters") or {}
    checkpoints = data.get("checkpoints") or []
    metrics_summary = data.get("metrics_summary") or {}
    metrics_history = data.get("metrics_history") or []

    status = str(data.get("status") or "unknown")
    badge_cls = "badge-ok" if status == "completed" else "badge-err" if status == "failed" else "badge-warn"

    cpu_spark = _svg_sparkline([s.get("cpu_percent") for s in samples], color="#2563eb")
    ram_spark = _svg_sparkline([s.get("ram_percent") for s in samples], color="#7c3aed")
    gpu_spark = _svg_sparkline(
        [s.get("gpu_utilization_percent") for s in samples], color="#059669"
    )

    ds_rows = [
        [
            html.escape(str(d.get("name"))),
            f"<code>{html.escape(str(d.get('version')))}</code>",
            html.escape(_fmt_val(d.get("split"))),
            html.escape(_fmt_bytes(d.get("total_bytes"))),
            f"<code>{html.escape(str(d.get('digest', ''))[:16])}...</code>",
            f"<code>{html.escape(str(d.get('source')))}</code>",
        ]
        for d in datasets
    ]

    hp_rows = [
        [
            f"<code>{html.escape(str(k))}</code>",
            f"<code>{html.escape(json.dumps(v) if isinstance(v, (dict, list)) else str(v))}</code>",
        ]
        for k, v in sorted(hparams.items())
    ]

    ckpt_rows = [
        [
            f"<code>{html.escape(str(c.get('path')))}</code>",
            html.escape(str(c.get("framework"))),
            html.escape(f"{_fmt_val(c.get('step'))} / {_fmt_val(c.get('epoch'))}"),
            "Best" if c.get("is_best") else "-",
            html.escape(_fmt_bytes(c.get("size_bytes"))),
            f"<code>{html.escape(str(c.get('digest', ''))[:16])}...</code>",
        ]
        for c in checkpoints
    ]

    metric_rows = []
    for key in sorted(metrics_summary.keys()):
        m = metrics_summary[key]
        series = [
            e.get("value")
            for e in metrics_history
            if (f"{e.get('split')}/{e.get('name')}" if e.get("split") else e.get("name")) == key
        ]
        metric_rows.append(
            [
                f"<code>{html.escape(key)}</code>",
                f"{m.get('last'):.6g}",
                f"{m.get('min'):.6g}",
                f"{m.get('max'):.6g}",
                str(m.get("count")),
                _svg_sparkline(series, color="#d97706", width=140, height=28),
            ]
        )

    lib_rows = [
        [f"<code>{html.escape(k)}</code>", f"<code>{html.escape(str(v))}</code>"]
        for k, v in (env.get("key_libraries") or {}).items()
        if v is not None
    ]

    gpu_rows = [
        [
            str(d.get("index")),
            html.escape(str(d.get("name"))),
            html.escape(str(d.get("backend"))),
            html.escape(_fmt_val(d.get("total_memory_mb"), " MB")),
            html.escape(_fmt_val(d.get("compute_capability"))),
        ]
        for d in (gpu.get("devices") or [])
    ]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MLRepro Report - {html.escape(str(data.get("name", "Experiment")))}</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #64748b;
    --border: #e2e8f0; --code-bg: #f1f5f9;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0b1120; --card: #111827; --text: #e2e8f0; --muted: #94a3b8;
      --border: #1f2937; --code-bg: #1e293b;
    }}
  }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; line-height: 1.5; }}
  .container {{ max-width: 1100px; margin: 0 auto; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; margin-bottom: 20px; gap: 12px; }}
  h1 {{ margin: 0; font-size: 1.6rem; }}
  h2 {{ font-size: 1.15rem; margin: 0 0 12px 0; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
  .kpi-label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.25rem; font-weight: 600; margin-top: 4px; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }}
  .badge-ok {{ background: #dcfce7; color: #166534; }}
  .badge-err {{ background: #fee2e2; color: #991b1b; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  code {{ background: var(--code-bg); padding: 2px 5px; border-radius: 4px; font-size: 0.88em; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.82rem; }}
  .muted {{ color: var(--muted); font-size: 0.9rem; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>MLRepro: {html.escape(str(data.get("name", "Experiment")))}</h1>
      <div class="muted">ID: <code>{html.escape(str(data.get("experiment_id")))}</code> &middot; Started: {html.escape(_fmt_val(data.get("started_at")))}</div>
    </div>
    <span class="badge {badge_cls}">{html.escape(status.upper())}</span>
  </header>

  <div class="grid">
    <div class="card"><div class="kpi-label">Duration</div><div class="kpi-val">{html.escape(_fmt_duration(data.get("duration_seconds")))}</div></div>
    <div class="card"><div class="kpi-label">Master Seed</div><div class="kpi-val">{html.escape(_fmt_val(seeds.get("master_seed")))}</div></div>
    <div class="card"><div class="kpi-label">GPUs Detected</div><div class="kpi-val">{html.escape(str(gpu.get("gpu_count", 0)))}</div></div>
    <div class="card"><div class="kpi-label">Git Commit</div><div class="kpi-val">{html.escape(str(git.get("commit") or "-")[:10])}</div></div>
  </div>

  <div class="card">
    <h2>Hardware Utilization ({hw.get("sample_count", 0)} samples)</h2>
    <div class="grid">
      <div><div class="kpi-label">CPU Avg / Max</div><div>{_fmt_val(hw.get("cpu_percent_avg"), "%")} / {_fmt_val(hw.get("cpu_percent_max"), "%")}</div>{cpu_spark}</div>
      <div><div class="kpi-label">RAM Avg / Peak</div><div>{_fmt_val(hw.get("ram_percent_avg"), "%")} / {_fmt_val(hw.get("ram_used_gb_max"), " GB")}</div>{ram_spark}</div>
      <div><div class="kpi-label">GPU Util Avg / Max</div><div>{_fmt_val(hw.get("gpu_utilization_avg"), "%")} / {_fmt_val(hw.get("gpu_utilization_max"), "%")}</div>{gpu_spark}</div>
      <div><div class="kpi-label">Peak Process RSS / GPU Mem</div><div>{_fmt_val(hw.get("process_rss_mb_max"), " MB")} / {_fmt_val(hw.get("gpu_memory_used_mb_max"), " MB")}</div></div>
    </div>
  </div>

  <div class="card"><h2>Datasets</h2>{_html_table(["Name", "Version", "Split", "Size", "Digest", "Source"], ds_rows)}</div>
  <div class="card"><h2>Hyperparameters</h2>{_html_table(["Parameter", "Value"], hp_rows)}</div>
  <div class="card"><h2>Evaluation Metrics</h2>{_html_table(["Metric", "Last", "Min", "Max", "Count", "Trend"], metric_rows)}</div>
  <div class="card"><h2>Model Checkpoints</h2>{_html_table(["Path", "Framework", "Step / Epoch", "Best", "Size", "SHA-256"], ckpt_rows)}</div>
  <div class="card"><h2>GPU Configuration</h2>{_html_table(["Index", "Name", "Backend", "Total VRAM", "Compute Cap."], gpu_rows)}</div>
  <div class="card"><h2>Key Libraries & Environment</h2>
    <p class="muted">Python {html.escape(_fmt_val(env.get("python_version")))} &middot; {html.escape(_fmt_val(env.get("platform")))}</p>
    {_html_table(["Package", "Version"], lib_rows)}
  </div>
</div>
</body>
</html>
"""


def write_reports(
    record: ManifestLike,
    output_dir: Path | str,
    formats: Sequence[str] = ("json", "md", "html"),
    write_frozen_requirements: bool = True,
) -> Dict[str, Path]:
    """Write reproducibility reports and frozen requirements to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = _as_dict(record)
    written: Dict[str, Path] = {}

    normalized = {f.lower().strip() for f in formats}
    if "all" in normalized:
        normalized = {"json", "md", "html"}

    if "json" in normalized:
        manifest_path = out / "manifest.json"
        manifest_path.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")
        written["json"] = manifest_path

    if "md" in normalized or "markdown" in normalized:
        md_path = out / "reproducibility_report.md"
        md_path.write_text(render_markdown_report(data), encoding="utf-8")
        written["md"] = md_path

    if "html" in normalized:
        html_path = out / "reproducibility_report.html"
        html_path.write_text(render_html_report(data), encoding="utf-8")
        written["html"] = html_path

    if write_frozen_requirements:
        pkgs = (data.get("environment") or {}).get("installed_packages") or {}
        if pkgs:
            req_path = out / "requirements-frozen.txt"
            req_lines = [f"{name}=={ver}" for name, ver in pkgs.items()]
            req_path.write_text("\n".join(req_lines) + "\n", encoding="utf-8")
            written["requirements"] = req_path

    return written


def _diff_dicts(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    diffs: Dict[str, Tuple[Any, Any]] = {}
    for key in sorted(set(a.keys()) | set(b.keys())):
        va = a.get(key, "<missing>")
        vb = b.get(key, "<missing>")
        if va != vb:
            diffs[key] = (va, vb)
    return diffs


def compare_experiments(run_a: ManifestLike, run_b: ManifestLike) -> Dict[str, Any]:
    """Compare two experiment manifests across code, data, seeds, params, libs, and metrics."""
    a = _as_dict(run_a)
    b = _as_dict(run_b)

    ds_a = {d.get("name"): d.get("digest") for d in (a.get("datasets") or [])}
    ds_b = {d.get("name"): d.get("digest") for d in (b.get("datasets") or [])}

    libs_a = (a.get("environment") or {}).get("key_libraries") or {}
    libs_b = (b.get("environment") or {}).get("key_libraries") or {}

    metrics_a = {
        k: v.get("last") for k, v in (a.get("metrics_summary") or {}).items()
    }
    metrics_b = {
        k: v.get("last") for k, v in (b.get("metrics_summary") or {}).items()
    }

    git_a = (a.get("environment") or {}).get("git") or {}
    git_b = (b.get("environment") or {}).get("git") or {}

    seeds_a = a.get("seeds") or {}
    seeds_b = b.get("seeds") or {}

    return {
        "run_a": {"id": a.get("experiment_id"), "name": a.get("name")},
        "run_b": {"id": b.get("experiment_id"), "name": b.get("name")},
        "git_diff": _diff_dicts(
            {"commit": git_a.get("commit"), "dirty": git_a.get("is_dirty")},
            {"commit": git_b.get("commit"), "dirty": git_b.get("is_dirty")},
        ),
        "seed_diff": _diff_dicts(
            {
                "master_seed": seeds_a.get("master_seed"),
                "deterministic_mode": seeds_a.get("deterministic_mode"),
            },
            {
                "master_seed": seeds_b.get("master_seed"),
                "deterministic_mode": seeds_b.get("deterministic_mode"),
            },
        ),
        "dataset_diff": _diff_dicts(ds_a, ds_b),
        "hyperparameter_diff": _diff_dicts(
            a.get("hyperparameters") or {}, b.get("hyperparameters") or {}
        ),
        "library_diff": _diff_dicts(libs_a, libs_b),
        "metric_diff": _diff_dicts(metrics_a, metrics_b),
        "duration_seconds": (a.get("duration_seconds"), b.get("duration_seconds")),
    }


def format_comparison_markdown(diff: Dict[str, Any]) -> str:
    """Format the output of :func:`compare_experiments` as Markdown."""
    a = diff["run_a"]
    b = diff["run_b"]
    lines = [
        f"# MLRepro Comparison: `{a['name']}` ({a['id']}) vs `{b['name']}` ({b['id']})",
        "",
    ]
    sections = (
        ("Git State", "git_diff"),
        ("Seeds & Determinism", "seed_diff"),
        ("Datasets (SHA-256)", "dataset_diff"),
        ("Hyperparameters", "hyperparameter_diff"),
        ("Key Libraries", "library_diff"),
        ("Evaluation Metrics (Last)", "metric_diff"),
    )
    for title, key in sections:
        lines.append(f"## {title}")
        lines.append("")
        changes = diff.get(key) or {}
        if changes:
            lines.append("| Key | Run A | Run B |")
            lines.append("| --- | --- | --- |")
            for item, (va, vb) in changes.items():
                lines.append(f"| `{_md_escape(item)}` | `{_md_escape(va)}` | `{_md_escape(vb)}` |")
        else:
            lines.append("_Identical across both runs._")
        lines.append("")

    dur_a, dur_b = diff.get("duration_seconds", (None, None))
    lines.append(f"**Duration:** Run A = `{_fmt_duration(dur_a)}` | Run B = `{_fmt_duration(dur_b)}`")
    lines.append("")
    return "\n".join(lines)
