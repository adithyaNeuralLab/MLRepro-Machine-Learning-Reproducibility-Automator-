"""Import and export integrations for MLflow, W&B, TensorBoard, Neptune, ClearML, and Aim."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .models import ExperimentRecord, MetricEntry, to_json_safe

SUPPORTED_EXTERNAL_TRACKERS = (
    "mlflow",
    "wandb",
    "tensorboard",
    "neptune",
    "clearml",
    "aim",
)


def _load_manifest_dict(manifest: Union[ExperimentRecord, Dict[str, Any], Path, str]) -> Dict[str, Any]:
    if isinstance(manifest, ExperimentRecord):
        return manifest.to_dict()
    if isinstance(manifest, (str, Path)):
        p = Path(manifest)
        if p.is_dir():
            p = p / "manifest.json"
        return json.loads(p.read_text(encoding="utf-8"))
    return to_json_safe(manifest)


def export_to_tracker(
    manifest: Union[ExperimentRecord, Dict[str, Any], Path, str],
    backend: str,
    export_dir: Path | str,
) -> Dict[str, Any]:
    """Export an MLRepro experiment manifest into a native/interchange format for an external tracker."""
    target = backend.lower().strip()
    if target not in SUPPORTED_EXTERNAL_TRACKERS:
        raise ValueError(f"Unsupported tracker {backend!r}. Expected one of {SUPPORTED_EXTERNAL_TRACKERS}")

    data = _load_manifest_dict(manifest)
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = data.get("hyperparameters") or {}
    metrics_summary = data.get("metrics_summary") or {}
    metrics_history = data.get("metrics_history") or []
    flat_metrics = {k: v.get("last") for k, v in metrics_summary.items() if isinstance(v, dict) and v.get("last") is not None}

    if target == "mlflow":
        payload = {
            "info": {
                "run_id": data.get("experiment_id"),
                "run_name": data.get("name"),
                "status": "FINISHED" if data.get("status") == "completed" else "FAILED",
            },
            "data": {
                "params": {str(k): str(v) for k, v in params.items()},
                "metrics": flat_metrics,
                "tags": {"mlflow.note.content": data.get("description") or "", "mlrepro.tags": ",".join(data.get("tags") or [])},
            },
        }
        dest = out / "mlflow_run.json"
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"backend": "mlflow", "path": str(dest), "live_synced": False}

    if target == "wandb":
        payload = {
            "id": data.get("experiment_id"),
            "name": data.get("name"),
            "tags": data.get("tags") or [],
            "config": params,
            "summary": flat_metrics,
            "history": metrics_history,
        }
        dest = out / "wandb_export.json"
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"backend": "wandb", "path": str(dest), "live_synced": False}

    if target == "tensorboard":
        tb_dir = out / "tensorboard"
        tb_dir.mkdir(parents=True, exist_ok=True)
        written_events = False
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore

            writer = SummaryWriter(log_dir=str(tb_dir))
            try:
                for idx, entry in enumerate(metrics_history):
                    tag = f"{entry.get('split', 'train')}/{entry.get('name')}"
                    step = entry.get("step") if entry.get("step") is not None else (entry.get("epoch") or idx)
                    writer.add_scalar(tag, float(entry["value"]), int(step))
                writer.flush()
                written_events = True
            finally:
                writer.close()
        except Exception:
            pass
        scalars_json = tb_dir / "scalars.json"
        scalars_json.write_text(json.dumps(metrics_history, indent=2), encoding="utf-8")
        return {
            "backend": "tensorboard",
            "path": str(tb_dir),
            "event_files_written": written_events,
            "scalars_json": str(scalars_json),
        }

    # neptune, clearml, aim unified interchange export
    payload = {
        "tracker": target,
        "experiment_id": data.get("experiment_id"),
        "name": data.get("name"),
        "parameters": params,
        "metrics_summary": flat_metrics,
        "metrics_history": metrics_history,
        "tags": data.get("tags") or [],
        "git": (data.get("environment") or {}).get("git"),
    }
    dest = out / f"{target}_export.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"backend": target, "path": str(dest), "live_synced": False}


def import_from_tracker(source_path: Path | str, backend: str) -> ExperimentRecord:
    """Import run metadata from an external tracker export JSON into an :class:`ExperimentRecord`."""
    target = backend.lower().strip()
    if target not in SUPPORTED_EXTERNAL_TRACKERS:
        raise ValueError(f"Unsupported tracker {backend!r}")

    raw = json.loads(Path(source_path).read_text(encoding="utf-8"))
    if target == "mlflow":
        info = raw.get("info") or {}
        d = raw.get("data") or {}
        rec = ExperimentRecord(
            experiment_id=str(info.get("run_id") or "mlflow_import"),
            name=str(info.get("run_name") or "mlflow_run"),
            status="completed",
            hyperparameters=dict(d.get("params") or {}),
        )
        for k, v in (d.get("metrics") or {}).items():
            rec.metrics_summary[k] = {"name": k, "split": "eval", "last": float(v), "min": float(v), "max": float(v), "count": 1}
        return rec

    if target == "wandb":
        rec = ExperimentRecord(
            experiment_id=str(raw.get("id") or "wandb_import"),
            name=str(raw.get("name") or "wandb_run"),
            status="completed",
            tags=list(raw.get("tags") or []),
            hyperparameters=dict(raw.get("config") or {}),
        )
        for k, v in (raw.get("summary") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                rec.metrics_summary[k] = {"name": k, "split": "eval", "last": float(v), "min": float(v), "max": float(v), "count": 1}
        return rec

    if target == "tensorboard":
        entries: List[MetricEntry] = []
        summary: Dict[str, Any] = {}
        rows = raw if isinstance(raw, list) else raw.get("metrics_history", [])
        for row in rows:
            name = str(row.get("name", "metric"))
            split = str(row.get("split", "train"))
            val = float(row["value"])
            entries.append(MetricEntry(name=name, value=val, step=row.get("step"), epoch=row.get("epoch"), split=split))
            key = f"{split}/{name}"
            summary[key] = {"name": name, "split": split, "last": val, "min": val, "max": val, "count": summary.get(key, {}).get("count", 0) + 1}
        return ExperimentRecord(
            experiment_id="tensorboard_import",
            name="tensorboard_run",
            status="completed",
            metrics_history=entries,
            metrics_summary=summary,
        )

    rec = ExperimentRecord(
        experiment_id=str(raw.get("experiment_id") or f"{target}_import"),
        name=str(raw.get("name") or f"{target}_run"),
        status="completed",
        tags=list(raw.get("tags") or []),
        hyperparameters=dict(raw.get("parameters") or {}),
    )
    for k, v in (raw.get("metrics_summary") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            rec.metrics_summary[k] = {"name": k, "split": "eval", "last": float(v), "min": float(v), "max": float(v), "count": 1}
    return rec
