"""Explainability and interpretability tracking (feature importance, SHAP, LIME, Captum, Grad-CAM)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .frameworks import resolve_framework_adapter
from .models import to_json_safe


def _default_accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    if not y_true:
        return 0.0
    hits = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return hits / len(y_true)


def compute_feature_importance(
    model: Any,
    X: Any = None,
    y: Any = None,
    feature_names: Optional[Sequence[str]] = None,
    tracker: Any = None,
    n_repeats: int = 5,
    seed: int = 42,
    score_fn: Optional[Callable[[Sequence[Any], Sequence[Any]], float]] = None,
) -> Dict[str, Any]:
    """Extract native model feature importances/coefficients or compute permutation importance."""
    importances: Optional[List[float]] = None
    method = "native"

    if hasattr(model, "feature_importances_"):
        importances = [float(v) for v in model.feature_importances_]
        method = "native_tree_importance"
    elif hasattr(model, "coef_"):
        coef = model.coef_
        raw = coef.tolist() if hasattr(coef, "tolist") else list(coef)
        if raw and isinstance(raw[0], list):
            # Average absolute coefficient magnitude across classes
            n_feat = len(raw[0])
            importances = [
                sum(abs(float(row[i])) for row in raw) / len(raw) for i in range(n_feat)
            ]
        else:
            importances = [abs(float(v)) for v in raw]
        method = "native_linear_coefficients"
    elif X is not None and y is not None:
        method = "permutation_importance"
        adapter = resolve_framework_adapter(model)
        scorer = score_fn or _default_accuracy
        X_rows = X.tolist() if hasattr(X, "tolist") else [list(r) for r in X]
        y_list = y.tolist() if hasattr(y, "tolist") else list(y)
        base_preds = adapter.predict(model, X)
        base_pred_list = base_preds.tolist() if hasattr(base_preds, "tolist") else list(base_preds)
        base_score = scorer(y_list, base_pred_list)

        rng = random.Random(seed)
        n_features = len(X_rows[0]) if X_rows else 0
        importances = []
        for col_idx in range(n_features):
            drops: List[float] = []
            col_vals = [row[col_idx] for row in X_rows]
            for _ in range(max(1, n_repeats)):
                shuffled = list(col_vals)
                rng.shuffle(shuffled)
                perm_rows = [
                    [shuffled[r_idx] if c == col_idx else row[c] for c in range(n_features)]
                    for r_idx, row in enumerate(X_rows)
                ]
                perm_input = perm_rows
                if type(X).__module__.startswith("numpy"):
                    import numpy as np  # type: ignore

                    perm_input = np.asarray(perm_rows, dtype=getattr(X, "dtype", None))
                preds = adapter.predict(model, perm_input)
                pred_list = preds.tolist() if hasattr(preds, "tolist") else list(preds)
                drops.append(base_score - scorer(y_list, pred_list))
            importances.append(sum(drops) / len(drops))

    if importances is None:
        raise ValueError("Could not extract native feature importances and X/y were not provided for permutation importance.")

    names = list(feature_names) if feature_names else [f"f{i}" for i in range(len(importances))]
    ranked = sorted(
        [{"feature": n, "importance": round(float(val), 6)} for n, val in zip(names, importances)],
        key=lambda item: abs(item["importance"]),
        reverse=True,
    )
    payload = {"method": method, "feature_importances": ranked}

    if tracker is not None:
        dest = tracker.run_dir / "artifacts" / "feature_importance.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(to_json_safe(payload), indent=2), encoding="utf-8")
        tracker.log_artifact(dest, name="feature_importance", metadata={"method": method})

    return payload


def log_explanation_artifact(
    tracker: Any,
    method: str,
    attributions: Any,
    feature_names: Optional[Sequence[str]] = None,
    filename: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save SHAP, LIME, Captum, or Grad-CAM explanation payloads and register them with ``tracker``."""
    supported = {"shap", "lime", "captum", "grad-cam", "gradcam"}
    norm = method.lower().strip()
    if norm not in supported:
        norm = method.lower().strip()

    fname = filename or f"{norm}_explanation.json"
    dest = Path(tracker.run_dir) / "artifacts" / fname
    dest.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "method": norm,
        "feature_names": list(feature_names) if feature_names else None,
        "attributions": to_json_safe(
            attributions.tolist() if hasattr(attributions, "tolist") else attributions
        ),
        "metadata": to_json_safe(metadata or {}),
    }
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tracker.log_artifact(dest, name=f"explainability_{norm}", metadata={"method": norm})
    return dest
