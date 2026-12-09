"""Model fairness, bias, class-wise, and subgroup evaluation monitoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _to_list(values: Any) -> List[Any]:
    if hasattr(values, "tolist"):
        return list(values.tolist())
    return list(values)


def _binary_or_multiclass_metrics(
    y_true: List[Any],
    y_pred: List[Any],
    positive_label: Any = 1,
) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"count": 0}
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == positive_label and yp == positive_label)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != positive_label and yp == positive_label)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == positive_label and yp != positive_label)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt != positive_label and yp != positive_label)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    pos_rate = (tp + fp) / n

    return {
        "count": n,
        "accuracy": round(acc, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "tpr": round(recall, 6),
        "fpr": round(fpr, 6),
        "positive_prediction_rate": round(pos_rate, 6),
    }


def evaluate_fairness(
    y_true: Any,
    y_pred: Any,
    sensitive_features: Sequence[Any],
    positive_label: Any = 1,
    tracker: Any = None,
) -> Dict[str, Any]:
    """Compute subgroup metrics, class-wise results, Demographic Parity, and Equalized Odds gaps."""
    yt = _to_list(y_true)
    yp = _to_list(y_pred)
    sf = _to_list(sensitive_features)
    if not (len(yt) == len(yp) == len(sf)):
        raise ValueError("y_true, y_pred, and sensitive_features must have identical lengths")

    overall = _binary_or_multiclass_metrics(yt, yp, positive_label=positive_label)

    # Class-wise precision/recall/F1
    labels = sorted(set(yt) | set(yp), key=lambda x: str(x))
    class_wise: Dict[str, Dict[str, Any]] = {}
    for lbl in labels:
        class_wise[str(lbl)] = _binary_or_multiclass_metrics(yt, yp, positive_label=lbl)

    # Subgroup metrics
    groups = sorted(set(sf), key=lambda x: str(x))
    subgroups: Dict[str, Dict[str, Any]] = {}
    for g in groups:
        idx = [i for i, val in enumerate(sf) if val == g]
        g_yt = [yt[i] for i in idx]
        g_yp = [yp[i] for i in idx]
        subgroups[str(g)] = _binary_or_multiclass_metrics(g_yt, g_yp, positive_label=positive_label)

    pos_rates = [m["positive_prediction_rate"] for m in subgroups.values() if "positive_prediction_rate" in m]
    tprs = [m["tpr"] for m in subgroups.values() if "tpr" in m]
    fprs = [m["fpr"] for m in subgroups.values() if "fpr" in m]
    accs = [m["accuracy"] for m in subgroups.values() if "accuracy" in m]

    dp_diff = (max(pos_rates) - min(pos_rates)) if pos_rates else 0.0
    eo_tpr_diff = (max(tprs) - min(tprs)) if tprs else 0.0
    eo_fpr_diff = (max(fprs) - min(fprs)) if fprs else 0.0
    equalized_odds_diff = max(eo_tpr_diff, eo_fpr_diff)
    acc_gap = (max(accs) - min(accs)) if accs else 0.0

    report = {
        "overall": overall,
        "class_wise": class_wise,
        "subgroups": subgroups,
        "fairness_metrics": {
            "demographic_parity_difference": round(dp_diff, 6),
            "equal_opportunity_difference": round(eo_tpr_diff, 6),
            "equalized_odds_difference": round(equalized_odds_diff, 6),
            "accuracy_disparity": round(acc_gap, 6),
        },
    }

    if tracker is not None:
        dest = Path(tracker.run_dir) / "artifacts" / "fairness_report.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tracker.log_artifact(dest, name="fairness_report")
        tracker.log_metrics(report["fairness_metrics"], split="fairness")

    return report
