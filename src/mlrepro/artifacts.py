"""Experiment artifact management: confusion matrices, ROC/PR curves, classification reports, logs, and plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import to_json_safe


def _to_list(values: Any) -> List[Any]:
    if hasattr(values, "tolist"):
        return list(values.tolist())
    return list(values)


class ArtifactManager:
    """Generates, stores, and registers evaluation plots, tables, logs, and prediction samples."""

    def __init__(self, tracker: Any) -> None:
        self.tracker = tracker
        self.artifacts_dir = Path(tracker.run_dir) / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def save_confusion_matrix(
        self,
        y_true: Any,
        y_pred: Any,
        labels: Optional[Sequence[Any]] = None,
        render_plot: bool = True,
    ) -> Dict[str, Any]:
        """Compute and save a confusion matrix (JSON + optional PNG plot)."""
        yt = _to_list(y_true)
        yp = _to_list(y_pred)
        class_labels = list(labels) if labels is not None else sorted(set(yt) | set(yp), key=lambda x: str(x))
        idx_map = {lbl: i for i, lbl in enumerate(class_labels)}
        n = len(class_labels)
        matrix = [[0] * n for _ in range(n)]
        for t, p in zip(yt, yp):
            if t in idx_map and p in idx_map:
                matrix[idx_map[t]][idx_map[p]] += 1

        payload = {"labels": [str(l) for l in class_labels], "matrix": matrix}
        json_path = self.artifacts_dir / "confusion_matrix.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.tracker.log_artifact(json_path, name="confusion_matrix")

        if render_plot:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt  # type: ignore

                fig, ax = plt.subplots(figsize=(5, 4))
                im = ax.imshow(matrix, cmap="Blues")
                fig.colorbar(im, ax=ax)
                ax.set_xticks(range(n))
                ax.set_yticks(range(n))
                ax.set_xticklabels([str(l) for l in class_labels], rotation=45, ha="right")
                ax.set_yticklabels([str(l) for l in class_labels])
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                ax.set_title("Confusion Matrix")
                for i in range(n):
                    for j in range(n):
                        ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
                fig.tight_layout()
                png_path = self.artifacts_dir / "confusion_matrix.png"
                fig.savefig(png_path, dpi=120)
                plt.close(fig)
                self.tracker.log_artifact(png_path, name="confusion_matrix_plot")
            except Exception:
                pass
        return payload

    def save_classification_report(
        self,
        y_true: Any,
        y_pred: Any,
    ) -> Dict[str, Any]:
        """Compute per-class precision, recall, F1, support, and accuracy."""
        yt = _to_list(y_true)
        yp = _to_list(y_pred)
        labels = sorted(set(yt) | set(yp), key=lambda x: str(x))
        report: Dict[str, Any] = {"classes": {}}
        f1s: List[float] = []
        for lbl in labels:
            tp = sum(1 for t, p in zip(yt, yp) if t == lbl and p == lbl)
            fp = sum(1 for t, p in zip(yt, yp) if t != lbl and p == lbl)
            fn = sum(1 for t, p in zip(yt, yp) if t == lbl and p != lbl)
            support = sum(1 for t in yt if t == lbl)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
            report["classes"][str(lbl)] = {
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
                "support": support,
            }
        report["accuracy"] = round(sum(1 for t, p in zip(yt, yp) if t == p) / max(1, len(yt)), 6)
        report["macro_f1"] = round(sum(f1s) / max(1, len(f1s)), 6)

        dest = self.artifacts_dir / "classification_report.json"
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
        self.tracker.log_artifact(dest, name="classification_report")
        return report

    def save_roc_and_pr_curves(
        self,
        y_true: Any,
        y_scores: Any,
        positive_label: Any = 1,
        render_plot: bool = True,
    ) -> Dict[str, Any]:
        """Compute ROC curve (AUC) and Precision-Recall curve (AP) for binary scores."""
        yt = [1 if v == positive_label else 0 for v in _to_list(y_true)]
        scores = [float(s) for s in _to_list(y_scores)]
        pairs = sorted(zip(scores, yt), key=lambda x: x[0], reverse=True)
        total_pos = sum(yt)
        total_neg = len(yt) - total_pos

        fprs = [0.0]
        tprs = [0.0]
        precisions: List[float] = []
        recalls: List[float] = []
        tp = fp = 0
        for _, label in pairs:
            if label == 1:
                tp += 1
            else:
                fp += 1
            tpr = tp / max(1, total_pos)
            fpr = fp / max(1, total_neg)
            prec = tp / max(1, tp + fp)
            fprs.append(round(fpr, 6))
            tprs.append(round(tpr, 6))
            precisions.append(round(prec, 6))
            recalls.append(round(tpr, 6))

        # Trapezoidal ROC AUC
        roc_auc = 0.0
        for i in range(1, len(fprs)):
            roc_auc += (fprs[i] - fprs[i - 1]) * (tprs[i] + tprs[i - 1]) / 2.0

        # Stepwise Average Precision
        ap = 0.0
        prev_r = 0.0
        for p, r in zip(precisions, recalls):
            ap += (r - prev_r) * p
            prev_r = r

        payload = {
            "roc_auc": round(roc_auc, 6),
            "average_precision": round(ap, 6),
            "roc": {"fpr": fprs, "tpr": tprs},
            "pr": {"precision": precisions, "recall": recalls},
        }
        dest = self.artifacts_dir / "roc_pr_curves.json"
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.tracker.log_artifact(dest, name="roc_pr_curves")

        if render_plot:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt  # type: ignore

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
                ax1.plot(fprs, tprs, label=f"AUC = {roc_auc:.4f}")
                ax1.plot([0, 1], [0, 1], "--", color="gray")
                ax1.set_title("ROC Curve")
                ax1.set_xlabel("FPR")
                ax1.set_ylabel("TPR")
                ax1.legend()

                ax2.plot(recalls, precisions, label=f"AP = {ap:.4f}")
                ax2.set_title("Precision-Recall Curve")
                ax2.set_xlabel("Recall")
                ax2.set_ylabel("Precision")
                ax2.legend()
                fig.tight_layout()
                png_path = self.artifacts_dir / "roc_pr_curves.png"
                fig.savefig(png_path, dpi=120)
                plt.close(fig)
                self.tracker.log_artifact(png_path, name="roc_pr_curves_plot")
            except Exception:
                pass
        return payload

    def save_prediction_samples(
        self,
        y_true: Any,
        y_pred: Any,
        limit: int = 50,
    ) -> Path:
        """Save sample ground-truth vs predicted outputs as CSV."""
        yt = _to_list(y_true)[:limit]
        yp = _to_list(y_pred)[:limit]
        dest = self.artifacts_dir / "prediction_samples.csv"
        with dest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["index", "y_true", "y_pred", "correct"])
            for i, (t, p) in enumerate(zip(yt, yp)):
                writer.writerow([i, t, p, t == p])
        self.tracker.log_artifact(dest, name="prediction_samples")
        return dest

    def save_training_log(self, log_text: str, filename: str = "training.log") -> Path:
        """Store raw training log output in the run's artifact directory."""
        dest = self.artifacts_dir / filename
        dest.write_text(log_text, encoding="utf-8")
        self.tracker.log_artifact(dest, name="training_log")
        return dest
