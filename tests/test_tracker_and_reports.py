"""End-to-end tests for ExperimentTracker, @reproducible, frameworks, and reports."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path

from mlrepro import (
    ExperimentTracker,
    compare_experiments,
    format_comparison_markdown,
    reproducible,
)


@dataclass
class TrainConfig:
    lr: float = 0.001
    batch_size: int = 16


class TestExperimentTrackerAndReports(unittest.TestCase):
    def test_full_experiment_lifecycle_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "dataset.txt"
            data_path.write_text("x,y\n1,2\n", encoding="utf-8")

            ns = argparse.Namespace(epochs=3, optimizer="adam")
            cfg = TrainConfig(lr=0.005, batch_size=32)

            tracker = ExperimentTracker(
                name="demo_run",
                output_dir=tmp,
                seed=2026,
                datasets={"train": data_path},
                hyperparameters=cfg,
                tags=["unit-test", "baseline"],
                description="Verify full reproducibility report generation.",
                hardware_interval=0.05,
            )

            with tracker:
                tracker.log_hyperparameters(ns)
                tracker.log_param("dropout", 0.1)
                for epoch in range(1, 4):
                    tracker.log_metrics(
                        {"loss": 1.0 / epoch, "acc": 0.4 + 0.15 * epoch},
                        epoch=epoch,
                        split="train",
                    )
                    time.sleep(0.03)
                tracker.log_eval_metrics({"accuracy": 0.91, "f1": 0.89}, epoch=3)

                ckpt1 = tracker.save_checkpoint({"w": [1, 2]}, filename="ep1.pkl", epoch=1, is_best=True)
                ckpt2 = tracker.save_checkpoint(
                    {"w": [3, 4]},
                    filename="ep3.pkl",
                    epoch=3,
                    is_best=True,
                    metric_name="accuracy",
                    metric_value=0.91,
                )
                self.assertFalse(ckpt1.is_best)
                self.assertTrue(ckpt2.is_best)

            run_dir = tracker.run_dir
            manifest_path = run_dir / "manifest.json"
            md_path = run_dir / "reproducibility_report.md"
            html_path = run_dir / "reproducibility_report.html"
            req_path = run_dir / "requirements-frozen.txt"

            self.assertTrue(manifest_path.is_file())
            self.assertTrue(md_path.is_file())
            self.assertTrue(html_path.is_file())
            self.assertTrue(req_path.is_file())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["seeds"]["master_seed"], 2026)
            self.assertEqual(manifest["hyperparameters"]["lr"], 0.005)
            self.assertEqual(manifest["hyperparameters"]["optimizer"], "adam")
            self.assertEqual(manifest["hyperparameters"]["dropout"], 0.1)
            self.assertGreaterEqual(manifest["duration_seconds"], 0.05)
            self.assertEqual(len(manifest["datasets"]), 1)
            self.assertEqual(len(manifest["checkpoints"]), 2)
            self.assertIn("eval/accuracy", manifest["metrics_summary"])
            self.assertGreaterEqual(manifest["hardware"]["sample_count"], 1)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("## 1. Experiment Overview", md_text)
            self.assertIn("## 2. Dataset Versions", md_text)
            self.assertIn("## 3. Random Seeds & Determinism", md_text)
            self.assertIn("## 4. Hyperparameters", md_text)
            self.assertIn("## 5. Environment & Library Versions", md_text)
            self.assertIn("## 6. GPU Configuration", md_text)
            self.assertIn("## 7. Hardware Utilization", md_text)
            self.assertIn("## 8. Model Checkpoints", md_text)
            self.assertIn("## 9. Evaluation Metrics", md_text)

            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("<html", html_text)
            self.assertIn("demo_run", html_text)
            self.assertIn("eval/accuracy", html_text)

    def test_failed_run_still_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tracker = ExperimentTracker(
                name="failing_run",
                output_dir=tmp,
                seed=7,
                monitor_hardware=False,
            )
            with self.assertRaises(RuntimeError):
                with tracker:
                    tracker.log_param("lr", 0.1)
                    raise RuntimeError("boom")

            manifest = json.loads((tracker.run_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["error"]["type"], "RuntimeError")
            self.assertIn("boom", manifest["error"]["message"])
            self.assertTrue((tracker.run_dir / "reproducibility_report.md").is_file())

    def test_reproducible_decorator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:

            @reproducible(name="decorated_fn", output_dir=tmp, seed=55, monitor_hardware=False)
            def train_fn(lr: float = 0.02, epochs: int = 2, tracker: ExperimentTracker | None = None):
                assert tracker is not None
                tracker.log_metric("loss", 0.25, epoch=1)
                return {"val_acc": 0.88, "note": "ignored_non_numeric"}

            out = train_fn(lr=0.05)
            self.assertEqual(out["val_acc"], 0.88)

            manifests = list(Path(tmp).glob("*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            data = json.loads(manifests[0].read_text(encoding="utf-8"))
            self.assertEqual(data["hyperparameters"]["lr"], 0.05)
            self.assertEqual(data["hyperparameters"]["epochs"], 2)
            self.assertNotIn("tracker", data["hyperparameters"])
            self.assertAlmostEqual(data["metrics_summary"]["eval/val_acc"]["last"], 0.88)

    def test_compare_experiments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with ExperimentTracker("run_a", output_dir=tmp, seed=1, hyperparameters={"lr": 0.01}, monitor_hardware=False) as t1:
                t1.log_eval_metrics({"acc": 0.80})
            with ExperimentTracker("run_b", output_dir=tmp, seed=2, hyperparameters={"lr": 0.001}, monitor_hardware=False) as t2:
                t2.log_eval_metrics({"acc": 0.85})

            diff = compare_experiments(t1.run_dir, t2.run_dir)
            self.assertIn("lr", diff["hyperparameter_diff"])
            self.assertIn("master_seed", diff["seed_diff"])
            self.assertIn("eval/acc", diff["metric_diff"])

            md_diff = format_comparison_markdown(diff)
            self.assertIn("MLRepro Comparison", md_diff)
            self.assertIn("0.01", md_diff)
            self.assertIn("0.001", md_diff)

    def test_torch_and_sklearn_integration_if_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                import torch
                import torch.nn as nn

                model = nn.Linear(4, 2)
                with ExperimentTracker("torch_test", output_dir=tmp, seed=42, monitor_hardware=False) as t:
                    info = t.log_model_info(model)
                    self.assertEqual(info["framework"], "pytorch")
                    self.assertEqual(info["total_parameters"], 10)
                    ckpt = t.save_checkpoint(model, filename="linear.pt", step=10, is_best=True)
                    self.assertEqual(ckpt.framework, "pytorch")
                    self.assertTrue(Path(ckpt.path).is_file())
            except ImportError:
                pass

            try:
                from sklearn.linear_model import LogisticRegression

                clf = LogisticRegression(C=0.5, max_iter=50)
                with ExperimentTracker("sklearn_test", output_dir=tmp, seed=42, monitor_hardware=False) as t:
                    t.log_hyperparameters(clf)
                    self.assertEqual(t.record.hyperparameters["C"], 0.5)
                    ckpt = t.save_checkpoint(clf, filename="clf.joblib")
                    self.assertEqual(ckpt.framework, "sklearn/joblib")
            except ImportError:
                pass


if __name__ == "__main__":
    unittest.main()
