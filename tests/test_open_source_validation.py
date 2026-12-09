"""Validation tests on real open-source datasets (UCI Breast Cancer, Wine, Digits) + PyTorch/Optuna."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from mlrepro import (
    AblationStudy,
    ArtifactManager,
    ExperimentTracker,
    MLReproOptunaCallback,
    RerunEngine,
    analyze_data_quality,
    compare_against_baseline,
    compute_feature_importance,
    compute_reproducibility_score,
    default_dataset_registry,
    detect_data_leakage,
    detect_dataset_drift,
    evaluate_fairness,
    log_optuna_study,
    log_sklearn_search,
    run_repeated_experiment,
    test_inference_reproducibility,
    validate_paper_reproducibility,
)


class TestOpenSourceValidation(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("sklearn") is not None
        and importlib.util.find_spec("numpy") is not None,
        "scikit-learn and numpy are required for open-source benchmark validation",
    )
    def test_breast_cancer_accuracy_leakage_hpo_and_rerun(self) -> None:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import GridSearchCV
        from sklearn.preprocessing import StandardScaler

        bundle = default_dataset_registry.load_sklearn_benchmark(
            "breast_cancer_wisconsin", test_size=0.2, random_state=42
        )
        splits = bundle["splits"]
        feat_names = bundle["feature_names"]
        X_train, X_test = splits["X_train"], splits["X_test"]
        y_train, y_test = splits["y_train"], splits["y_test"]

        # 1. Verify clean split has zero data leakage
        clean_leak = detect_data_leakage(X_train, X_test, y_train=y_train, columns=feat_names)
        self.assertFalse(clean_leak["leakage_detected"])

        # 2. Verify MLRepro detects pre-split global scaling leakage when deliberately introduced
        import numpy as np

        X_all = np.vstack([X_train, X_test])
        X_all_scaled = StandardScaler().fit_transform(X_all)
        X_tr_bad, X_te_bad = X_all_scaled[: len(X_train)], X_all_scaled[len(X_train) :]
        bad_leak = detect_data_leakage(X_tr_bad, X_te_bad, columns=feat_names)
        self.assertTrue(bad_leak["leakage_detected"])
        self.assertGreater(len(bad_leak["presplit_scaling_suspected"]), 0)

        # 3. Verify quality & clean drift
        qual = analyze_data_quality(X_train, y=y_train, columns=feat_names)
        self.assertEqual(qual["total_missing_values"], 0)
        self.assertEqual(qual["class_balance"]["num_classes"], 2)
        drift = detect_dataset_drift(X_train, X_test, columns=feat_names)
        self.assertIsInstance(drift["feature_reports"], dict)

        with tempfile.TemporaryDirectory() as tmp:
            def run_rf(seed: int = 42, tracker: ExperimentTracker | None = None):
                clf = RandomForestClassifier(n_estimators=60, max_depth=5, random_state=seed)
                clf.fit(X_train, y_train)
                preds = clf.predict(X_test)
                acc = float(accuracy_score(y_test, preds))
                if tracker is not None:
                    tracker.log_dataset(X_train, name="bc_train", split="train")
                    tracker.log_architecture(clf)
                    tracker.save_checkpoint(clf, filename="rf.joblib", is_best=True)
                    compute_feature_importance(clf, feature_names=feat_names, tracker=tracker)
                    ArtifactManager(tracker).save_confusion_matrix(y_test, preds, render_plot=False)
                return {"accuracy": acc}

            with ExperimentTracker("bc_rf", output_dir=tmp, seed=42, hyperparameters={"n_estimators": 60}, monitor_hardware=False) as t:
                m = run_rf(seed=42, tracker=t)
                t.log_eval_metrics(m)

            self.assertGreater(m["accuracy"], 0.90)
            self.assertTrue(compare_against_baseline(t.run_dir, {"accuracy": 0.90})["passed"])
            self.assertTrue(validate_paper_reproducibility({"metrics": {"accuracy": m["accuracy"]}}, t.run_dir)["reproduced_successfully"])

            # Deterministic rerun check
            rr = RerunEngine().rerun_callable(t.run_dir, run_rf, output_dir=tmp)
            self.assertEqual(rr["diff"]["metric_diff"], {})

            # GridSearchCV HPO logging
            gs = GridSearchCV(RandomForestClassifier(random_state=42), {"max_depth": [3, 5]}, cv=3)
            gs.fit(X_train, y_train)
            with ExperimentTracker("bc_gridsearch", output_dir=tmp, seed=42, monitor_hardware=False) as t_gs:
                hpo_summary = log_sklearn_search(gs, t_gs)
                self.assertEqual(hpo_summary["num_candidates"], 2)

            # Optuna HPO logging (when optuna is installed)
            if importlib.util.find_spec("optuna") is not None:
                import optuna

                optuna.logging.set_verbosity(optuna.logging.WARNING)
                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
                with ExperimentTracker("bc_optuna", output_dir=tmp, seed=42, monitor_hardware=False) as t_opt:
                    cb = MLReproOptunaCallback(t_opt, metric_name="cv_acc")

                    def objective(trial):
                        depth = trial.suggest_int("max_depth", 2, 6)
                        clf = RandomForestClassifier(n_estimators=30, max_depth=depth, random_state=42)
                        clf.fit(X_train, y_train)
                        return float(accuracy_score(y_test, clf.predict(X_test)))

                    study.optimize(objective, n_trials=4, callbacks=[cb])
                    opt_res = log_optuna_study(study, t_opt)
                    self.assertEqual(opt_res["num_trials"], 4)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("sklearn") is not None,
        "torch and scikit-learn are required for PyTorch Wine validation",
    )
    def test_wine_pytorch_deterministic_reproducibility(self) -> None:
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import StandardScaler

        bundle = default_dataset_registry.load_sklearn_benchmark("wine_uci", test_size=0.2, random_state=42)
        splits = bundle["splits"]
        scaler = StandardScaler()
        X_tr = torch.tensor(scaler.fit_transform(splits["X_train"]), dtype=torch.float32)
        X_te = torch.tensor(scaler.transform(splits["X_test"]), dtype=torch.float32)
        y_tr = torch.tensor(splits["y_train"], dtype=torch.long)

        def train_mlp(seed: int, run_dir: str):
            with ExperimentTracker("wine_mlp", output_dir=run_dir, seed=seed, deterministic=True, monitor_hardware=False) as tr:
                model = nn.Sequential(nn.Linear(13, 16), nn.ReLU(), nn.Linear(16, 3))
                opt = torch.optim.Adam(model.parameters(), lr=0.05)
                loss_fn = nn.CrossEntropyLoss()
                tr.log_architecture(model, optimizer=opt, loss_fn=loss_fn, sample_input=X_tr[:4])
                for ep in range(1, 21):
                    opt.zero_grad()
                    loss = loss_fn(model(X_tr), y_tr)
                    loss.backward()
                    opt.step()
                    tr.log_metric("loss", loss.item(), epoch=ep, split="train")
                model.eval()
                with torch.no_grad():
                    logits = model(X_te)
                    acc = float((logits.argmax(dim=1).numpy() == splits["y_test"]).mean())
                tr.log_eval_metrics({"accuracy": acc})
                return logits, acc, tr

        with tempfile.TemporaryDirectory() as tmp:
            logits_a, acc_a, tr_a = train_mlp(123, tmp)
            logits_b, acc_b, _ = train_mlp(123, tmp)
            self.assertGreater(acc_a, 0.85)
            self.assertEqual(acc_a, acc_b)
            inf_cmp = test_inference_reproducibility(logits_a, logits_b, atol=1e-6)
            self.assertTrue(inf_cmp["exact_bitwise_match"])
            self.assertGreaterEqual(compute_reproducibility_score(tr_a.run_dir)["score"], 50.0)


if __name__ == "__main__":
    unittest.main()
