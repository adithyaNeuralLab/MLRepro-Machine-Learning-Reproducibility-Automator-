"""End-to-end validation of MLRepro v0.2.0 on open-source UCI/sklearn datasets."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from mlrepro import (
    AblationStudy,
    ArtifactManager,
    ExperimentTracker,
    RerunEngine,
    advanced_fingerprint_dataset,
    analyze_data_quality,
    benchmark_performance,
    compare_against_baseline,
    compute_feature_importance,
    compute_reproducibility_score,
    default_dataset_registry,
    detect_data_leakage,
    detect_dataset_drift,
    evaluate_fairness,
    generate_dataset_card,
    generate_model_card,
    generate_paper_methodology,
    run_repeated_experiment,
    test_inference_reproducibility,
    validate_paper_reproducibility,
    write_environment_bundle,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_root = Path(tmp) / "runs"

        # 1. Load open-source UCI Breast Cancer Wisconsin dataset
        bundle = default_dataset_registry.load_sklearn_benchmark(
            "breast_cancer_wisconsin", test_size=0.2, random_state=42
        )
        splits = bundle["splits"]
        feat_names = bundle["feature_names"]
        X_train, X_test = splits["X_train"], splits["X_test"]
        y_train, y_test = splits["y_train"], splits["y_test"]

        # 2. Data quality, advanced fingerprinting, drift & leakage verification
        quality = analyze_data_quality(X_train, y=y_train, columns=feat_names)
        fp_train = advanced_fingerprint_dataset(X_train, name="bc_train", columns=feat_names)
        fp_test = advanced_fingerprint_dataset(X_test, name="bc_test", columns=feat_names)
        leakage_clean = detect_data_leakage(X_train, X_test, y_train=y_train, y_test=y_test, columns=feat_names)
        drift_clean = detect_dataset_drift(X_train, X_test, columns=feat_names)

        assert not leakage_clean["leakage_detected"], f"Unexpected leakage: {leakage_clean}"

        # 3. Train RandomForest on Breast Cancer inside ExperimentTracker
        def train_bc(seed: int = 42, tracker: ExperimentTracker | None = None):
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_train)
            X_te_s = scaler.transform(X_test)
            clf = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=seed)
            clf.fit(X_tr_s, y_train)
            preds = clf.predict(X_te_s)
            probs = clf.predict_proba(X_te_s)[:, 1]
            metrics = {
                "accuracy": float(accuracy_score(y_test, preds)),
                "f1": float(f1_score(y_test, preds)),
                "roc_auc": float(roc_auc_score(y_test, probs)),
            }
            if tracker is not None:
                tracker.log_dataset(X_train, name="bc_train", split="train")
                tracker.log_dataset(X_test, name="bc_test", split="test")
                tracker.log_architecture(clf)
                tracker.save_checkpoint(clf, filename="rf_model.joblib", is_best=True)
                art = ArtifactManager(tracker)
                art.save_confusion_matrix(y_test, preds, render_plot=False)
                art.save_classification_report(y_test, preds)
                art.save_roc_and_pr_curves(y_test, probs, render_plot=False)
                compute_feature_importance(clf, feature_names=feat_names, tracker=tracker)
                # Define synthetic subgroup by median of mean_radius (feature 0)
                groups = ["high_radius" if row[0] > np.median(X_test[:, 0]) else "low_radius" for row in X_test]
                evaluate_fairness(y_test, preds, sensitive_features=groups, tracker=tracker)
                benchmark_performance(clf, X_te_s, tracker=tracker, runs=10)
            return metrics

        with ExperimentTracker(
            name="uci_breast_cancer_rf",
            output_dir=out_root,
            seed=42,
            hyperparameters={"n_estimators": 80, "max_depth": 6},
            tags=["open-source", "uci", "breast-cancer"],
            monitor_hardware=False,
        ) as t1:
            m1 = train_bc(seed=42, tracker=t1)
            t1.log_eval_metrics(m1)

        # 4. Verify deterministic rerun reproduces identical metrics
        rerun_res = RerunEngine().rerun_callable(t1.run_dir, train_bc, output_dir=out_root)
        assert rerun_res["diff"]["metric_diff"] == {}, f"Rerun metrics diverged: {rerun_res['diff']}"

        # 5. Repeated-run statistics across 3 seeds
        rep_stats = run_repeated_experiment(
            train_bc, seeds=[42, 43, 44], name="bc_repeated", output_dir=out_root, baseline_metrics={"accuracy": 0.90}
        )

        # 6. Ablation study comparing tree counts
        def ablation_fn(config: dict, tracker: ExperimentTracker):
            clf = RandomForestClassifier(n_estimators=config["n_estimators"], random_state=42)
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            return {"accuracy": float(accuracy_score(y_test, preds))}

        ablation = AblationStudy("bc_trees", ablation_fn, output_dir=out_root).run(
            variants={"trees_10": {"n_estimators": 10}, "trees_80": {"n_estimators": 80}},
            baseline_name="trees_10",
        )

        # 7. Check reproducibility score, environment bundle, paper validation & cards
        score = compute_reproducibility_score(t1.run_dir)
        env_bundle = write_environment_bundle(t1.run_dir, t1.run_dir / "repro_env")
        paper_val = validate_paper_reproducibility(
            reported_claims={"metrics": {"accuracy": m1["accuracy"]}, "datasets": ["bc_train"]},
            reproduced_manifest=t1.run_dir,
            metric_tolerance=0.01,
        )
        baseline_cmp = compare_against_baseline(t1.run_dir, {"accuracy": 0.90})
        model_card = generate_model_card(t1.run_dir)
        dataset_card = generate_dataset_card(bundle["spec"])
        paper_md = generate_paper_methodology(t1.run_dir)

        # 8. Cross-run inference reproducibility check
        clf_a = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_train, y_train)
        clf_b = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_train, y_train)
        inf_repro = test_inference_reproducibility(clf_a.predict_proba(X_test), clf_b.predict_proba(X_test))

        summary = {
            "breast_cancer_metrics": m1,
            "quality_rows": quality["num_rows"],
            "fp_train_cols": fp_train["num_columns"],
            "fp_test_cols": fp_test["num_columns"],
            "drifted_features_clean": len(drift_clean["drifted_features"]),
            "rerun_metric_diff": rerun_res["diff"]["metric_diff"],
            "repeated_accuracy_mean": rep_stats["metric_statistics"]["accuracy"]["mean"],
            "ablation_report": ablation["report_path"],
            "reproducibility_score": score["score"],
            "env_files": sorted(env_bundle.keys()),
            "paper_reproduced": paper_val["reproduced_successfully"],
            "baseline_passed": baseline_cmp["passed"],
            "inference_exact_match": inf_repro["exact_bitwise_match"],
            "model_card_chars": len(model_card),
            "dataset_card_chars": len(dataset_card),
            "paper_md_chars": len(paper_md),
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
