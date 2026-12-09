"""Comprehensive tests for all MLRepro v0.2.0 modules."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from mlrepro import (
    AblationStudy,
    ArtifactManager,
    CheckpointManager,
    LineageGraph,
    PluginRegistry,
    PrivacyConfig,
    RerunEngine,
    WorkspaceManager,
    advanced_fingerprint_dataset,
    analyze_data_quality,
    analyze_dependency_impact,
    capture_distributed_config,
    capture_precision_config,
    check_reproducibility_alerts,
    compare_against_baseline,
    compare_dataset_versions,
    compute_feature_importance,
    compute_reproducibility_score,
    create_server,
    decrypt_bytes,
    decrypt_file,
    detect_data_leakage,
    detect_dataset_drift,
    detect_secrets_in_text,
    encrypt_bytes,
    encrypt_file,
    evaluate_fairness,
    export_experiment_bundle,
    export_to_tracker,
    fingerprint_model_architecture,
    generate_dataset_card,
    generate_model_card,
    generate_paper_methodology,
    import_experiment_bundle,
    import_from_tracker,
    log_explanation_artifact,
    restore_training_state,
    run_ci_checks,
    run_repeated_experiment,
    sanitize_record_dict,
    save_training_state,
    test_inference_reproducibility,
    validate_paper_reproducibility,
    write_cicd_template,
    write_environment_bundle,
)
from mlrepro.storage import LocalStorageBackend, create_storage_backend
from mlrepro.tracker import ExperimentTracker


class TestPluginsAndPrivacy(unittest.TestCase):
    def test_plugin_registry(self) -> None:
        reg = PluginRegistry()
        reg.register("metric_collector", "custom", lambda: {"x": 1})
        self.assertIsNotNone(reg.get("metric_collector", "custom"))
        self.assertIn("custom", reg.list_plugins("metric_collector")["metric_collector"])
        reg.unregister("metric_collector", "custom")
        self.assertIsNone(reg.get("metric_collector", "custom"))

    def test_privacy_redaction_and_encryption(self) -> None:
        secret = "sk-1234567890abcdef123456"
        self.assertTrue(detect_secrets_in_text(secret))
        sanitized = sanitize_record_dict(
            {
                "hyperparameters": {"api_key": "my_secret", "token_note": secret, "lr": 0.01},
                "environment": {"hostname": "secret-host", "working_directory": "/home/alice/proj"},
            },
            PrivacyConfig(redact_secrets=True, redact_hostname=True, hash_sensitive_paths=True),
        )
        self.assertEqual(sanitized["hyperparameters"]["api_key"], "***REDACTED***")
        self.assertIn("***REDACTED***", sanitized["hyperparameters"]["token_note"])
        self.assertEqual(sanitized["hyperparameters"]["lr"], 0.01)
        self.assertNotEqual(sanitized["environment"]["hostname"], "secret-host")
        self.assertTrue(sanitized["environment"]["working_directory"].startswith("hashed:"))

        pt = b"sensitive-model-artifact"
        ct = encrypt_bytes(pt, "passphrase123")
        self.assertNotEqual(pt, ct)
        self.assertEqual(decrypt_bytes(ct, "passphrase123"), pt)
        with self.assertRaises(ValueError):
            decrypt_bytes(ct, "wrong-pass")

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "weights.bin"
            f.write_bytes(pt)
            enc = encrypt_file(f, "pw")
            dec = decrypt_file(enc, "pw", dest_path=Path(tmp) / "weights.dec")
            self.assertEqual(dec.read_bytes(), pt)


class TestDataQualityDriftAndLeakage(unittest.TestCase):
    def test_advanced_fingerprint_and_version_compare(self) -> None:
        d1 = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]
        d2 = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [5.0, 50.0]]
        fp1 = advanced_fingerprint_dataset(d1, columns=["a", "b"])
        fp2 = advanced_fingerprint_dataset(d2, columns=["a", "b"])
        cmp_res = compare_dataset_versions(fp1, fp2)
        self.assertFalse(cmp_res["identical"])
        self.assertGreater(cmp_res["overall_similarity"], 0.5)

    def test_data_quality_drift_and_leakage(self) -> None:
        train = [[1.0, 0.0], [2.0, 0.0], [3.0, 1.0], [4.0, 1.0], [1.0, 0.0]]
        y_tr = [0, 0, 1, 1, 0]
        q = analyze_data_quality(train, y=y_tr, columns=["f1", "leak"])
        self.assertEqual(q["duplicate_rows"], 1)
        self.assertEqual(q["class_balance"]["num_classes"], 2)

        # Deliberate target leakage + train/test row overlap + temporal leakage
        test = [[1.0, 0.0], [100.0, 1.0], [200.0, 1.0]]
        leak = detect_data_leakage(
            train,
            test,
            y_train=y_tr,
            time_train=[1, 2, 3, 4, 10],
            time_test=[5, 6, 7],
            columns=["f1", "leak"],
        )
        self.assertTrue(leak["leakage_detected"])
        self.assertEqual(leak["overlapping_test_samples"], 1)
        self.assertTrue(leak["temporal_leakage"])
        self.assertEqual(leak["target_leakage_features"][0]["feature"], "leak")

        drift = detect_dataset_drift(
            [[1.0], [2.0], [3.0], [4.0], [5.0]],
            [[100.0], [101.0], [102.0], [103.0], [104.0]],
            columns=["f1"],
        )
        self.assertTrue(drift["overall_drift_detected"])
        self.assertIn("f1", drift["drifted_features"])


class TestScoringLineageReproAndCheckpoints(unittest.TestCase):
    def test_scoring_alerts_env_bundle_and_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "train.csv"
            ds.write_text("a,b\n1,2\n", encoding="utf-8")
            with ExperimentTracker("scored_run", output_dir=tmp, seed=42, monitor_hardware=False) as t:
                t.log_dataset(ds, split="train")
                t.log_hyperparameters({"lr": 0.01})
                t.log_eval_metrics({"acc": 0.95})
                t.save_checkpoint({"w": 1}, filename="m.pkl", is_best=True)

            score = compute_reproducibility_score(t.run_dir)
            self.assertGreaterEqual(score["score"], 80.0)
            alerts = check_reproducibility_alerts(t.run_dir)
            self.assertTrue(alerts["reproducible_healthy"])

            # Tamper dataset to trigger alert
            ds.write_text("a,b\n9,9\n", encoding="utf-8")
            alerts_after = check_reproducibility_alerts(t.run_dir)
            self.assertFalse(alerts_after["reproducible_healthy"])

            env_files = write_environment_bundle(t.run_dir, Path(tmp) / "env_out")
            self.assertTrue(env_files["dockerfile"].is_file())
            self.assertTrue(env_files["conda_yaml"].is_file())
            self.assertTrue(env_files["docker_compose"].is_file())

            self.assertTrue((t.run_dir / "lineage.json").is_file())
            lg = LineageGraph.from_manifest(json.loads((t.run_dir / "manifest.json").read_text(encoding="utf-8")))
            self.assertGreater(len(lg.nodes), 2)

    def test_checkpoint_rotation_and_resume_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(tmp, max_keep=2, keep_best=True)
            for ep in range(1, 5):
                p = Path(tmp) / f"ckpt_{ep}.pkl"
                rec = save_training_state(p, model={"ep": ep}, epoch=ep, step=ep * 10, dataloader_pos=ep * 5)
                if ep == 1:
                    rec.is_best = True
                mgr.add(rec)

            # Best (ep 1) + 2 recent non-best (ep 3, 4) kept -> ep 2 deleted
            self.assertFalse((Path(tmp) / "ckpt_2.pkl").exists())
            self.assertTrue((Path(tmp) / "ckpt_1.pkl").exists())
            self.assertTrue((Path(tmp) / "ckpt_4.pkl").exists())
            self.assertTrue(all(v["valid"] for v in mgr.verify_all()))
            self.assertTrue(mgr.detect_interrupted(expected_final_epoch=10)["interrupted"])

            restored = restore_training_state(Path(tmp) / "ckpt_4.pkl")
            self.assertEqual(restored["epoch"], 4)
            self.assertEqual(restored["dataloader_pos"], 20)

    def test_external_trackers_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with ExperimentTracker("ext_test", output_dir=tmp, seed=7, monitor_hardware=False) as t:
                t.log_param("lr", 0.003)
                t.log_eval_metrics({"acc": 0.91})

            for backend in ("mlflow", "wandb", "tensorboard", "neptune", "clearml", "aim"):
                exp = export_to_tracker(t.run_dir, backend, Path(tmp) / f"exp_{backend}")
                src = exp.get("scalars_json") or exp["path"]
                imported = import_from_tracker(src, backend)
                self.assertEqual(imported.status, "completed")


class TestModelProfilingStatsCollaborationAndServer(unittest.TestCase):
    def test_torch_profiling_and_distributed_precision(self) -> None:
        try:
            import torch
            import torch.nn as nn

            model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            arch = fingerprint_model_architecture(model, optimizer=opt, sample_input=torch.randn(2, 4))
            self.assertEqual(arch["framework"], "pytorch")
            self.assertGreater(arch["estimated_flops"], 0)
            self.assertIn("ReLU", arch["activations"])

            dist = capture_distributed_config()
            self.assertEqual(dist["world_size"], 1)
            prec = capture_precision_config(model=model)
            self.assertEqual(prec["precision_mode"], "fp32")
        except ImportError:
            pass

    def test_stats_fairness_artifacts_cards_cicd_and_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = Path(tmp) / "runs"

            def fn(seed: int, tracker: ExperimentTracker):
                return {"accuracy": 0.85 + (seed % 3) * 0.01}

            rep = run_repeated_experiment(fn, seeds=[10, 11, 12], output_dir=ws_dir, baseline_metrics={"accuracy": 0.80})
            self.assertGreater(rep["metric_statistics"]["accuracy"]["mean"], 0.84)

            ws = WorkspaceManager(ws_dir, project_name="demo")
            ws.assign_role("alice", "alice", "admin")
            ws.assign_role("alice", "bob", "viewer")
            with self.assertRaises(PermissionError):
                ws.require_permission("bob", "delete")

            runs = ws.search_runs(query="repeated", actor="bob")
            self.assertEqual(len(runs), 3)

            bundle = export_experiment_bundle(runs[0]["_run_dir"], Path(tmp) / "share.mlrepro.zip")
            imported_dir = import_experiment_bundle(bundle, Path(tmp) / "imported_runs")
            self.assertTrue((imported_dir / "manifest.json").is_file())

            # Storage sync
            store = create_storage_backend(f"file://{Path(tmp) / 'remote'}")
            uploaded = store.sync_run_dir(runs[0]["_run_dir"])
            self.assertGreater(len(uploaded), 0)

            # CI/CD templates + checks
            gh_yml = write_cicd_template("github", repo_root=Path(tmp) / "ci_repo")
            self.assertTrue(gh_yml.is_file())
            ci_res = run_ci_checks(runs_dir=ws_dir, min_score=30.0)
            self.assertTrue(ci_res["passed"])

            # Fairness + Artifacts + Paper validation
            with ExperimentTracker("art_fair", output_dir=ws_dir, seed=1, monitor_hardware=False) as t:
                t.log_dataset([[1, 2], [3, 4]], name="ds1")
                t.log_param("C", 1.0)
                t.log_eval_metrics({"accuracy": 0.75})
                fair = evaluate_fairness([1, 0, 1, 0], [1, 0, 0, 0], ["A", "A", "B", "B"], tracker=t)
                self.assertIn("demographic_parity_difference", fair["fairness_metrics"])
                art = ArtifactManager(t)
                art.save_confusion_matrix([1, 0, 1, 0], [1, 0, 0, 0], render_plot=False)
                art.save_classification_report([1, 0, 1, 0], [1, 0, 0, 0])
                art.save_roc_and_pr_curves([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.2], render_plot=False)
                art.save_prediction_samples([1, 0], [1, 0])
                log_explanation_artifact(t, "shap", [0.4, -0.2], feature_names=["f1", "f2"])

            self.assertTrue(validate_paper_reproducibility({"metrics": {"accuracy": 0.75}}, t.run_dir)["reproduced_successfully"])
            self.assertIn("Model Card", generate_model_card(t.run_dir))
            self.assertIn("Dataset Card", generate_dataset_card({"name": "ds1", "version": "1.0"}))
            self.assertIn("Methodology", generate_paper_methodology(t.run_dir))
            self.assertIn("accuracy", compare_against_baseline(t.run_dir, {"accuracy": 0.70})["comparisons"])

            # REST API + Dashboard handler check (in-process)
            from io import BytesIO
            from mlrepro.server import make_handler, render_dashboard_html

            dash_html = render_dashboard_html(ws_dir)
            self.assertIn("MLRepro Centralized Dashboard", dash_html)

            handler_cls = make_handler(ws_dir)

            def _call_get(route: str) -> bytes:
                out_buf = BytesIO()
                h = object.__new__(handler_cls)
                h.path = route
                h.wfile = out_buf
                h.send_response = lambda code: None
                h.send_header = lambda k, v: None
                h.end_headers = lambda: None
                h.do_GET()
                return out_buf.getvalue()

            api_data = json.loads(_call_get("/api/runs").decode("utf-8"))
            self.assertGreaterEqual(len(api_data["runs"]), 4)
            run_folder_name = Path(runs[0]["_run_dir"]).name
            single_data = json.loads(_call_get(f"/api/runs/{run_folder_name}").decode("utf-8"))
            self.assertIn("reproducibility_score", single_data)
            self.assertIn("MLRepro", _call_get("/").decode("utf-8"))

            # Inference reproducibility + dependency impact + rerun
            inf = test_inference_reproducibility([1.0, 2.0], [1.0, 2.000001], atol=1e-4)
            self.assertTrue(inf["tolerance_passed"])
            imp = analyze_dependency_impact(runs[0]["_run_dir"], t.run_dir)
            self.assertIn("likely_causes", imp)

            def callable_run(C: float = 1.0, tracker: ExperimentTracker | None = None):
                if tracker is not None:
                    evaluate_fairness([1, 0, 1, 0], [1, 0, 0, 0], ["A", "A", "B", "B"], tracker=tracker)
                return {"accuracy": 0.75}

            rr = RerunEngine().rerun_callable(t.run_dir, callable_run, output_dir=ws_dir)
            self.assertEqual(rr["diff"]["metric_diff"], {})


if __name__ == "__main__":
    unittest.main()
