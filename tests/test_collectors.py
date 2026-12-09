"""Tests for seed, dataset, environment, GPU, and hardware collectors."""

from __future__ import annotations

import random
import tempfile
import time
import unittest
from pathlib import Path

from mlrepro import (
    HardwareMonitor,
    capture_environment,
    capture_gpu_config,
    capture_seed_state,
    fingerprint_dataset,
    set_global_seed,
)


class TestSeeds(unittest.TestCase):
    def test_set_global_seed_reproducible_python_and_numpy(self) -> None:
        rec1 = set_global_seed(42, deterministic=True)
        py_seq1 = [random.random() for _ in range(5)]

        rec2 = set_global_seed(42, deterministic=True)
        py_seq2 = [random.random() for _ in range(5)]

        self.assertEqual(py_seq1, py_seq2)
        self.assertEqual(rec1.master_seed, 42)
        self.assertEqual(rec2.python_hash_seed, "42")
        self.assertTrue(rec1.python_random_seeded)

        try:
            import numpy as np

            set_global_seed(99)
            arr1 = np.random.rand(4).tolist()
            set_global_seed(99)
            arr2 = np.random.rand(4).tolist()
            self.assertEqual(arr1, arr2)
            self.assertTrue(rec1.numpy_seeded)
        except ImportError:
            pass

    def test_invalid_seed_raises(self) -> None:
        with self.assertRaises(TypeError):
            set_global_seed(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            set_global_seed("42")  # type: ignore[arg-type]

    def test_capture_seed_state(self) -> None:
        set_global_seed(123)
        state = capture_seed_state()
        self.assertEqual(state.python_hash_seed, "123")


class TestDatasets(unittest.TestCase):
    def test_fingerprint_file_and_dvc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_file = Path(tmp) / "train.csv"
            data_file.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
            dvc_file = Path(tmp) / "train.csv.dvc"
            dvc_file.write_text("outs:\n- md5: deadbeef1234\n  path: train.csv\n", encoding="utf-8")

            rec = fingerprint_dataset(data_file, split="train")
            self.assertEqual(rec.name, "train.csv")
            self.assertEqual(rec.split, "train")
            self.assertEqual(rec.num_files, 1)
            self.assertEqual(rec.dvc_md5, "deadbeef1234")
            self.assertTrue(rec.version.startswith("sha256:"))

            # Mutating content changes digest and version.
            data_file.write_text("a,b\n1,2\n3,5\n", encoding="utf-8")
            rec2 = fingerprint_dataset(data_file, split="train")
            self.assertNotEqual(rec.digest, rec2.digest)
            self.assertNotEqual(rec.version, rec2.version)

    def test_fingerprint_directory_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ds"
            (d / "sub").mkdir(parents=True)
            (d / "a.txt").write_text("alpha", encoding="utf-8")
            (d / "sub" / "b.txt").write_text("beta", encoding="utf-8")

            rec1 = fingerprint_dataset(d, name="my_dir")
            rec2 = fingerprint_dataset(d, name="my_dir")
            self.assertEqual(rec1.digest, rec2.digest)
            self.assertEqual(rec1.num_files, 2)
            self.assertGreater(rec1.total_bytes or 0, 0)

    def test_fingerprint_numpy_and_pandas(self) -> None:
        try:
            import numpy as np

            arr = np.arange(12, dtype=np.float32).reshape(3, 4)
            rec = fingerprint_dataset(arr, name="X_train", split="train")
            self.assertEqual(rec.shape, [3, 4])
            self.assertEqual(rec.num_samples, 3)
        except ImportError:
            pass

        try:
            import pandas as pd

            df = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
            rec = fingerprint_dataset(df, name="df_train")
            self.assertEqual(rec.shape, [3, 2])
            self.assertEqual(rec.num_samples, 3)
            self.assertIn("columns", rec.metadata)
        except ImportError:
            pass

    def test_fingerprint_identifier_string(self) -> None:
        rec = fingerprint_dataset("hf://squad/v2", name="squad")
        self.assertEqual(rec.digest_algorithm, "sha256-identifier")
        self.assertEqual(rec.name, "squad")


class TestEnvironmentAndHardware(unittest.TestCase):
    def test_capture_environment(self) -> None:
        env = capture_environment()
        self.assertTrue(env.python_version)
        self.assertGreater(env.cpu_count_logical or 0, 0)
        self.assertIsInstance(env.installed_packages, dict)
        self.assertGreater(len(env.installed_packages), 0)

    def test_capture_gpu_config(self) -> None:
        gpu = capture_gpu_config()
        self.assertGreaterEqual(gpu.gpu_count, 0)
        self.assertIsInstance(gpu.devices, list)

    def test_hardware_monitor(self) -> None:
        mon = HardwareMonitor(interval_seconds=0.05)
        mon.start()
        time.sleep(0.15)
        summary = mon.stop()
        self.assertGreaterEqual(summary.sample_count, 2)
        self.assertGreaterEqual(len(summary.samples), 2)


if __name__ == "__main__":
    unittest.main()
