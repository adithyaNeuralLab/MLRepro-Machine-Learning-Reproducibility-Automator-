"""Tests for the MLRepro CLI."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from mlrepro.cli import main


class TestCLI(unittest.TestCase):
    def test_cli_env_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["env", "--json", "--no-all-packages"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertIn("environment", payload)
        self.assertIn("gpu_config", payload)

    def test_cli_run_list_show_report_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "data.csv"
            ds.write_text("x\n1\n2\n", encoding="utf-8")

            runs_dir = Path(tmp) / "runs"

            rc1 = main([
                "run",
                "--name", "run_one",
                "--seed", "11",
                "--dataset", str(ds),
                "--output-dir", str(runs_dir),
                "--",
                sys.executable, "-c", "import os; assert os.environ.get('PYTHONHASHSEED') == '11'",
            ])
            self.assertEqual(rc1, 0)

            rc2 = main([
                "run",
                "--name", "run_two",
                "--seed", "22",
                "--dataset", str(ds),
                "--output-dir", str(runs_dir),
                "--",
                sys.executable, "-c", "print('ok')",
            ])
            self.assertEqual(rc2, 0)

            run_folders = sorted(p for p in runs_dir.iterdir() if p.is_dir())
            self.assertEqual(len(run_folders), 2)

            list_buf = io.StringIO()
            with contextlib.redirect_stdout(list_buf):
                self.assertEqual(main(["list", "--dir", str(runs_dir)]), 0)
            self.assertIn("run_one", list_buf.getvalue())
            self.assertIn("run_two", list_buf.getvalue())

            show_buf = io.StringIO()
            with contextlib.redirect_stdout(show_buf):
                self.assertEqual(main(["show", str(run_folders[0])]), 0)
            self.assertIn("## 1. Experiment Overview", show_buf.getvalue())

            export_dir = Path(tmp) / "exported"
            self.assertEqual(
                main(["report", str(run_folders[0]), "--format", "md,html", "--out", str(export_dir)]),
                0,
            )
            self.assertTrue((export_dir / "reproducibility_report.md").is_file())
            self.assertTrue((export_dir / "reproducibility_report.html").is_file())

            cmp_buf = io.StringIO()
            with contextlib.redirect_stdout(cmp_buf):
                self.assertEqual(main(["compare", str(run_folders[0]), str(run_folders[1])]), 0)
            self.assertIn("MLRepro Comparison", cmp_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
