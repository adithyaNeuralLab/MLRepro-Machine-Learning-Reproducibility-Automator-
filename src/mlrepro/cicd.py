"""CI/CD reproducibility workflow generators and automated policy validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .scoring import check_reproducibility_alerts, compute_reproducibility_score


def generate_github_actions_workflow(
    min_score: float = 70.0,
    runs_dir: str = "mlrepro_runs",
) -> str:
    """Generate a GitHub Actions workflow YAML for MLRepro reproducibility checks."""
    return f"""name: MLRepro Reproducibility CI

on:
  push:
    branches: [ main, master ]
  pull_request:

jobs:
  reproducibility:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install MLRepro
        run: |
          python -m pip install --upgrade pip
          pip install -e ".[full]"
      - name: Run Unit & Reproducibility Tests
        run: python -m unittest discover -s tests -v
      - name: Enforce MLRepro Policy
        run: mlrepro ci-check --dir {runs_dir} --min-score {min_score}
"""


def generate_gitlab_ci_config(
    min_score: float = 70.0,
    runs_dir: str = "mlrepro_runs",
) -> str:
    """Generate a GitLab CI configuration YAML for MLRepro validation."""
    return f"""stages:
  - test
  - reproducibility

mlrepro_verify:
  stage: reproducibility
  image: python:3.11-slim
  script:
    - pip install -e ".[full]"
    - python -m unittest discover -s tests -v
    - mlrepro ci-check --dir {runs_dir} --min-score {min_score}
"""


def generate_jenkinsfile(
    min_score: float = 70.0,
    runs_dir: str = "mlrepro_runs",
) -> str:
    """Generate a Jenkinsfile pipeline for MLRepro policy validation."""
    return f"""pipeline {{
  agent any
  stages {{
    stage('Install') {{
      steps {{
        sh 'pip install -e ".[full]"'
      }}
    }}
    stage('Test') {{
      steps {{
        sh 'python -m unittest discover -s tests -v'
      }}
    }}
    stage('Reproducibility Policy') {{
      steps {{
        sh 'mlrepro ci-check --dir {runs_dir} --min-score {min_score}'
      }}
    }}
  }}
}}
"""


def write_cicd_template(
    provider: str,
    repo_root: Path | str = ".",
    min_score: float = 70.0,
    runs_dir: str = "mlrepro_runs",
) -> Path:
    """Write a CI/CD workflow file for GitHub Actions, GitLab CI, or Jenkins."""
    root = Path(repo_root)
    prov = provider.lower().strip()
    if prov in {"github", "github-actions", "gha"}:
        dest = root / ".github" / "workflows" / "mlrepro-ci.yml"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(generate_github_actions_workflow(min_score, runs_dir), encoding="utf-8")
        return dest
    if prov in {"gitlab", "gitlab-ci"}:
        dest = root / ".gitlab-ci.yml"
        dest.write_text(generate_gitlab_ci_config(min_score, runs_dir), encoding="utf-8")
        return dest
    if prov == "jenkins":
        dest = root / "Jenkinsfile"
        dest.write_text(generate_jenkinsfile(min_score, runs_dir), encoding="utf-8")
        return dest
    raise ValueError(f"Unsupported CI/CD provider {provider!r}. Choose github, gitlab, or jenkins.")


def run_ci_checks(
    runs_dir: Path | str = "mlrepro_runs",
    min_score: float = 70.0,
    require_runs: bool = False,
    check_untracked_models: bool = True,
    workspace_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Validate tracked runs against reproducibility score thresholds, alerts, and untracked artifacts."""
    base = Path(runs_dir)
    manifests = sorted(base.glob("*/manifest.json")) if base.exists() else []
    failures: List[str] = []
    run_reports: List[Dict[str, Any]] = []

    if require_runs and not manifests:
        failures.append(f"No experiment manifests found in {base}")

    for mf in manifests:
        data = json.loads(mf.read_text(encoding="utf-8"))
        score_res = compute_reproducibility_score(data)
        alerts_res = check_reproducibility_alerts(data)
        passed = score_res["score"] >= min_score and alerts_res["reproducible_healthy"]
        if not passed:
            failures.append(
                f"Run {data.get('experiment_id')} failed CI check: "
                f"score={score_res['score']} (min={min_score}), alerts={alerts_res['alert_count']}"
            )
        run_reports.append(
            {
                "experiment_id": data.get("experiment_id"),
                "score": score_res["score"],
                "grade": score_res["grade"],
                "alerts": alerts_res["alerts"],
                "passed": passed,
            }
        )

    untracked_artifacts: List[str] = []
    if check_untracked_models and workspace_dir:
        tracked_paths = set()
        for mf in manifests:
            data = json.loads(mf.read_text(encoding="utf-8"))
            for ck in data.get("checkpoints") or []:
                tracked_paths.add(str(Path(str(ck.get("path", ""))).resolve()))
        ws = Path(workspace_dir)
        for ext in ("*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.keras", "*.onnx", "*.joblib"):
            for candidate in ws.rglob(ext):
                if str(candidate.resolve()) not in tracked_paths:
                    untracked_artifacts.append(str(candidate))

    return {
        "passed": len(failures) == 0,
        "runs_checked": len(run_reports),
        "min_score": min_score,
        "failures": failures,
        "untracked_artifacts": untracked_artifacts,
        "run_reports": run_reports,
    }
