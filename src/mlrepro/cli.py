"""Command-line interface for MLRepro."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .cicd import run_ci_checks, write_cicd_template
from .collaboration import WorkspaceManager, export_experiment_bundle, import_experiment_bundle
from .environment import capture_environment
from .gpu import capture_gpu_config
from .reports import (
    compare_experiments,
    format_comparison_markdown,
    render_markdown_report,
    write_reports,
)
from .reproduce import RerunEngine, write_environment_bundle
from .scoring import check_reproducibility_alerts, compute_reproducibility_score
from .server import serve_dashboard
from .tracker import ExperimentTracker


def _resolve_manifest(target: str) -> Path:
    p = Path(target)
    if p.is_dir():
        p = p / "manifest.json"
    if not p.is_file():
        raise FileNotFoundError(f"Manifest not found: {p}")
    return p


def _cmd_env(args: argparse.Namespace) -> int:
    env = capture_environment(include_all_packages=not args.no_all_packages)
    gpu = capture_gpu_config(probe_torch=args.probe_torch)
    payload = {"environment": env.to_dict(), "gpu_config": gpu.to_dict()}
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Python:   {env.python_version} ({env.python_executable})")
    print(f"Platform: {env.platform}")
    print(f"CPUs:     {env.cpu_count_logical} logical / {env.cpu_count_physical} physical")
    print(f"RAM:      {env.total_ram_gb} GB")
    if env.git.is_git_repo:
        dirty = "dirty" if env.git.is_dirty else "clean"
        print(f"Git:      {env.git.branch} @ {env.git.commit} ({dirty})")
    print(f"GPUs:     {gpu.gpu_count} (CUDA={gpu.cuda_available}, Driver={gpu.driver_version}, CUDA={gpu.cuda_version})")
    for dev in gpu.devices:
        print(f"  - [{dev.index}] {dev.name} ({dev.total_memory_mb} MB)")
    print("Key Libraries:")
    for pkg, ver in env.key_libraries.items():
        if ver is not None:
            print(f"  - {pkg}: {ver}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    base = Path(args.dir)
    if not base.exists():
        print(f"No runs directory found at {base}")
        return 0

    manifests = sorted(base.glob("*/manifest.json"))
    if not manifests:
        print(f"No experiments found in {base}")
        return 0

    print(f"{'EXPERIMENT ID':<26} {'NAME':<24} {'STATUS':<11} {'DURATION':<10} PATH")
    print("-" * 96)
    for mf in manifests:
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        exp_id = str(data.get("experiment_id", ""))[:25]
        name = str(data.get("name", ""))[:23]
        status = str(data.get("status", ""))[:10]
        dur = data.get("duration_seconds")
        dur_str = f"{dur:.2f}s" if isinstance(dur, (int, float)) else "-"
        print(f"{exp_id:<26} {name:<24} {status:<11} {dur_str:<10} {mf.parent}")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    manifest = _resolve_manifest(args.run)
    print(render_markdown_report(manifest))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    manifest = _resolve_manifest(args.run)
    out_dir = Path(args.out) if args.out else manifest.parent
    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    written = write_reports(manifest, out_dir, formats=formats)
    for fmt, path in written.items():
        print(f"[{fmt}] {path}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    mf_a = _resolve_manifest(args.run_a)
    mf_b = _resolve_manifest(args.run_b)
    diff = compare_experiments(mf_a, mf_b)
    if args.json:
        print(json.dumps(diff, indent=2))
    else:
        print(format_comparison_markdown(diff))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cmd: List[str] = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: provide a command to run after '--'", file=sys.stderr)
        return 2

    exp_name = args.name or Path(cmd[0]).stem
    tracker = ExperimentTracker(
        name=exp_name,
        output_dir=args.output_dir,
        seed=args.seed,
        hardware_interval=args.interval,
    )
    with tracker:
        tracker.log_param("wrapped_command", cmd)
        for ds in args.dataset or []:
            tracker.log_dataset(ds)

        child_env = os.environ.copy()
        if args.seed is not None:
            child_env["PYTHONHASHSEED"] = str(args.seed)
        child_env["MLREPRO_RUN_DIR"] = str(tracker.run_dir)
        child_env["MLREPRO_EXPERIMENT_ID"] = tracker.experiment_id

        proc = subprocess.run(cmd, env=child_env, check=False)
        tracker.log_param("exit_code", proc.returncode)
        if proc.returncode != 0:
            tracker.finish(
                status="failed",
                error={
                    "type": "SubprocessError",
                    "message": f"Command exited with code {proc.returncode}",
                },
            )
            print(f"MLRepro report saved to: {tracker.run_dir}")
            return proc.returncode

    print(f"MLRepro report saved to: {tracker.run_dir}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    manifest = _resolve_manifest(args.run)
    res = compute_reproducibility_score(manifest)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_alerts(args: argparse.Namespace) -> int:
    manifest = _resolve_manifest(args.run)
    res = check_reproducibility_alerts(manifest)
    print(json.dumps(res, indent=2))
    return 0 if res["reproducible_healthy"] else 1


def _cmd_repro_env(args: argparse.Namespace) -> int:
    manifest = _resolve_manifest(args.run)
    out = Path(args.out) if args.out else manifest.parent / "repro_env"
    written = write_environment_bundle(manifest, out)
    for k, v in written.items():
        print(f"[{k}] {v}")
    return 0


def _cmd_rerun(args: argparse.Namespace) -> int:
    manifest = _resolve_manifest(args.run)
    res = RerunEngine().rerun_command(manifest, output_dir=args.output_dir)
    print(json.dumps(res, indent=2))
    return int(res.get("exit_code", 0))


def _cmd_bundle(args: argparse.Namespace) -> int:
    if args.action == "export":
        out = export_experiment_bundle(args.target, bundle_path=args.out)
        print(out)
        return 0
    dest = import_experiment_bundle(args.target, target_runs_dir=args.out or "mlrepro_runs")
    print(dest)
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    ws = WorkspaceManager(args.dir)
    tags = [t.strip() for t in args.tag] if args.tag else None
    results = ws.search_runs(query=args.query, tags=tags, status=args.status)
    for r in results:
        print(f"{r.get('experiment_id')}\t{r.get('name')}\t{r.get('status')}\t{r.get('_run_dir')}")
    return 0


def _cmd_ci_init(args: argparse.Namespace) -> int:
    dest = write_cicd_template(args.provider, repo_root=args.repo_root, min_score=args.min_score, runs_dir=args.dir)
    print(f"Wrote CI workflow: {dest}")
    return 0


def _cmd_ci_check(args: argparse.Namespace) -> int:
    res = run_ci_checks(runs_dir=args.dir, min_score=args.min_score, require_runs=args.require_runs)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


def _cmd_serve(args: argparse.Namespace) -> int:  # pragma: no cover
    serve_dashboard(runs_dir=args.dir, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlrepro",
        description="MLRepro - Machine Learning Reproducibility Automator CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_env = sub.add_parser("env", help="Inspect Python, libraries, Git, and GPU environment")
    p_env.add_argument("--json", action="store_true", help="Output JSON")
    p_env.add_argument("--probe-torch", action="store_true", help="Import torch to probe CUDA/cuDNN")
    p_env.add_argument("--no-all-packages", action="store_true", help="Skip full pip package list")
    p_env.set_defaults(func=_cmd_env)

    p_list = sub.add_parser("list", help="List tracked experiments")
    p_list.add_argument("--dir", default="mlrepro_runs", help="Runs root directory")
    p_list.set_defaults(func=_cmd_list)

    p_show = sub.add_parser("show", help="Display Markdown report for a run")
    p_show.add_argument("run", help="Run directory or manifest.json path")
    p_show.set_defaults(func=_cmd_show)

    p_rep = sub.add_parser("report", help="Generate/regenerate reports for a run")
    p_rep.add_argument("run", help="Run directory or manifest.json path")
    p_rep.add_argument("--format", default="all", help="Comma-separated: json,md,html,all")
    p_rep.add_argument("--out", default=None, help="Output directory (defaults to run dir)")
    p_rep.set_defaults(func=_cmd_report)

    p_cmp = sub.add_parser("compare", help="Compare two experiment runs")
    p_cmp.add_argument("run_a", help="First run directory or manifest.json")
    p_cmp.add_argument("run_b", help="Second run directory or manifest.json")
    p_cmp.add_argument("--json", action="store_true", help="Output JSON diff")
    p_cmp.set_defaults(func=_cmd_compare)

    p_run = sub.add_parser("run", help="Run a training command with automatic MLRepro tracking")
    p_run.add_argument("--name", default=None, help="Experiment name")
    p_run.add_argument("--seed", type=int, default=None, help="Seed exported via PYTHONHASHSEED")
    p_run.add_argument("--dataset", action="append", help="Dataset path(s) to fingerprint")
    p_run.add_argument("--output-dir", default="mlrepro_runs", help="Runs output directory")
    p_run.add_argument("--interval", type=float, default=1.0, help="Hardware sampling interval (s)")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute after '--'")
    p_run.set_defaults(func=_cmd_run)

    p_score = sub.add_parser("score", help="Compute reproducibility score (0-100) for a run")
    p_score.add_argument("run", help="Run directory or manifest.json")
    p_score.set_defaults(func=_cmd_score)

    p_alerts = sub.add_parser("alerts", help="Check reproducibility alerts (drift, missing/corrupt artifacts)")
    p_alerts.add_argument("run", help="Run directory or manifest.json")
    p_alerts.set_defaults(func=_cmd_alerts)

    p_renv = sub.add_parser("repro-env", help="Generate Dockerfile, docker-compose, Conda YAML, and venv scripts")
    p_renv.add_argument("run", help="Run directory or manifest.json")
    p_renv.add_argument("--out", default=None, help="Target output directory")
    p_renv.set_defaults(func=_cmd_repro_env)

    p_rerun = sub.add_parser("rerun", help="Automatically rerun an experiment from its saved manifest")
    p_rerun.add_argument("run", help="Run directory or manifest.json")
    p_rerun.add_argument("--output-dir", default=None, help="Output runs directory")
    p_rerun.set_defaults(func=_cmd_rerun)

    p_bundle = sub.add_parser("bundle", help="Export or import portable .mlrepro.zip experiment bundles")
    p_bundle.add_argument("action", choices=["export", "import"])
    p_bundle.add_argument("target", help="Run dir (export) or .mlrepro.zip path (import)")
    p_bundle.add_argument("--out", default=None, help="Destination path/directory")
    p_bundle.set_defaults(func=_cmd_bundle)

    p_search = sub.add_parser("search", help="Search and filter runs in a workspace")
    p_search.add_argument("--dir", default="mlrepro_runs")
    p_search.add_argument("--query", default=None)
    p_search.add_argument("--tag", action="append")
    p_search.add_argument("--status", default=None)
    p_search.set_defaults(func=_cmd_search)

    p_ci_init = sub.add_parser("ci-init", help="Generate CI/CD reproducibility workflow (github, gitlab, jenkins)")
    p_ci_init.add_argument("provider", choices=["github", "gitlab", "jenkins"])
    p_ci_init.add_argument("--repo-root", default=".")
    p_ci_init.add_argument("--dir", default="mlrepro_runs")
    p_ci_init.add_argument("--min-score", type=float, default=70.0)
    p_ci_init.set_defaults(func=_cmd_ci_init)

    p_ci_chk = sub.add_parser("ci-check", help="Validate tracked runs against MLRepro CI policy")
    p_ci_chk.add_argument("--dir", default="mlrepro_runs")
    p_ci_chk.add_argument("--min-score", type=float, default=70.0)
    p_ci_chk.add_argument("--require-runs", action="store_true")
    p_ci_chk.set_defaults(func=_cmd_ci_check)

    p_srv = sub.add_parser("serve", help="Start lightweight web dashboard and REST API")
    p_srv.add_argument("--dir", default="mlrepro_runs")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
