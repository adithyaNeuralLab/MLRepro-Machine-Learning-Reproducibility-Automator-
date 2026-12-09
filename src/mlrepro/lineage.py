"""Experiment versioning, DAG lineage tracking, and Git snapshot/tag utilities."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import to_json_safe


@dataclass
class LineageNode:
    node_id: str
    kind: str  # dataset | code | config | pipeline | experiment | checkpoint | evaluation
    label: str
    digest: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LineageEdge:
    source: str
    target: str
    relation: str


class LineageGraph:
    """Directed acyclic lineage graph connecting data, code, configs, pipelines, models, and metrics."""

    def __init__(self) -> None:
        self.nodes: Dict[str, LineageNode] = {}
        self.edges: List[LineageEdge] = []

    def add_node(
        self,
        node_id: str,
        kind: str,
        label: str,
        digest: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LineageNode:
        node = LineageNode(
            node_id=node_id,
            kind=kind,
            label=label,
            digest=digest,
            metadata=dict(metadata or {}),
        )
        self.nodes[node_id] = node
        return node

    def link(self, source_id: str, target_id: str, relation: str = "used_by") -> None:
        edge = LineageEdge(source=source_id, target=target_id, relation=relation)
        if edge not in self.edges:
            self.edges.append(edge)

    @classmethod
    def from_manifest(
        cls,
        manifest: Dict[str, Any],
        parent_experiment_id: Optional[str] = None,
        preprocessing_steps: Optional[List[str]] = None,
        config_files: Optional[List[str]] = None,
    ) -> "LineageGraph":
        graph = cls()
        exp_id = str(manifest.get("experiment_id", "experiment"))
        exp_node = f"exp:{exp_id}"
        graph.add_node(
            exp_node,
            kind="experiment",
            label=str(manifest.get("name", exp_id)),
            metadata={"status": manifest.get("status")},
        )

        if parent_experiment_id:
            p_node = f"exp:{parent_experiment_id}"
            graph.add_node(p_node, kind="experiment", label=parent_experiment_id)
            graph.link(p_node, exp_node, relation="derived_from")

        for ds in manifest.get("datasets") or []:
            ds_id = f"dataset:{ds.get('name')}:{ds.get('version')}"
            graph.add_node(ds_id, kind="dataset", label=str(ds.get("name")), digest=ds.get("digest"))
            graph.link(ds_id, exp_node, relation="input_to")

        git = (manifest.get("environment") or {}).get("git") or {}
        if git.get("is_git_repo") and git.get("commit"):
            code_id = f"code:{git['commit'][:12]}"
            graph.add_node(code_id, kind="code", label=str(git.get("branch") or "HEAD"), digest=git.get("commit"))
            graph.link(code_id, exp_node, relation="executed_by")

        for cfg in config_files or []:
            cfg_id = f"config:{cfg}"
            graph.add_node(cfg_id, kind="config", label=cfg)
            graph.link(cfg_id, exp_node, relation="configured_by")

        for step in preprocessing_steps or []:
            pipe_id = f"pipeline:{step}"
            graph.add_node(pipe_id, kind="pipeline", label=step)
            graph.link(pipe_id, exp_node, relation="preprocessed_by")

        for idx, ckpt in enumerate(manifest.get("checkpoints") or []):
            ck_id = f"checkpoint:{idx}:{Path(str(ckpt.get('path', 'ckpt'))).name}"
            graph.add_node(ck_id, kind="checkpoint", label=Path(str(ckpt.get("path", "ckpt"))).name, digest=ckpt.get("digest"))
            graph.link(exp_node, ck_id, relation="produced")

        if manifest.get("metrics_summary"):
            eval_id = f"eval:{exp_id}"
            graph.add_node(eval_id, kind="evaluation", label="evaluation_metrics", metadata=manifest["metrics_summary"])
            graph.link(exp_node, eval_id, relation="evaluated_as")

        return graph

    def to_dict(self) -> Dict[str, Any]:
        return to_json_safe(
            {
                "nodes": [asdict(n) for n in self.nodes.values()],
                "edges": [asdict(e) for e in self.edges],
            }
        )

    def save(self, path: Path | str) -> Path:
        dest = Path(path)
        dest.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return dest


def capture_git_extended(cwd: Optional[Path | str] = None, max_commits: int = 5) -> Dict[str, Any]:
    """Capture uncommitted git diff patch and recent commit history."""
    repo = Path(cwd) if cwd else Path.cwd()
    result: Dict[str, Any] = {"diff_patch": "", "recent_commits": []}
    try:
        diff = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if diff.returncode == 0:
            result["diff_patch"] = diff.stdout[:20000]

        log = subprocess.run(
            ["git", "log", f"-n{max_commits}", "--oneline"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if log.returncode == 0 and log.stdout.strip():
            result["recent_commits"] = log.stdout.strip().splitlines()
    except Exception:
        pass
    return result


def create_experiment_git_tag(
    experiment_id: str,
    cwd: Optional[Path | str] = None,
    prefix: str = "mlrepro",
    message: Optional[str] = None,
) -> Optional[str]:
    """Create an annotated local Git tag ``<prefix>/<experiment_id>`` on HEAD."""
    repo = Path(cwd) if cwd else Path.cwd()
    tag_name = f"{prefix}/{experiment_id}"
    msg = message or f"MLRepro experiment {experiment_id} at {datetime.now(timezone.utc).isoformat()}"
    try:
        proc = subprocess.run(
            ["git", "tag", "-a", tag_name, "-m", msg],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            return tag_name
    except Exception:
        pass
    return None
