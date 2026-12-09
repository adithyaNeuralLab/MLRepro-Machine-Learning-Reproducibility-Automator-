"""Project workspaces, search/filtering, RBAC, and portable experiment bundle sharing."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROLE_PERMISSIONS = {
    "viewer": {"read", "export", "search"},
    "editor": {"read", "export", "search", "create", "tag", "rerun"},
    "admin": {"read", "export", "search", "create", "tag", "rerun", "delete", "manage_users"},
}


@dataclass
class WorkspaceConfig:
    """Project-level workspace metadata and RBAC member map."""

    project_name: str
    runs_dir: str = "mlrepro_runs"
    members: Dict[str, str] = field(default_factory=dict)  # username -> role


class WorkspaceManager:
    """Manages project workspaces, RBAC checks, experiment search/filtering, and portable bundles."""

    def __init__(self, root_dir: Path | str, project_name: str = "default") -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root_dir / "workspace.json"
        if self.meta_path.is_file():
            raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.config = WorkspaceConfig(**raw)
        else:
            self.config = WorkspaceConfig(project_name=project_name, runs_dir=str(self.root_dir))
            self._save_config()

    def _save_config(self) -> None:
        self.meta_path.write_text(
            json.dumps(
                {
                    "project_name": self.config.project_name,
                    "runs_dir": self.config.runs_dir,
                    "members": self.config.members,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def assign_role(self, actor: str, username: str, role: str) -> None:
        if self.config.members and not self.has_permission(actor, "manage_users"):
            raise PermissionError(f"User {actor!r} lacks 'manage_users' permission")
        if role not in ROLE_PERMISSIONS:
            raise ValueError(f"Invalid role {role!r}. Expected one of {tuple(ROLE_PERMISSIONS)}")
        self.config.members[username] = role
        self._save_config()

    def has_permission(self, username: str, permission: str) -> bool:
        if not self.config.members:
            return True
        role = self.config.members.get(username)
        if role is None:
            return False
        return permission in ROLE_PERMISSIONS.get(role, set())

    def require_permission(self, username: str, permission: str) -> None:
        if not self.has_permission(username, permission):
            raise PermissionError(f"User {username!r} does not have permission {permission!r}")

    def list_runs(self) -> List[Dict[str, Any]]:
        runs: List[Dict[str, Any]] = []
        for mf in sorted(self.root_dir.glob("*/manifest.json")):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                data["_run_dir"] = str(mf.parent)
                runs.append(data)
            except Exception:
                continue
        return runs

    def search_runs(
        self,
        query: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        status: Optional[str] = None,
        min_metric: Optional[tuple[str, float]] = None,
        actor: str = "system",
    ) -> List[Dict[str, Any]]:
        """Filter and search tracked experiments by text, tags, status, and metric threshold."""
        if self.config.members and actor != "system":
            self.require_permission(actor, "search")

        matches: List[Dict[str, Any]] = []
        tag_set = set(tags or [])
        q = query.lower() if query else None

        for run in self.list_runs():
            if status and run.get("status") != status:
                continue
            run_tags = set(run.get("tags") or [])
            if tag_set and not tag_set.issubset(run_tags):
                continue
            if min_metric:
                m_key, threshold = min_metric
                summary = run.get("metrics_summary") or {}
                entry = summary.get(m_key) or summary.get(f"eval/{m_key}")
                if not entry or float(entry.get("last", float("-inf"))) < threshold:
                    continue
            if q:
                blob = json.dumps(
                    {
                        "id": run.get("experiment_id"),
                        "name": run.get("name"),
                        "description": run.get("description"),
                        "tags": run.get("tags"),
                        "hyperparameters": run.get("hyperparameters"),
                    }
                ).lower()
                if q not in blob:
                    continue
            matches.append(run)
        return matches

    def add_tags(self, run_dir: Path | str, new_tags: Sequence[str], actor: str = "system") -> List[str]:
        if self.config.members and actor != "system":
            self.require_permission(actor, "tag")
        mf = Path(run_dir) / "manifest.json"
        data = json.loads(mf.read_text(encoding="utf-8"))
        tags = list(dict.fromkeys(list(data.get("tags") or []) + list(new_tags)))
        data["tags"] = tags
        mf.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return tags


def export_experiment_bundle(
    run_dir: Path | str,
    bundle_path: Optional[Path | str] = None,
) -> Path:
    """Package an experiment run directory into a portable ``.mlrepro.zip`` bundle."""
    src = Path(run_dir).resolve()
    if not (src / "manifest.json").is_file():
        raise FileNotFoundError(f"Run directory missing manifest.json: {src}")
    dest = Path(bundle_path) if bundle_path else src.parent / f"{src.name}.mlrepro.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(p for p in src.rglob("*") if p.is_file()):
            zf.write(file_path, arcname=file_path.relative_to(src).as_posix())
    return dest


def import_experiment_bundle(
    bundle_path: Path | str,
    target_runs_dir: Path | str,
    run_name: Optional[str] = None,
) -> Path:
    """Extract a portable ``.mlrepro.zip`` bundle safely into ``target_runs_dir``."""
    src = Path(bundle_path)
    base = Path(target_runs_dir).resolve()
    folder_name = run_name or src.name.replace(".mlrepro.zip", "").replace(".zip", "")
    dest = base / folder_name
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src, "r") as zf:
        for member in zf.infolist():
            member_path = (dest / member.filename).resolve()
            if not str(member_path).startswith(str(dest)):
                raise ValueError(f"Unsafe archive entry path: {member.filename}")
        zf.extractall(dest)
    return dest
