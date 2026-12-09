"""Environment, library version, CPU/RAM, and Git state capture."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .models import EnvironmentRecord, GitInfo

DEFAULT_KEY_LIBRARIES: tuple[str, ...] = (
    "mlrepro",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "keras",
    "jax",
    "transformers",
    "accelerate",
    "datasets",
    "xgboost",
    "lightgbm",
    "catboost",
    "optuna",
    "pillow",
    "opencv-python",
)

SAFE_ENV_VARS: tuple[str, ...] = (
    "PYTHONHASHSEED",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
    "TF_DETERMINISTIC_OPS",
    "TF_CUDNN_DETERMINISTIC",
    "PYTORCH_CUDA_ALLOC_CONF",
)


def _get_distribution_version(name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def get_installed_packages() -> Dict[str, str]:
    """Return a sorted mapping of installed Python distribution names to versions."""
    packages: Dict[str, str] = {}
    try:
        for dist in importlib_metadata.distributions():
            name = dist.metadata.get("Name") if dist.metadata else None
            if name and dist.version:
                packages[name] = dist.version
    except Exception:
        pass
    return dict(sorted(packages.items(), key=lambda item: item[0].lower()))


def _get_cpu_and_ram() -> tuple[Optional[int], Optional[int], Optional[float]]:
    logical = os.cpu_count()
    physical: Optional[int] = None
    ram_gb: Optional[float] = None

    try:
        import psutil  # type: ignore

        logical = psutil.cpu_count(logical=True) or logical
        physical = psutil.cpu_count(logical=False)
        ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
        return logical, physical, ram_gb
    except Exception:
        pass

    # Standard-library fallbacks when psutil is not installed.
    try:
        if os.name == "posix" and hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                ram_gb = round((pages * page_size) / (1024**3), 2)
        elif os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
    except Exception:
        pass

    return logical, physical, ram_gb


def _run_git(args: Sequence[str], cwd: Path) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        return None
    return None


def capture_git_info(cwd: Optional[Path | str] = None) -> GitInfo:
    """Capture Git commit, branch, dirty status, and origin URL if inside a repo."""
    repo_dir = Path(cwd) if cwd else Path.cwd()
    inside = _run_git(["rev-parse", "--is-inside-work-tree"], repo_dir)
    if inside != "true":
        return GitInfo(is_git_repo=False)

    commit = _run_git(["rev-parse", "HEAD"], repo_dir)
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_dir)
    remote = _run_git(["config", "--get", "remote.origin.url"], repo_dir)
    status_out = _run_git(["status", "--porcelain"], repo_dir)

    dirty_files: List[str] = []
    if status_out:
        dirty_files = [line.strip() for line in status_out.splitlines() if line.strip()]

    return GitInfo(
        is_git_repo=True,
        commit=commit,
        branch=branch,
        is_dirty=bool(dirty_files),
        remote_url=remote,
        dirty_files=dirty_files[:50],
    )


def capture_environment(
    working_dir: Optional[Path | str] = None,
    extra_libraries: Sequence[str] = (),
    include_all_packages: bool = True,
) -> EnvironmentRecord:
    """Collect Python runtime, OS, CPU/RAM, Git state, and installed libraries."""
    cwd = Path(working_dir).resolve() if working_dir else Path.cwd().resolve()
    logical_cpus, physical_cpus, total_ram_gb = _get_cpu_and_ram()

    all_packages = get_installed_packages() if include_all_packages else {}
    lower_pkg_map = {k.lower(): v for k, v in all_packages.items()}

    key_libs: Dict[str, Optional[str]] = {}
    for lib in list(DEFAULT_KEY_LIBRARIES) + list(extra_libraries):
        ver = lower_pkg_map.get(lib.lower())
        if ver is None:
            ver = _get_distribution_version(lib)
        if ver is not None or lib in DEFAULT_KEY_LIBRARIES:
            key_libs[lib] = ver

    env_vars = {
        key: os.environ[key]
        for key in SAFE_ENV_VARS
        if key in os.environ and os.environ[key] != ""
    }

    return EnvironmentRecord(
        python_version=platform.python_version(),
        python_executable=sys.executable,
        os_name=platform.system(),
        os_release=platform.release(),
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        hostname=socket.gethostname(),
        working_directory=str(cwd),
        command=list(sys.argv),
        cpu_count_logical=logical_cpus,
        cpu_count_physical=physical_cpus,
        total_ram_gb=total_ram_gb,
        key_libraries=key_libs,
        installed_packages=all_packages,
        git=capture_git_info(cwd),
        env_vars=env_vars,
    )
