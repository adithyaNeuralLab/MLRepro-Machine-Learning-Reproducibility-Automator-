"""GPU configuration, driver, CUDA/cuDNN, and device inventory capture."""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import Dict, List, Optional

from .models import GPUConfigRecord, GPUDeviceInfo


def _probe_pynvml(config: GPUConfigRecord) -> Dict[int, GPUDeviceInfo]:
    devices: Dict[int, GPUDeviceInfo] = {}
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            config.detection_sources.append("pynvml")
            driver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver, bytes):
                driver = driver.decode("utf-8", errors="ignore")
            config.driver_version = str(driver)

            if hasattr(pynvml, "nvmlSystemGetCudaDriverVersion_v2"):
                cuda_ver_int = pynvml.nvmlSystemGetCudaDriverVersion_v2()
                major = cuda_ver_int // 1000
                minor = (cuda_ver_int % 1000) // 10
                config.cuda_version = config.cuda_version or f"{major}.{minor}"

            count = pynvml.nvmlDeviceGetCount()
            for idx in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="ignore")
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                uuid = None
                try:
                    raw_uuid = pynvml.nvmlDeviceGetUUID(handle)
                    uuid = (
                        raw_uuid.decode("utf-8", errors="ignore")
                        if isinstance(raw_uuid, bytes)
                        else str(raw_uuid)
                    )
                except Exception:
                    pass
                devices[idx] = GPUDeviceInfo(
                    index=idx,
                    name=str(name),
                    backend="cuda",
                    total_memory_mb=round(mem.total / (1024**2), 2),
                    uuid=uuid,
                )
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass
    return devices


def _probe_nvidia_smi(config: GPUConfigRecord) -> Dict[int, GPUDeviceInfo]:
    devices: Dict[int, GPUDeviceInfo] = {}
    smi = shutil.which("nvidia-smi")
    if not smi:
        return devices
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,memory.total,driver_version,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return devices
        config.detection_sources.append("nvidia-smi")
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            idx = int(parts[0])
            name = parts[1]
            mem_mb = float(parts[2]) if parts[2] else None
            if len(parts) >= 4 and parts[3] and not config.driver_version:
                config.driver_version = parts[3]
            uuid = parts[4] if len(parts) >= 5 and parts[4] else None
            devices[idx] = GPUDeviceInfo(
                index=idx,
                name=name,
                backend="cuda",
                total_memory_mb=mem_mb,
                uuid=uuid,
            )
    except Exception:
        pass
    return devices


def _probe_torch(
    config: GPUConfigRecord, devices: Dict[int, GPUDeviceInfo], allow_import: bool
) -> None:
    torch = sys.modules.get("torch")
    if torch is None and allow_import:
        try:
            import torch as _torch  # type: ignore

            torch = _torch
        except Exception:
            torch = None

    if torch is None:
        return

    config.detection_sources.append("torch")
    try:
        cuda_avail = bool(torch.cuda.is_available())
        config.cuda_available = cuda_avail
        if getattr(torch.version, "cuda", None):
            config.cuda_version = str(torch.version.cuda)

        if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
            cudnn_ver = torch.backends.cudnn.version()
            if cudnn_ver is not None:
                config.cudnn_version = str(cudnn_ver)
            config.tf32_cudnn_allowed = getattr(
                torch.backends.cudnn, "allow_tf32", None
            )

        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            config.tf32_matmul_allowed = getattr(
                torch.backends.cuda.matmul, "allow_tf32", None
            )

        if hasattr(torch.backends, "mps"):
            try:
                config.mps_available = bool(torch.backends.mps.is_available())
            except Exception:
                pass

        if cuda_avail:
            count = torch.cuda.device_count()
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                existing = devices.get(idx)
                mem_mb = round(props.total_memory / (1024**2), 2)
                cc = f"{props.major}.{props.minor}"
                if existing is None:
                    devices[idx] = GPUDeviceInfo(
                        index=idx,
                        name=props.name,
                        backend="cuda",
                        total_memory_mb=mem_mb,
                        compute_capability=cc,
                        multi_processor_count=props.multi_processor_count,
                    )
                else:
                    existing.name = existing.name or props.name
                    existing.total_memory_mb = existing.total_memory_mb or mem_mb
                    existing.compute_capability = cc
                    existing.multi_processor_count = props.multi_processor_count
        elif config.mps_available and not devices:
            devices[0] = GPUDeviceInfo(
                index=0,
                name="Apple MPS GPU",
                backend="mps",
            )
    except Exception:
        pass


def _probe_tensorflow(config: GPUConfigRecord, allow_import: bool) -> None:
    tf = sys.modules.get("tensorflow")
    if tf is None and allow_import:
        try:
            import tensorflow as _tf  # type: ignore

            tf = _tf
        except Exception:
            tf = None
    if tf is None:
        return
    try:
        gpus = tf.config.list_physical_devices("GPU")
        config.tf_gpu_count = len(gpus)
        if "tensorflow" not in config.detection_sources:
            config.detection_sources.append("tensorflow")
    except Exception:
        pass


def capture_gpu_config(
    probe_torch: bool = False,
    probe_tensorflow: bool = False,
) -> GPUConfigRecord:
    """Capture GPU availability, driver/CUDA/cuDNN versions, and device inventory."""
    config = GPUConfigRecord()
    devices = _probe_pynvml(config)
    if not devices:
        devices = _probe_nvidia_smi(config)

    _probe_torch(config, devices, allow_import=probe_torch)
    _probe_tensorflow(config, allow_import=probe_tensorflow)

    ordered: List[GPUDeviceInfo] = [devices[k] for k in sorted(devices.keys())]
    config.devices = ordered
    config.gpu_count = len(ordered)
    if config.gpu_count > 0 and any(d.backend == "cuda" for d in ordered):
        config.cuda_available = True
    return config
