"""Background hardware utilization sampler (CPU, RAM, process RSS, GPU)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from .models import HardwareSample, HardwareSummary


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 2) if values else None


def _max(values: List[float]) -> Optional[float]:
    return round(max(values), 2) if values else None


class HardwareMonitor:
    """Daemon thread that periodically samples CPU, RAM, and GPU utilization."""

    def __init__(
        self,
        interval_seconds: float = 1.0,
        max_samples: int = 2000,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.interval_seconds = float(interval_seconds)
        self.max_samples = int(max_samples)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._samples: List[HardwareSample] = []
        self._start_monotonic: Optional[float] = None

        self._psutil = None
        self._process = None
        self._nvml = None
        self._nvml_handles: List[Any] = []
        self._nvidia_smi_path = shutil.which("nvidia-smi")

    def _init_backends(self) -> None:
        try:
            import psutil  # type: ignore

            self._psutil = psutil
            self._process = psutil.Process(os.getpid())
            # Prime cpu_percent so subsequent readings are non-zero.
            psutil.cpu_percent(interval=None)
            self._process.cpu_percent(interval=None)
        except Exception:
            self._psutil = None
            self._process = None

        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            self._nvml_handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)
            ]
            self._nvml = pynvml
        except Exception:
            self._nvml = None
            self._nvml_handles = []

    def _shutdown_backends(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._nvml_handles = []

    def _sample_gpu_nvml(self) -> List[Dict[str, Any]]:
        if self._nvml is None or not self._nvml_handles:
            return []
        per_gpu: List[Dict[str, Any]] = []
        for idx, handle in enumerate(self._nvml_handles):
            entry: Dict[str, Any] = {"index": idx}
            try:
                util = self._nvml.nvmlDeviceGetUtilizationRates(handle)
                entry["utilization_percent"] = float(util.gpu)
            except Exception:
                pass
            try:
                mem = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                entry["memory_used_mb"] = round(mem.used / (1024**2), 2)
                entry["memory_total_mb"] = round(mem.total / (1024**2), 2)
            except Exception:
                pass
            try:
                temp = self._nvml.nvmlDeviceGetTemperature(
                    handle, self._nvml.NVML_TEMPERATURE_GPU
                )
                entry["temperature_c"] = float(temp)
            except Exception:
                pass
            try:
                power_mw = self._nvml.nvmlDeviceGetPowerUsage(handle)
                entry["power_w"] = round(power_mw / 1000.0, 2)
            except Exception:
                pass
            per_gpu.append(entry)
        return per_gpu

    def _sample_gpu_smi(self) -> List[Dict[str, Any]]:
        if not self._nvidia_smi_path:
            return []
        try:
            proc = subprocess.run(
                [
                    self._nvidia_smi_path,
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return []
            per_gpu: List[Dict[str, Any]] = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                entry: Dict[str, Any] = {"index": int(parts[0])}
                for key, raw in (
                    ("utilization_percent", parts[1]),
                    ("memory_used_mb", parts[2]),
                    ("memory_total_mb", parts[3]),
                    ("temperature_c", parts[4] if len(parts) > 4 else ""),
                    ("power_w", parts[5] if len(parts) > 5 else ""),
                ):
                    if raw and raw not in ("[N/A]", "N/A"):
                        try:
                            entry[key] = float(raw)
                        except ValueError:
                            pass
                per_gpu.append(entry)
            return per_gpu
        except Exception:
            return []

    def sample_once(self) -> HardwareSample:
        """Capture a single hardware utilization snapshot immediately."""
        now_wall = time.time()
        elapsed = (
            round(time.monotonic() - self._start_monotonic, 3)
            if self._start_monotonic is not None
            else 0.0
        )

        cpu_pct: Optional[float] = None
        proc_cpu_pct: Optional[float] = None
        ram_used_gb: Optional[float] = None
        ram_pct: Optional[float] = None
        rss_mb: Optional[float] = None

        if self._psutil is not None:
            try:
                cpu_pct = float(self._psutil.cpu_percent(interval=None))
                vm = self._psutil.virtual_memory()
                ram_used_gb = round(vm.used / (1024**3), 3)
                ram_pct = float(vm.percent)
            except Exception:
                pass
            if self._process is not None:
                try:
                    proc_cpu_pct = float(self._process.cpu_percent(interval=None))
                    rss_mb = round(self._process.memory_info().rss / (1024**2), 2)
                except Exception:
                    pass

        per_gpu = self._sample_gpu_nvml()
        if not per_gpu and self._nvidia_smi_path:
            per_gpu = self._sample_gpu_smi()

        gpu_utils = [
            g["utilization_percent"] for g in per_gpu if "utilization_percent" in g
        ]
        gpu_mems_used = [g["memory_used_mb"] for g in per_gpu if "memory_used_mb" in g]
        gpu_mems_total = [
            g["memory_total_mb"] for g in per_gpu if "memory_total_mb" in g
        ]
        gpu_temps = [g["temperature_c"] for g in per_gpu if "temperature_c" in g]
        gpu_powers = [g["power_w"] for g in per_gpu if "power_w" in g]

        sample = HardwareSample(
            timestamp=now_wall,
            elapsed_seconds=elapsed,
            cpu_percent=cpu_pct,
            process_cpu_percent=proc_cpu_pct,
            ram_used_gb=ram_used_gb,
            ram_percent=ram_pct,
            process_rss_mb=rss_mb,
            gpu_utilization_percent=_mean(gpu_utils),
            gpu_memory_used_mb=round(sum(gpu_mems_used), 2) if gpu_mems_used else None,
            gpu_memory_total_mb=round(sum(gpu_mems_total), 2)
            if gpu_mems_total
            else None,
            gpu_temperature_c=_max(gpu_temps),
            gpu_power_w=round(sum(gpu_powers), 2) if gpu_powers else None,
            per_gpu=per_gpu,
        )

        with self._lock:
            if len(self._samples) < self.max_samples:
                self._samples.append(sample)
        return sample

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            self.sample_once()

    def start(self) -> None:
        """Start background hardware sampling."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._start_monotonic = time.monotonic()
        self._init_backends()
        self.sample_once()
        self._thread = threading.Thread(
            target=self._run_loop, name="mlrepro-hw-monitor", daemon=True
        )
        self._thread.start()

    def stop(self) -> HardwareSummary:
        """Stop background sampling and return aggregated hardware summary."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._start_monotonic is not None:
            self.sample_once()
        summary = self.summary()
        self._shutdown_backends()
        return summary

    def summary(self) -> HardwareSummary:
        """Compute aggregate hardware utilization statistics from collected samples."""
        with self._lock:
            samples = list(self._samples)

        cpu_vals = [s.cpu_percent for s in samples if s.cpu_percent is not None]
        ram_pct_vals = [s.ram_percent for s in samples if s.ram_percent is not None]
        ram_gb_vals = [s.ram_used_gb for s in samples if s.ram_used_gb is not None]
        rss_vals = [s.process_rss_mb for s in samples if s.process_rss_mb is not None]
        gpu_util_vals = [
            s.gpu_utilization_percent
            for s in samples
            if s.gpu_utilization_percent is not None
        ]
        gpu_mem_vals = [
            s.gpu_memory_used_mb for s in samples if s.gpu_memory_used_mb is not None
        ]
        gpu_temp_vals = [
            s.gpu_temperature_c for s in samples if s.gpu_temperature_c is not None
        ]
        gpu_power_vals = [s.gpu_power_w for s in samples if s.gpu_power_w is not None]

        torch_peak_mb: Optional[float] = None
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    peaks = [
                        torch.cuda.max_memory_allocated(i) / (1024**2)
                        for i in range(torch.cuda.device_count())
                    ]
                    if peaks:
                        torch_peak_mb = round(sum(peaks), 2)
            except Exception:
                pass

        return HardwareSummary(
            sample_count=len(samples),
            sampling_interval_seconds=self.interval_seconds,
            cpu_percent_avg=_mean(cpu_vals),
            cpu_percent_max=_max(cpu_vals),
            ram_percent_avg=_mean(ram_pct_vals),
            ram_percent_max=_max(ram_pct_vals),
            ram_used_gb_max=_max(ram_gb_vals),
            process_rss_mb_max=_max(rss_vals),
            gpu_utilization_avg=_mean(gpu_util_vals),
            gpu_utilization_max=_max(gpu_util_vals),
            gpu_memory_used_mb_max=_max(gpu_mem_vals),
            torch_cuda_peak_memory_mb=torch_peak_mb,
            gpu_temperature_max_c=_max(gpu_temp_vals),
            gpu_power_avg_w=_mean(gpu_power_vals),
            samples=samples,
        )
