"""Evaluation and training metrics tracking and summarization."""

from __future__ import annotations

import queue
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .models import MetricEntry


def coerce_float(value: Any) -> float:
    """Convert Python, NumPy, or PyTorch scalar values into a plain Python float."""
    if isinstance(value, bool):
        raise TypeError("Metric value cannot be a boolean")
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    return float(value)


class MetricLogger:
    """Thread-safe-friendly container for metric history and summary stats."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.entries: List[MetricEntry] = []
        self.summary: Dict[str, Dict[str, Any]] = {}

    def log(
        self,
        name: str,
        value: Any,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        split: str = "train",
        elapsed_seconds: Optional[float] = None,
    ) -> MetricEntry:
        """Record a single metric value and update its running summary."""
        numeric = coerce_float(value)
        entry = MetricEntry(
            name=name,
            value=numeric,
            step=step,
            epoch=epoch,
            split=split,
            timestamp=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=elapsed_seconds,
        )
        with self._lock:
            self.entries.append(entry)

            key = f"{split}/{name}" if split else name
            stats = self.summary.get(key)
            if stats is None:
                self.summary[key] = {
                    "name": name,
                    "split": split,
                    "last": numeric,
                    "min": numeric,
                    "max": numeric,
                    "count": 1,
                    "last_step": step,
                    "last_epoch": epoch,
                }
            else:
                stats["last"] = numeric
                if numeric < stats["min"]:
                    stats["min"] = numeric
                if numeric > stats["max"]:
                    stats["max"] = numeric
                stats["count"] += 1
                if step is not None:
                    stats["last_step"] = step
                if epoch is not None:
                    stats["last_epoch"] = epoch

        return entry

    def log_dict(
        self,
        metrics: Dict[str, Any],
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        split: str = "train",
        elapsed_seconds: Optional[float] = None,
    ) -> List[MetricEntry]:
        """Record a dictionary of metrics at once."""
        recorded: List[MetricEntry] = []
        for k, v in metrics.items():
            recorded.append(
                self.log(
                    name=str(k),
                    value=v,
                    step=step,
                    epoch=epoch,
                    split=split,
                    elapsed_seconds=elapsed_seconds,
                )
            )
        return recorded


class AsyncMetricBuffer:
    """Non-blocking background queue that flushes metric events to a MetricLogger."""

    def __init__(self, logger: MetricLogger) -> None:
        self._logger = logger
        self._queue: queue.Queue[Optional[Tuple[str, Any, Optional[int], Optional[int], str, Optional[float]]]] = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._worker, name="mlrepro-metric-buf", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                name, value, step, epoch, split, elapsed = item
                self._logger.log(name, value, step=step, epoch=epoch, split=split, elapsed_seconds=elapsed)
            finally:
                self._queue.task_done()

    def enqueue(
        self,
        name: str,
        value: Any,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        split: str = "train",
        elapsed_seconds: Optional[float] = None,
    ) -> None:
        if self._thread is None or not self._thread.is_alive():
            self.start()
        self._queue.put((name, value, step, epoch, split, elapsed_seconds))

    def flush_and_stop(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)
            self._queue.join()
            self._thread.join(timeout=2.0)
        self._thread = None
