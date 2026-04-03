"""Per-dataset prefetch buffer backed by a dedicated thread."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)


class PrefetchBuffer:
    """Dedicated-thread prefetch: fills a queue independently of the event loop."""

    def __init__(self, capacity: int = 2):
        self._capacity = capacity
        self._queue: queue.Queue = queue.Queue(maxsize=capacity)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self, data_iter: Iterator, dataset_id: str):
        self._stop_event.clear()
        self._queue = queue.Queue(maxsize=self._capacity)
        self._thread = threading.Thread(
            target=self._run, args=(data_iter, dataset_id), daemon=True
        )
        self._thread.start()

    def _run(self, data_iter: Iterator, dataset_id: str):
        try:
            while not self._stop_event.is_set():
                try:
                    batch = next(data_iter)
                except StopIteration:
                    self._put_interruptible(None)
                    break
                self._put_interruptible(batch)
        except Exception:
            logger.exception("Prefetch error for dataset %s", dataset_id)

    def _put_interruptible(self, item: Any) -> None:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    async def get(self) -> Any | None:
        while not self._stop_event.is_set():
            try:
                return self._queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
        return None

    def stop(self):
        self._stop_event.set()
        self._drain()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        self._drain()

    def _drain(self):
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
