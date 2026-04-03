from __future__ import annotations

import time

import pytest

from areal.infra.data_service.worker.prefetch import PrefetchBuffer


class TestPrefetchBuffer:
    @pytest.mark.asyncio
    async def test_start_and_get_returns_items(self):
        buffer = PrefetchBuffer(capacity=2)
        buffer.start(iter([1, 2, 3]), dataset_id="dataset-a")
        assert await buffer.get() == 1
        assert await buffer.get() == 2
        assert await buffer.get() == 3
        assert await buffer.get() is None
        buffer.stop()

    @pytest.mark.asyncio
    async def test_exhaustion_signals_none(self):
        buffer = PrefetchBuffer(capacity=2)
        buffer.start(iter([1]), dataset_id="dataset-a")
        assert await buffer.get() == 1
        assert await buffer.get() is None
        buffer.stop()

    @pytest.mark.asyncio
    async def test_stop_terminates_thread(self):
        buffer = PrefetchBuffer(capacity=2)
        buffer.start(iter(range(100)), dataset_id="dataset-a")
        time.sleep(0.05)
        assert buffer.is_running is True
        buffer.stop()
        assert buffer.is_running is False

    @pytest.mark.asyncio
    async def test_stop_drains_queue(self):
        buffer = PrefetchBuffer(capacity=100)
        buffer.start(iter(range(100)), dataset_id="dataset-a")
        time.sleep(0.05)
        await buffer.get()
        await buffer.get()
        buffer.stop()
        assert buffer._queue.empty() is True

    @pytest.mark.asyncio
    async def test_capacity_limits_buffering(self):
        buffer = PrefetchBuffer(capacity=1)
        buffer.start(iter(range(10)), dataset_id="dataset-a")
        time.sleep(0.05)
        assert buffer._queue.maxsize == 1
        assert buffer._queue.qsize() <= 1
        buffer.stop()

    @pytest.mark.asyncio
    async def test_is_running_tracks_state(self):
        buffer = PrefetchBuffer(capacity=2)
        assert buffer.is_running is False
        buffer.start(iter(range(3)), dataset_id="dataset-a")
        time.sleep(0.01)
        assert buffer.is_running is True
        buffer.stop()
        assert buffer.is_running is False

    @pytest.mark.asyncio
    async def test_thread_fills_buffer_without_requests(self):
        """The thread fills the queue even when no get() calls are made."""
        buffer = PrefetchBuffer(capacity=3)
        buffer.start(iter([10, 20, 30]), dataset_id="dataset-a")
        time.sleep(0.1)
        assert buffer._queue.qsize() >= 2
        buffer.stop()
