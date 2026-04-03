"""Performance tests for the data service prefetch buffer and worker."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from areal.infra.data_service.worker.app import create_worker_app
from areal.infra.data_service.worker.config import DataWorkerConfig
from areal.infra.data_service.worker.prefetch import PrefetchBuffer


class _SlowIterator:
    """Iterator that sleeps for a given duration per item."""

    def __init__(self, items: list[Any], delay: float):
        self._items = iter(items)
        self._delay = delay

    def __iter__(self) -> Iterator:
        return self

    def __next__(self) -> Any:
        time.sleep(self._delay)
        return next(self._items)


DATASET_ID = "perf-test"
WORKER_CONFIG = DataWorkerConfig(
    host="127.0.0.1",
    port=0,
    rank=0,
    world_size=1,
    prefetch_batches=4,
    dataloader_num_workers=0,
)


def _make_mock_dataset(n: int):
    from datasets import Dataset

    return Dataset.from_dict(
        {"text": [f"sample_{i}" for i in range(n)], "label": list(range(n))}
    )


def _load_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset_id": DATASET_ID,
        "dataset_path": "test/dataset",
        "dataset_type": "rl",
        "batch_size": 1,
        "seed": 42,
        "shuffle": False,
    }
    payload.update(overrides)
    return payload


@pytest.mark.asyncio
class TestPrefetchBufferPerformance:
    async def test_throughput_for_in_memory_data(self):
        n = 1000
        data = list(range(n))

        buffer = PrefetchBuffer(capacity=8)
        buffer.start(iter(data), "throughput-test")
        t0 = time.perf_counter()
        consumed = 0
        while True:
            item = await buffer.get()
            if item is None:
                break
            consumed += 1
        elapsed = time.perf_counter() - t0
        buffer.stop()

        assert consumed == n
        per_item_ms = (elapsed / n) * 1000
        assert per_item_ms < 5.0, (
            f"Prefetch buffer: {per_item_ms:.1f}ms per item "
            f"(expected < 5ms; HTTP fetch adds ~10-50ms so buffer overhead "
            f"should be negligible in comparison)"
        )

    async def test_prefetch_hides_producer_latency(self):
        n = 10
        per_item_delay = 0.05
        items = list(range(n))

        slow_iter = _SlowIterator(items, delay=per_item_delay)
        buffer = PrefetchBuffer(capacity=4)
        buffer.start(slow_iter, "latency-test")

        await asyncio.sleep(per_item_delay * 6)

        buffered_get_times: list[float] = []
        consumed = 0
        while True:
            t0 = time.perf_counter()
            item = await buffer.get()
            buffered_get_times.append(time.perf_counter() - t0)
            if item is None:
                break
            consumed += 1

        buffer.stop()
        assert consumed == n

        instant_gets = sum(1 for t in buffered_get_times[:4] if t < 0.02)
        assert instant_gets >= 3, (
            f"After warmup, first 4 gets should be near-instant (< 20ms) "
            f"because the buffer pre-filled them. "
            f"Got {instant_gets}/4 instant. Times: "
            f"{[f'{t * 1000:.1f}ms' for t in buffered_get_times[:4]]}"
        )

    async def test_higher_capacity_does_not_degrade(self):
        n = 2000
        data = list(range(n))

        results: dict[int, float] = {}
        for capacity in (1, 4, 16):
            buffer = PrefetchBuffer(capacity=capacity)
            buffer.start(iter(data), f"cap-{capacity}")
            t0 = time.perf_counter()
            consumed = 0
            while True:
                item = await buffer.get()
                if item is None:
                    break
                consumed += 1
            elapsed = time.perf_counter() - t0
            buffer.stop()
            assert consumed == n
            results[capacity] = elapsed

        assert results[16] < results[1] * 3, (
            f"capacity=16 took {results[16]:.3f}s vs capacity=1 at {results[1]:.3f}s. "
            f"Higher capacity should not cause significant degradation."
        )


@pytest.mark.asyncio
class TestWorkerFetchPerformance:
    async def test_bulk_fetch_throughput(self):
        n = 100
        with (
            patch("areal.infra.data_service.worker.app.get_custom_dataset") as mock_get,
            patch(
                "areal.infra.data_service.worker.app.load_hf_processor_and_tokenizer"
            ) as mock_load,
        ):
            mock_get.return_value = _make_mock_dataset(n)
            mock_load.return_value = (None, None)

            app = create_worker_app(WORKER_CONFIG)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                resp = await client.post("/datasets/load", json=_load_payload())
                assert resp.status_code == 200

                batch_size = 10
                t0 = time.perf_counter()
                total_fetched = 0
                while total_fetched < n:
                    want = min(batch_size, n - total_fetched)
                    request_ids = [f"req-{total_fetched + i}" for i in range(want)]
                    resp = await client.post(
                        "/fetch_batch_bulk",
                        json={
                            "dataset_id": DATASET_ID,
                            "request_ids": request_ids,
                        },
                    )
                    assert resp.status_code == 200
                    items = resp.json()["items"]
                    non_exhausted = sum(1 for it in items if it["data"] is not None)
                    total_fetched += non_exhausted
                    if non_exhausted == 0:
                        break
                elapsed = time.perf_counter() - t0

        assert total_fetched == n
        per_item_ms = (elapsed / n) * 1000
        assert per_item_ms < 50, (
            f"Worker bulk fetch: {per_item_ms:.1f}ms per item "
            f"(expected < 50ms for in-memory mock data via ASGI)"
        )

    async def test_single_large_bulk_fetch(self):
        n = 50
        with (
            patch("areal.infra.data_service.worker.app.get_custom_dataset") as mock_get,
            patch(
                "areal.infra.data_service.worker.app.load_hf_processor_and_tokenizer"
            ) as mock_load,
        ):
            mock_get.return_value = _make_mock_dataset(n)
            mock_load.return_value = (None, None)

            app = create_worker_app(WORKER_CONFIG)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                resp = await client.post("/datasets/load", json=_load_payload())
                assert resp.status_code == 200

                request_ids = [f"req-{i}" for i in range(n)]
                t0 = time.perf_counter()
                resp = await client.post(
                    "/fetch_batch_bulk",
                    json={
                        "dataset_id": DATASET_ID,
                        "request_ids": request_ids,
                    },
                )
                elapsed = time.perf_counter() - t0

                assert resp.status_code == 200
                items = resp.json()["items"]
                non_null = sum(1 for it in items if it["data"] is not None)

        assert non_null == n
        assert elapsed < 5.0, (
            f"Single bulk fetch of {n} items took {elapsed:.2f}s (expected < 5s)"
        )

    async def test_prefetch_vs_no_prefetch(self):
        n = 50
        results: dict[str, float] = {}

        for label, prefetch_batches in [("prefetch_1", 1), ("prefetch_4", 4)]:
            config = DataWorkerConfig(
                host="127.0.0.1",
                port=0,
                rank=0,
                world_size=1,
                prefetch_batches=prefetch_batches,
                dataloader_num_workers=0,
            )
            with (
                patch(
                    "areal.infra.data_service.worker.app.get_custom_dataset"
                ) as mock_get,
                patch(
                    "areal.infra.data_service.worker.app.load_hf_processor_and_tokenizer"
                ) as mock_load,
            ):
                mock_get.return_value = _make_mock_dataset(n)
                mock_load.return_value = (None, None)

                app = create_worker_app(config)
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    resp = await client.post("/datasets/load", json=_load_payload())
                    assert resp.status_code == 200

                    t0 = time.perf_counter()
                    fetched = 0
                    while fetched < n:
                        request_ids = [f"req-{fetched + i}" for i in range(5)]
                        resp = await client.post(
                            "/fetch_batch_bulk",
                            json={
                                "dataset_id": DATASET_ID,
                                "request_ids": request_ids,
                            },
                        )
                        assert resp.status_code == 200
                        got = sum(
                            1 for it in resp.json()["items"] if it["data"] is not None
                        )
                        fetched += got
                        if got == 0:
                            break
                    elapsed = time.perf_counter() - t0
                    results[label] = elapsed

        assert results["prefetch_4"] <= results["prefetch_1"] * 2.0, (
            f"prefetch_4={results['prefetch_4']:.3f}s vs "
            f"prefetch_1={results['prefetch_1']:.3f}s. "
            f"Higher prefetch capacity should not add >2x overhead."
        )
