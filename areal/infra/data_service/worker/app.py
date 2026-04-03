"""DataWorker FastAPI app with per-dataset prefetch and locking."""

from __future__ import annotations

import asyncio
import pickle
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.dataset import get_custom_dataset
from areal.infra.data_service.types import (
    FetchBatchResponse,
    WorkerEpochResetRequest,
    WorkerFetchBatchBulkRequest,
    WorkerLoadDatasetRequest,
    WorkerStateLoadRequest,
    WorkerStateSaveRequest,
    WorkerUnloadDatasetRequest,
)
from areal.infra.data_service.worker.config import DataWorkerConfig
from areal.infra.data_service.worker.prefetch import PrefetchBuffer
from areal.infra.rpc.serialization import serialize_value
from areal.utils import logging, seeding
from areal.utils.dataloader import EvalDistributedSampler
from areal.utils.hf_utils import load_hf_processor_and_tokenizer

logger = logging.getLogger("DataWorker")


def _identity_collate(samples: list[Any]) -> list[Any]:
    return samples


@dataclass
class _DatasetState:
    dataset_id: str
    dataloader: Any
    sampler: DistributedSampler | None
    data_iter: Iterator
    epoch: int
    exhausted: bool
    seed: int
    prefetch: PrefetchBuffer
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def create_worker_app(config: DataWorkerConfig) -> FastAPI:
    datasets: dict[str, _DatasetState] = {}

    @asynccontextmanager
    async def lifespan(app: Any):
        app.state.config = config
        app.state.datasets = datasets
        try:
            yield
        finally:
            for state in datasets.values():
                state.prefetch.stop()
            datasets.clear()

    app = FastAPI(title="AReaL Data Worker", lifespan=lifespan)

    def _require_dataset(dataset_id: str) -> _DatasetState:
        state = datasets.get(dataset_id)
        if state is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown dataset_id: {dataset_id}"
            )
        return state

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "rank": config.rank,
            "datasets": len(datasets),
        }

    @app.post("/datasets/load")
    async def load_dataset(body: WorkerLoadDatasetRequest):
        if body.dataset_id in datasets:
            raise HTTPException(
                status_code=409,
                detail=f"Dataset {body.dataset_id} is already loaded",
            )

        tokenizer = None
        processor = None
        if body.tokenizer_or_processor_path:
            processor, tokenizer = load_hf_processor_and_tokenizer(
                body.tokenizer_or_processor_path
            )

        seeding.set_random_seed(body.seed, key=f"data_worker_{config.rank}")

        from areal.api.cli_args import TrainDatasetConfig

        dataset_config = TrainDatasetConfig(
            path=body.dataset_path,
            type=body.dataset_type,
            batch_size=1,
            max_length=body.max_length,
        )
        dataset = get_custom_dataset(
            split=body.split,
            dataset_config=dataset_config,
            tokenizer=tokenizer,
            processor=processor,
            **body.dataset_kwargs,
        )

        sampler_cls = DistributedSampler if body.drop_last else EvalDistributedSampler
        sampler = sampler_cls(
            dataset,
            num_replicas=config.world_size,
            rank=config.rank,
            shuffle=body.shuffle,
            drop_last=body.drop_last,
        )

        dataloader = StatefulDataLoader(
            dataset,
            batch_size=1,
            num_workers=config.dataloader_num_workers,
            sampler=sampler,
            drop_last=False,
            collate_fn=_identity_collate,
        )
        data_iter = iter(dataloader)

        prefetch = PrefetchBuffer(capacity=config.prefetch_batches)
        prefetch.start(data_iter, body.dataset_id)

        datasets[body.dataset_id] = _DatasetState(
            dataset_id=body.dataset_id,
            dataloader=dataloader,
            sampler=sampler,
            data_iter=data_iter,
            epoch=0,
            exhausted=False,
            seed=body.seed,
            prefetch=prefetch,
        )

        return {
            "status": "ok",
            "dataset_size": sampler.num_samples,
            "steps_per_epoch": len(dataloader),
        }

    @app.post("/datasets/unload")
    async def unload_dataset(body: WorkerUnloadDatasetRequest):
        state = _require_dataset(body.dataset_id)
        async with state.lock:
            state.prefetch.stop()
            del datasets[body.dataset_id]
        return {"status": "ok"}

    @app.post("/fetch_batch_bulk")
    async def fetch_batch_bulk(body: WorkerFetchBatchBulkRequest):
        state = _require_dataset(body.dataset_id)
        items: list[dict] = []
        async with state.lock:
            for request_id in body.request_ids:
                data: Any = None
                if not state.exhausted:
                    batch = await state.prefetch.get()
                    if batch is None:
                        state.exhausted = True
                    else:
                        data = serialize_value(batch)

                resp = FetchBatchResponse(
                    batch_id=request_id,
                    epoch=state.epoch,
                    exhausted=state.exhausted,
                    data=data,
                ).model_dump()
                items.append(resp)
        return {"items": items}

    @app.post("/epoch/reset")
    async def reset_epoch(body: WorkerEpochResetRequest):
        state = _require_dataset(body.dataset_id)
        async with state.lock:
            state.prefetch.stop()

            seeding.set_random_seed(state.seed, key=f"data_worker_{config.rank}")
            state.epoch = body.epoch
            state.exhausted = False
            if state.sampler is not None:
                state.sampler.set_epoch(body.epoch)
            state.data_iter = iter(state.dataloader)
            state.prefetch.start(state.data_iter, state.dataset_id)
        return {"status": "ok", "epoch": state.epoch}

    @app.post("/state/save")
    async def save_state(body: WorkerStateSaveRequest):
        state = _require_dataset(body.dataset_id)
        async with state.lock:
            state.prefetch.stop()

            save_dir = Path(body.path)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"worker_{config.rank}.pkl"

            with save_path.open("wb") as f:
                pickle.dump(state.dataloader.state_dict(), f)

            state.data_iter = iter(state.dataloader)
            state.prefetch.start(state.data_iter, state.dataset_id)

        return {"status": "ok", "path": str(save_path)}

    @app.post("/state/load")
    async def load_state(body: WorkerStateLoadRequest):
        state = _require_dataset(body.dataset_id)
        async with state.lock:
            state.prefetch.stop()

            load_path = Path(body.path) / f"worker_{config.rank}.pkl"
            if not load_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"State file not found: {load_path}",
                )

            with load_path.open("rb") as f:
                state_dict = pickle.load(f)
            state.dataloader.load_state_dict(state_dict)

            state.exhausted = False
            state.data_iter = iter(state.dataloader)
            state.prefetch.start(state.data_iter, state.dataset_id)

        return {"status": "ok", "path": str(load_path)}

    @app.delete("/data/clear")
    async def clear_data():
        return {"status": "ok", "tensor_shards": 0}

    return app
