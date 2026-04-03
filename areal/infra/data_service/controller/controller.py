"""DataController — orchestrator for the distributed data loading service.

Manages the full lifecycle: create RPCGuard workers → fork DataWorkers,
Router, Gateway → register datasets → serve batches → shutdown.

Follows the same patterns as ``GatewayInferenceController``.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import aiohttp

from areal.api.scheduler_api import Job
from areal.infra.data_service.controller.config import DataServiceConfig
from areal.utils import logging
from areal.utils.network import format_hostport

if TYPE_CHECKING:
    from areal.api.scheduler_api import Scheduler, Worker

logger = logging.getLogger("DataController")


class DataController:
    """Controller for the distributed data loading service.

    API follows ``TrainController`` / ``GatewayInferenceController`` patterns:
    ``__init__(config, scheduler)`` then ``initialize(role, ...)``.
    """

    _GUARD_SUFFIX = "-data"
    _ADMIN_API_KEY = os.environ.get("AREAL_ADMIN_KEY", "areal-data-admin")

    def __init__(
        self,
        config: DataServiceConfig,
        scheduler: Scheduler,
    ) -> None:
        self.config = config
        self.scheduler = scheduler

        self.workers: list[Worker] = []
        self._worker_role: str = ""

        self._gateway_addr: str = ""
        self._router_addr: str = ""
        self._worker_addrs: list[str] = []

        self._service_roles: list[str] = []
        self._forked_services: list[tuple[str, str, int]] = []

        self._admin_api_key: str = self._ADMIN_API_KEY

        self._datasets: dict[str, DatasetHandle] = {}

    # -- Initialize --------------------------------------------------------

    def initialize(
        self,
        role: str,
        dp_size: int = 1,
        **kwargs: Any,
    ) -> None:
        from areal.infra.utils.concurrent import run_async_task

        self._worker_role = role
        run_async_task(self._async_initialize, dp_size, **kwargs)

    async def _async_initialize(
        self,
        dp_size: int,
        **kwargs: Any,
    ) -> None:
        cfg = self.config

        # Use sys.executable as the interpreter; don't mutate cfg.scheduling_spec
        cmd = cfg.scheduling_spec.cmd
        parts = cmd.split("-m", 1)
        if len(parts) == 2:
            module = parts[1].strip()
            guard_cmd = f"{sys.executable} -m {module}"
        else:
            guard_cmd = f"{sys.executable} {cmd}"
        guard_spec = replace(cfg.scheduling_spec, cmd=guard_cmd)

        guard_role = f"{self._worker_role}{self._GUARD_SUFFIX}"

        guard_job = Job(
            replicas=dp_size,
            tasks=[guard_spec for _ in range(dp_size)],
            scheduling_strategy=cfg.scheduling_strategy,
            role=guard_role,
        )

        self.scheduler.create_workers(job=guard_job)
        self._service_roles.append(guard_role)
        guard_workers = self.scheduler.get_workers(role=guard_role)
        self.workers = guard_workers
        logger.info("RPCGuard workers ready: %s", [w.id for w in guard_workers])

        guard_addrs = [
            f"http://{format_hostport(w.ip, int(w.worker_ports[0]))}"
            for w in guard_workers
        ]
        guard_addr_0 = guard_addrs[0]

        try:
            async with aiohttp.ClientSession() as session:
                # Wave 1: Fork all DataWorkers + Router in parallel
                worker_tasks = [
                    self._async_fork_on_guard(
                        session,
                        guard_addrs[rank],
                        "data-worker",
                        rank,
                        [
                            sys.executable,
                            "-m",
                            "areal.infra.data_service.worker",
                            "--rank",
                            str(rank),
                            "--world-size",
                            str(dp_size),
                            "--prefetch-batches",
                            str(cfg.prefetch_batches),
                        ],
                    )
                    for rank in range(dp_size)
                ]
                router_task = self._async_fork_on_guard(
                    session,
                    guard_addr_0,
                    "data-router",
                    0,
                    [
                        sys.executable,
                        "-m",
                        "areal.infra.data_service.router",
                        "--admin-api-key",
                        self._admin_api_key,
                        "--routing-strategy",
                        cfg.routing_strategy,
                    ],
                )

                results = await asyncio.gather(*worker_tasks, router_task)

                for host, port in results[:-1]:
                    self._worker_addrs.append(f"http://{format_hostport(host, port)}")
                router_host, router_port = results[-1]
                self._router_addr = (
                    f"http://{format_hostport(router_host, router_port)}"
                )
                logger.info("DataWorkers: %s", self._worker_addrs)
                logger.info("Router: %s", self._router_addr)

                # Wave 2: Fork Gateway + Register workers with Router
                async def _register_workers() -> None:
                    for worker_addr in self._worker_addrs:
                        async with session.post(
                            f"{self._router_addr}/register",
                            json={"worker_addr": worker_addr},
                            headers={"Authorization": f"Bearer {self._admin_api_key}"},
                            timeout=aiohttp.ClientTimeout(total=5),
                        ) as resp:
                            resp.raise_for_status()
                        logger.info("Registered DataWorker %s in router", worker_addr)

                gw_result, _ = await asyncio.gather(
                    self._async_fork_on_guard(
                        session,
                        guard_addr_0,
                        "data-gateway",
                        0,
                        [
                            sys.executable,
                            "-m",
                            "areal.infra.data_service.gateway",
                            "--admin-api-key",
                            self._admin_api_key,
                            "--router-addr",
                            self._router_addr,
                            "--forward-timeout",
                            str(60.0),
                        ],
                    ),
                    _register_workers(),
                )
                gw_host, gw_port = gw_result
                self._gateway_addr = f"http://{format_hostport(gw_host, gw_port)}"
                logger.info("Gateway: %s", self._gateway_addr)
        except Exception:
            # Rollback: kill forked services and delete scheduler workers
            logger.error(
                "DataController initialization failed, rolling back",
                exc_info=True,
            )
            if self._forked_services:
                await self._async_kill_forked_services(
                    list(reversed(self._forked_services))
                )
                self._forked_services.clear()
            for role in reversed(self._service_roles):
                try:
                    self.scheduler.delete_workers(role=role)
                except Exception:
                    pass
            self._service_roles.clear()
            self.workers.clear()
            self._worker_addrs.clear()
            self._router_addr = ""
            self._gateway_addr = ""
            raise

        logger.info("DataController initialized with %d workers", dp_size)

    # -- Register / Unregister Datasets ------------------------------------

    def register_dataset(
        self,
        dataset_id: str,
        dataset_path: str,
        dataset_type: str,
        dataset_kwargs: dict[str, Any] | None = None,
        tokenizer_or_processor_path: str = "",
        batch_size: int = 32,
        split: str = "train",
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = True,
        max_length: int | None = None,
        collate_fn: Any | None = None,
        experiment_name: str = "",
        trial_name: str = "",
        fileroot: str = "",
        **kwargs: Any,
    ) -> DatasetHandle:
        """Register a dataset with the service.

        POST /v1/datasets/register on Gateway. Returns DatasetHandle that
        duck-types as StatefulDataLoader.
        """

        payload = {
            "dataset_id": dataset_id,
            "dataset_path": dataset_path,
            "dataset_type": dataset_type,
            "split": split,
            "tokenizer_or_processor_path": tokenizer_or_processor_path,
            "seed": seed,
            "max_length": max_length,
            "shuffle": shuffle,
            "drop_last": drop_last,
            "experiment_name": experiment_name,
            "trial_name": trial_name,
            "fileroot": fileroot,
            "dataset_kwargs": dataset_kwargs or {},
        }

        from areal.infra.utils.concurrent import run_async_task

        data = run_async_task(
            self._async_gateway_post,
            "/v1/datasets/register",
            self._admin_api_key,
            payload,
            self.config.setup_timeout,
        )

        # Workers use batch_size=1, so gateway's dataset_size = total samples.
        total_samples = data["dataset_size"]
        num_workers = data["num_workers"]
        if batch_size % num_workers != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be divisible by "
                f"num_workers ({num_workers})"
            )
        if drop_last:
            steps_per_epoch = total_samples // batch_size
        else:
            steps_per_epoch = (total_samples + batch_size - 1) // batch_size

        handle = DatasetHandle(
            controller=self,
            api_key=data["api_key"],
            dataset_id=data["dataset_id"],
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            total_samples=total_samples,
            drop_last=drop_last,
            collate_fn=collate_fn,
            experiment_name=experiment_name,
            trial_name=trial_name,
            fileroot=fileroot,
        )

        self._datasets[data["api_key"]] = handle
        logger.info(
            "Registered dataset %s: total_samples=%d, steps_per_epoch=%d, workers=%d",
            dataset_id,
            total_samples,
            steps_per_epoch,
            data["num_workers"],
        )
        return handle

    def unregister_dataset(self, dataset_id: str) -> None:
        """Unregister a dataset from the service."""
        from areal.infra.utils.concurrent import run_async_task

        run_async_task(
            self._async_gateway_post,
            "/v1/datasets/unregister",
            self._admin_api_key,
            {"dataset_id": dataset_id},
            30,
        )

        to_remove = [
            k for k, v in self._datasets.items() if v._dataset_id == dataset_id
        ]
        for k in to_remove:
            del self._datasets[k]

        logger.info("Unregistered dataset %s", dataset_id)

    # -- Batch cleanup -----------------------------------------------------

    def clear_batches(self) -> None:
        """Clear batch caches and tensor stores on all data workers.

        Called by trainers after each training step, alongside
        ``actor.clear_batches()``, to free memory held by the data
        service instead of relying on TTL-based eviction.
        """
        if not self._worker_addrs:
            return
        from areal.infra.utils.concurrent import run_async_task

        run_async_task(self._async_clear_batches)

    async def _async_clear_batches(self) -> None:
        async def _clear_one(session: aiohttp.ClientSession, addr: str) -> None:
            try:
                async with session.delete(
                    f"{addr}/data/clear",
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    resp.raise_for_status()
            except Exception:
                logger.debug("Failed to clear batches on %s", addr)

        async with aiohttp.ClientSession() as session:
            await asyncio.gather(
                *(_clear_one(session, addr) for addr in self._worker_addrs),
                return_exceptions=True,
            )

    # -- Destroy -----------------------------------------------------------

    def destroy(self) -> None:
        """Shutdown service: unload all datasets, kill services, delete workers."""
        from areal.infra.utils.concurrent import run_async_task

        if self._gateway_addr:
            try:
                run_async_task(
                    self._async_gateway_post,
                    "/v1/shutdown",
                    self._admin_api_key,
                    {},
                    5,
                )
            except Exception as exc:
                logger.debug(
                    "Gateway shutdown request failed (expected during teardown): %s",
                    exc,
                )

        # Kill forked services concurrently
        if self._forked_services:
            run_async_task(
                self._async_kill_forked_services,
                list(reversed(self._forked_services)),
            )
        self._forked_services.clear()

        for role in reversed(self._service_roles):
            try:
                self.scheduler.delete_workers(role=role)
                logger.info("Workers deleted for role: %s", role)
            except Exception as exc:
                logger.debug("Could not delete workers for role %s: %s", role, exc)

        self._service_roles.clear()
        self.workers.clear()
        self._worker_addrs.clear()
        self._router_addr = ""
        self._gateway_addr = ""
        self._datasets.clear()

    # -- Internal HTTP helpers (async) -------------------------------------

    async def _async_fork_on_guard(
        self,
        session: Any,
        guard_addr: str,
        role: str,
        worker_index: int,
        raw_cmd: list[str],
        health_path: str = "/health",
    ) -> tuple[str, int]:
        async with session.post(
            f"{guard_addr}/alloc_ports",
            json={"count": 1},
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            resp.raise_for_status()
            alloc_data = await resp.json()
        host = alloc_data["host"]
        port = alloc_data["ports"][0]

        cmd = list(raw_cmd) + ["--host", host, "--port", str(port)]

        async with session.post(
            f"{guard_addr}/fork",
            json={
                "role": role,
                "worker_index": worker_index,
                "raw_cmd": cmd,
            },
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            resp.raise_for_status()

        self._forked_services.append((guard_addr, role, worker_index))

        addr = f"http://{format_hostport(host, port)}"
        await self._async_wait_for_service(session, f"{addr}{health_path}", role)

        return host, port

    async def _async_wait_for_service(
        self,
        session: Any,
        url: str,
        name: str,
        timeout: float | None = None,
    ) -> None:
        timeout_val = timeout or self.config.setup_timeout
        deadline = time.monotonic() + timeout_val
        while time.monotonic() < deadline:
            try:
                async with session.get(
                    url, timeout=aiohttp.ClientTimeout(total=2)
                ) as resp:
                    if resp.status == 200:
                        logger.info("%s is ready at %s", name, url)
                        return
            except Exception:
                pass
            await asyncio.sleep(0.1)
        raise TimeoutError(
            f"{name} did not become healthy at {url} within {timeout_val}s"
        )

    async def _async_kill_forked_services(
        self, services: list[tuple[str, str, int]]
    ) -> None:
        async def _kill_one(
            session: aiohttp.ClientSession,
            guard_addr: str,
            role: str,
            worker_index: int,
        ) -> None:
            try:
                async with session.post(
                    f"{guard_addr}/kill_forked_worker",
                    json={"role": role, "worker_index": worker_index},
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as resp:
                    if resp.status == 200:
                        logger.info("Killed forked service %s/%d", role, worker_index)
                    else:
                        text = await resp.text()
                        logger.warning(
                            "Failed to kill %s/%d: HTTP %d: %s",
                            role,
                            worker_index,
                            resp.status,
                            text,
                        )
            except Exception as exc:
                logger.error(
                    "Error killing forked service %s/%d: %s",
                    role,
                    worker_index,
                    exc,
                )

        async with aiohttp.ClientSession() as session:
            await asyncio.gather(
                *(_kill_one(session, *svc) for svc in services),
                return_exceptions=True,
            )

    def _gateway_post(
        self,
        endpoint: str,
        api_key: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        from areal.infra.utils.concurrent import run_async_task

        return run_async_task(self._async_gateway_post, endpoint, api_key, payload)

    async def _async_gateway_post(
        self,
        endpoint: str,
        api_key: str,
        payload: dict[str, Any],
        timeout: float = 60,
    ) -> dict[str, Any]:
        url = f"{self._gateway_addr}{endpoint}"
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout)
            ) as session:
                async with session.post(
                    url,
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key}"},
                ) as resp:
                    if resp.status >= 400:
                        text = await resp.text()
                        raise RuntimeError(
                            f"Gateway {endpoint} returned {resp.status}: {text}"
                        )
                    return await resp.json()
        except aiohttp.ClientError as exc:
            raise RuntimeError(f"Failed to POST {endpoint}: {exc}") from exc


class DatasetHandle:
    """Handle for a registered dataset.

    Duck-type compatible with ``StatefulDataLoader``: implements
    ``__len__``, ``__iter__``, ``state_dict``, ``load_state_dict``,
    ``.batch_size``, and ``.sampler.set_epoch()``.
    """

    def __init__(
        self,
        controller: DataController,
        api_key: str,
        dataset_id: str,
        batch_size: int,
        steps_per_epoch: int,
        total_samples: int,
        drop_last: bool = True,
        collate_fn: Any | None = None,
        experiment_name: str = "",
        trial_name: str = "",
        fileroot: str = "",
    ):
        self._controller = controller
        self._api_key = api_key
        self._dataset_id = dataset_id
        self._batch_size = batch_size
        self._steps_per_epoch = steps_per_epoch
        self._total_samples = total_samples
        self._drop_last = drop_last
        self._collate_fn = collate_fn
        self._epoch = 0

        # Save path following Saver convention
        from areal.utils.saver import Saver

        if experiment_name and trial_name and fileroot:
            self._save_root = os.path.join(
                Saver.get_save_root(experiment_name, trial_name, fileroot),
                "recover_info",
                "data_service",
                dataset_id,
            )
        else:
            self._save_root = ""

        # Sampler proxy for cycle_dataloader compatibility
        self.sampler = _SamplerProxy(self)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def dataset_size(self) -> int:
        return self._total_samples

    def __len__(self) -> int:
        return self._steps_per_epoch

    def _yield_batch(self, batch: list):
        return self._collate_fn(batch) if self._collate_fn else batch

    def __iter__(self):
        from areal.infra.rpc.serialization import deserialize_value

        collected = 0
        while collected < self._total_samples:
            want = min(self._batch_size, self._total_samples - collected)
            resp = self._controller._gateway_post(
                "/v1/batches/bulk",
                self._api_key,
                {"count": want},
            )
            batch: list = []
            progress = 0
            for item in resp["items"]:
                raw = deserialize_value(item["data"])
                if raw is None:
                    continue
                batch.append(raw[0])
                collected += 1
                progress += 1

            if progress == 0:
                raise RuntimeError(
                    f"No valid data returned for dataset {self._dataset_id} "
                    f"(collected {collected}/{self._total_samples}). "
                    f"All workers may be exhausted or unreachable."
                )

            if len(batch) == self._batch_size:
                yield self._yield_batch(batch)
            elif batch and not self._drop_last:
                yield self._yield_batch(batch)

        self._epoch += 1

    def state_dict(self) -> dict:
        """Save workers' state to shared FS, return path pointer."""
        if self._save_root:
            self._controller._gateway_post(
                "/v1/state/save",
                self._api_key,
                {"path": self._save_root},
            )
        return {
            "type": "data_service",
            "path": self._save_root,
            "dataset_id": self._dataset_id,
        }

    def load_state_dict(self, state: dict) -> None:
        """Load workers' state from shared FS path."""
        if state.get("type") != "data_service":
            logger.warning("Incompatible dataloader state format, skipping")
            return
        path = state.get("path", "")
        if path:
            self._controller._gateway_post(
                "/v1/state/load",
                self._api_key,
                {"path": path},
            )


class _SamplerProxy:
    """Minimal sampler-like object for ``cycle_dataloader`` compatibility.

    Provides ``set_epoch()`` method that broadcasts epoch advance to all
    workers via the gateway.
    """

    def __init__(self, handle: DatasetHandle):
        self._handle = handle

    def set_epoch(self, epoch: int) -> None:
        self._handle._controller._gateway_post(
            "/v1/epochs/advance",
            self._handle._api_key,
            {"epoch": epoch},
        )
        self._handle._epoch = epoch
