from __future__ import annotations

from dataclasses import dataclass, field

from areal.api.cli_args import SchedulingSpec, SchedulingStrategy


@dataclass
class DataServiceConfig:
    """Internal config for the data service controller.

    Constructed from ``_DatasetConfig`` fields by the trainer.
    Not exposed to end users directly.
    """

    num_workers: int = 1
    prefetch_batches: int = 2
    scheduling_spec: SchedulingSpec = field(
        default_factory=lambda: SchedulingSpec(
            cpu=1, gpu=0, mem=10, cmd="python3 -m areal.infra.rpc.guard"
        ),
    )
    # Always separation — data controller starts before engines.
    scheduling_strategy: SchedulingStrategy = field(
        default_factory=lambda: SchedulingStrategy(type="separation"),
    )
    setup_timeout: float = 120.0
    routing_strategy: str = "round_robin"

    @staticmethod
    def from_dataset_config(dataset_config) -> DataServiceConfig:
        """Build from a ``_DatasetConfig`` instance."""
        return DataServiceConfig(
            num_workers=max(1, dataset_config.num_workers or 1),
            prefetch_batches=dataset_config.prefetch_batches,
            scheduling_spec=dataset_config.scheduling_spec
            or SchedulingSpec(
                cpu=1, gpu=0, mem=10, cmd="python3 -m areal.infra.rpc.guard"
            ),
        )


__all__ = ["DataServiceConfig"]
