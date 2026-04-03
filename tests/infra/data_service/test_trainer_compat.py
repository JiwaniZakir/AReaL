from __future__ import annotations

import inspect
from typing import Any
from unittest.mock import MagicMock

from areal.infra.data_service.controller.config import DataServiceConfig
from areal.utils.data import cycle_dataloader


class _SamplerWithSetEpoch:
    def __init__(self):
        self.epochs: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)


class _FiniteDataloader:
    def __init__(self, batches_per_epoch: int = 2, with_sampler: bool = True):
        self.batches_per_epoch = batches_per_epoch
        if with_sampler:
            self.sampler = _SamplerWithSetEpoch()

    def __iter__(self):
        for i in range(self.batches_per_epoch):
            yield {"batch": i}


class _DataloaderWithSamplerNoSetEpoch:
    class _Sampler:
        pass

    def __init__(self):
        self.sampler = self._Sampler()

    def __iter__(self):
        yield {"batch": 0}


class TestCycleDataloader:
    def test_cycle_yields_correct_batches(self):
        dl = _FiniteDataloader(batches_per_epoch=3)
        gen = cycle_dataloader(dl, num_cycles=2)
        all_batches = list(gen)
        assert len(all_batches) == 6

    def test_cycle_calls_set_epoch(self):
        dl = _FiniteDataloader(batches_per_epoch=2)
        gen = cycle_dataloader(dl, num_cycles=3)
        list(gen)
        assert dl.sampler.epochs == [0, 1, 2]

    def test_cycle_no_sampler_does_not_crash(self):
        dl = _FiniteDataloader(batches_per_epoch=2, with_sampler=False)
        gen = cycle_dataloader(dl, num_cycles=1)
        all_batches = list(gen)
        assert len(all_batches) == 2

    def test_cycle_sampler_without_set_epoch(self):
        dl = _DataloaderWithSamplerNoSetEpoch()
        gen = cycle_dataloader(dl, num_cycles=1)
        all_batches = list(gen)
        assert len(all_batches) == 1

    def test_infinite_cycle_generates_beyond_one_epoch(self):
        dl = _FiniteDataloader(batches_per_epoch=2)
        gen = cycle_dataloader(dl)
        collected = []
        for i, batch in enumerate(gen):
            collected.append(batch)
            if i >= 5:
                break
        assert len(collected) == 6
        assert dl.sampler.epochs == [0, 1, 2]


class TestDataServiceConfig:
    def test_from_dataset_config_defaults(self):
        from areal.api.cli_args import TrainDatasetConfig

        ds_cfg = TrainDatasetConfig(path="dummy", type="sft")
        svc_cfg = DataServiceConfig.from_dataset_config(ds_cfg)

        assert svc_cfg.num_workers >= 1
        assert svc_cfg.prefetch_batches == ds_cfg.prefetch_batches
        assert svc_cfg.scheduling_strategy.type == "separation"

    def test_from_dataset_config_custom_workers(self):
        from areal.api.cli_args import TrainDatasetConfig

        ds_cfg = TrainDatasetConfig(path="dummy", type="sft", num_workers=4)
        svc_cfg = DataServiceConfig.from_dataset_config(ds_cfg)
        assert svc_cfg.num_workers == 4

    def test_from_dataset_config_zero_workers_defaults_to_one(self):
        from areal.api.cli_args import TrainDatasetConfig

        ds_cfg = TrainDatasetConfig(path="dummy", type="sft", num_workers=0)
        svc_cfg = DataServiceConfig.from_dataset_config(ds_cfg)
        assert svc_cfg.num_workers == 1

    def test_dataset_config_has_scheduling_spec(self):
        from areal.api.cli_args import TrainDatasetConfig

        ds_cfg = TrainDatasetConfig(path="dummy", type="sft")
        assert ds_cfg.scheduling_spec is not None

    def test_dataset_config_has_prefetch_batches(self):
        from areal.api.cli_args import TrainDatasetConfig

        ds_cfg = TrainDatasetConfig(path="dummy", type="sft", prefetch_batches=5)
        svc_cfg = DataServiceConfig.from_dataset_config(ds_cfg)
        assert svc_cfg.prefetch_batches == 5


class TestTrainerDataServicePath:
    def test_data_controller_importable(self):
        from areal.infra.data_service import DataController, DatasetHandle

        assert DataController is not None
        assert DatasetHandle is not None

    def test_data_controller_config_importable(self):
        assert DataServiceConfig is not None

    def test_dataset_handle_has_required_protocol(self):
        from areal.infra.data_service import DatasetHandle

        handle = DatasetHandle(
            controller=MagicMock(),
            api_key="key",
            dataset_id="train",
            batch_size=4,
            steps_per_epoch=2,
            total_samples=8,
            experiment_name="",
            trial_name="",
            fileroot="",
        )

        assert hasattr(handle, "__len__")
        assert hasattr(handle, "__iter__")
        assert hasattr(handle, "state_dict")
        assert hasattr(handle, "load_state_dict")
        assert hasattr(handle, "batch_size")
        assert hasattr(handle, "dataset_size")
        assert hasattr(handle, "sampler")

    def test_dataset_handle_len_matches_steps(self):
        from areal.infra.data_service import DatasetHandle

        handle = DatasetHandle(
            controller=MagicMock(),
            api_key="key",
            dataset_id="train",
            batch_size=4,
            steps_per_epoch=10,
            total_samples=40,
            experiment_name="",
            trial_name="",
            fileroot="",
        )
        assert len(handle) == 10
        assert handle.dataset_size == 40
        assert handle.batch_size == 4


class TestRecoveryCompat:
    def test_recover_handler_dump_accepts_any_dataloader(self):
        from areal.utils.recover import RecoverHandler

        sig = inspect.signature(RecoverHandler.dump)
        annotation = sig.parameters["dataloader"].annotation

        assert annotation in (Any, "Any", inspect.Parameter.empty)

    def test_recover_handler_load_accepts_any_dataloader(self):
        from areal.utils.recover import RecoverHandler

        sig = inspect.signature(RecoverHandler.load)
        annotation = sig.parameters["dataloader"].annotation

        assert annotation in (Any, "Any", inspect.Parameter.empty)


class TestEmptyDataLoaderCompat:
    def test_empty_dataloader_still_works(self):
        from areal.trainer.rl_trainer import _EmptyDataLoader

        dataloader = _EmptyDataLoader(batch_size=2, steps_per_epoch=3)

        assert len(dataloader) == 3
        assert dataloader.batch_size == 2

        batches = []
        for batch in dataloader:
            batches.append(batch)
            if len(batches) >= 3:
                break
        assert len(batches) == 3

    def test_empty_dataloader_state_dict(self):
        from areal.trainer.rl_trainer import _EmptyDataLoader

        dataloader = _EmptyDataLoader()
        assert dataloader.state_dict() == {}
        dataloader.load_state_dict({"some": "state"})


class TestTrainerSignature:
    def test_sft_trainer_no_dataset_params(self):
        from areal.trainer.sft_trainer import SFTTrainer

        sig = inspect.signature(SFTTrainer.__init__)
        params = list(sig.parameters.keys())
        assert "train_dataset" not in params
        assert "valid_dataset" not in params
        assert "config" in params

    def test_rw_trainer_no_dataset_params(self):
        from areal.trainer.rw_trainer import RWTrainer

        sig = inspect.signature(RWTrainer.__init__)
        params = list(sig.parameters.keys())
        assert "train_dataset" not in params
        assert "valid_dataset" not in params
        assert "config" in params

    def test_ppo_trainer_no_dataset_params(self):
        from areal.trainer.rl_trainer import PPOTrainer

        sig = inspect.signature(PPOTrainer.__init__)
        params = list(sig.parameters.keys())
        assert "train_dataset" not in params
        assert "valid_dataset" not in params
        assert "config" in params
