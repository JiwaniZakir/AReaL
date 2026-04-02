import json
import os
import sys

import torch.distributed as dist

from areal import SFTTrainer
from areal.api.cli_args import SFTConfig, load_expr_config


class MinimalSFTTrainer(SFTTrainer):
    """Trainer that collects stats to JSON for testing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.losses_history = []

    def _export_and_commit_stats(self, epoch, epoch_step, global_step):
        # Collect stats before committing
        stats = self.actor.export_stats()
        self.losses_history.append(stats["sft/loss/avg"])


def main() -> None:
    config, _ = load_expr_config(sys.argv[1:], SFTConfig)

    with MinimalSFTTrainer(config) as trainer:
        trainer.train()

        # Save losses to JSON for test assertions
        if dist.get_rank() == 0:
            with open(os.path.join(config.cluster.fileroot, "losses.json"), "w") as f:
                json.dump(trainer.losses_history, f)


if __name__ == "__main__":
    main()
