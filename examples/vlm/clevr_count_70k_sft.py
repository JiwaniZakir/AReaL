import sys

from areal import SFTTrainer
from areal.api.cli_args import SFTConfig, load_expr_config


def main(args):
    config, _ = load_expr_config(args, SFTConfig)

    with SFTTrainer(config) as trainer:
        trainer.train()


if __name__ == "__main__":
    main(sys.argv[1:])
