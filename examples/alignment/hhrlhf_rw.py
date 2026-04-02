import sys

from areal import RWTrainer
from areal.api.cli_args import RWConfig, load_expr_config


def main(args):
    config, _ = load_expr_config(args, RWConfig)

    with RWTrainer(config) as trainer:
        trainer.train()


if __name__ == "__main__":
    main(sys.argv[1:])
