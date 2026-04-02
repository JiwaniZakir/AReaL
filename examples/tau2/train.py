"""Training script for Tau2 benchmark with AReaL proxy mode."""

import sys
import warnings
from typing import Any

from examples.tau2.utils import Tau2PPOConfig

from areal import PPOTrainer
from areal.api.cli_args import load_expr_config
from areal.utils import logging

logger = logging.getLogger("Tau2Train")


def group_filter(x: dict[str, Any]):
    return x["rewards"].mean() <= 0.95


def main(args):
    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

    config, _ = load_expr_config(args, Tau2PPOConfig)
    econfig = config.econfig

    from dataclasses import asdict

    econfig_dict = asdict(econfig)

    workflow_kwargs = dict(
        econfig=econfig_dict,
        gen_args=dict(
            temperature=config.gconfig.temperature,
            max_completion_tokens=config.gconfig.max_new_tokens,
        ),
        timeout=600.0,
    )

    eval_workflow_kwargs = workflow_kwargs.copy()
    eval_workflow_kwargs["gen_args"] = dict(
        temperature=0.6,
        max_completion_tokens=config.gconfig.max_new_tokens,
    )

    with PPOTrainer(config) as trainer:
        trainer.train(
            workflow="examples.tau2.agent.Tau2AgentWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow="examples.tau2.agent.Tau2AgentWorkflow",
            eval_workflow_kwargs=eval_workflow_kwargs,
            dynamic_filter_fn="examples.tau2.train.group_filter",
        )


if __name__ == "__main__":
    main(sys.argv[1:])
