import sys

from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.reward import get_math_verify_worker


def get_input_ids_fn(data, tokenizer, enable_thinking):
    user_token = "<｜User｜>"
    assistant_token = "<｜Assistant｜>"
    think_token = "<think>"
    has_think_token = think_token in data
    data = (
        data.replace(user_token, "")
        .replace(assistant_token, "")
        .replace(think_token, "")
    )
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": data}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking or has_think_token,
    )
    return input_ids


def data_extract_prompt_fn(data):
    return data["prompt"]


def boba_reward_fn(
    prompts, completions, prompt_ids, completion_ids, solutions, **kwargs
) -> float:
    try:
        worker = get_math_verify_worker()
        for sol in solutions:
            try:
                score = worker.verify(str(completions), str(sol))
                if score == 1.0:
                    return 1.0
            except Exception:
                pass
        return 0.0
    except Exception:
        # Return 0 if completion parsing fails or any other error occurs
        return 0.0


def main(args):
    config, _ = load_expr_config(args, GRPOConfig)

    workflow_kwargs = dict(
        reward_fn="examples.math.boba_grpo.boba_reward_fn",
        gconfig=config.gconfig,
        tokenizer=config.tokenizer_path,
        enable_thinking=True,
        get_input_ids_fn="examples.math.boba_grpo.get_input_ids_fn",
        data_extract_prompt_fn="examples.math.boba_grpo.data_extract_prompt_fn",
    )

    with PPOTrainer(config) as trainer:
        trainer.train(
            workflow="areal.workflow.rlvr.RLVRWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow=None,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
