"""
Train Act-PRM with a Tinker-hosted LoRA policy

The same configs and loop as `main_pytorch.py`, with Tinker in place of a local model:
1. Load the yaml configs, and override any key with the same-named CLI flag (`update_configs`)
2. Create a Tinker service client, a LoRA training client on the model config's `model_name`, and
   a `TinkerLLM` that samples from the LoRA's current weights (plus the frozen base model, to
   score with `score_with_base`)
3. Load the environment (e.g., the logged Snorkel insurance traces) and the replay buffer
4. Train with `get_trainer("tinker_rl")`: the `RLTrainer` loop, with `TinkerActPrmGenerator` for
   the E-step and Tinker's `forward_backward` / `optim_step` for the M-step

Needs `TINKER_API_KEY` (in `.env`) and the Tinker stack (`uv sync --extra tinker`, or a separate
venv: `uv venv .venv-tinker && uv pip install --python .venv-tinker/bin/python -e . "tinker>=0.40.0"`).

Example (insurance traces, a small smoke test):
```bash
uv run python main_tinker.py \\
    --env_config act_prm/snorkel_insurance --model_config tinker_inkling2mini_free \\
    --generator_config act_prm_tinker --trainer_config tinker_pg --replay_buffer_config default \\
    --num_trajectories 2 --eval_trajectories 1 --group_size 4 --batch_size 2 \\
    --max_steps_per_traj 2 --num_batches 2 --verbose
```
Training schedules (`act_prm_tinker` generator):
- action-first thoughts for N batches, then on-policy: `--thought_source scheduled --action_first_batches N`
- joint (train the action-first completions too): `--thought_source action_first --train_targets both`
"""

import argparse
import logging
import sys
from typing import Any

import tinker
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from rich import print as rich_print
from tinker_cookbook.utils import ml_log

from act_prm.environments import load_env
from act_prm.llm_handlers.tinker import TinkerLLM, load_env_tools
from act_prm.replay_buffer import get_replay_buffer
from act_prm.trainer import get_trainer
from act_prm.utils import get_args, print_config, seed_everything
from act_prm.utils.logging import AnsiColorLoggingFormatter

handler = logging.StreamHandler()
handler.setFormatter(AnsiColorLoggingFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
logger = logging.getLogger(__name__)


def update_configs(args: argparse.Namespace, *configs: DictConfig | None) -> tuple[DictConfig | None, ...]:
    """
    Override each config's keys with the same-named CLI flags that were passed.
    """
    for config in configs:
        if config is not None:
            for name, value in vars(args).items():
                if value is not None and name in config and name != "model_config":
                    config[name] = value
    return configs


def get_training_client(service_client: tinker.ServiceClient, model_cfg: DictConfig, cfg: DictConfig) -> tinker.TrainingClient:
    """
    Return a LoRA training client: from a saved Tinker state (`load_checkpoint_path`), or a new LoRA.
    """
    if cfg.get("load_checkpoint_path"):
        logger.info("Loading weights from %s", cfg.load_checkpoint_path)
        return service_client.create_training_client_from_state(cfg.load_checkpoint_path)
    return service_client.create_lora_training_client(base_model=model_cfg.model_name, rank=int(model_cfg.lora_rank))


def main() -> None:
    """
    Load the configs, set up Tinker, and train.
    """
    args = get_args()
    seed_everything(args.seed)
    load_dotenv()
    args.generator_config = args.generator_config or "act_prm_tinker"
    args.trainer_config = args.trainer_config or "tinker_pg"
    args.model_config = args.model_config or "tinker_inkling2mini_free"
    args.replay_buffer_config = args.replay_buffer_config or "default"

    model_cfg = OmegaConf.load(f"./configs/model/{args.model_config}.yaml")
    env_cfg = OmegaConf.load(f"./configs/environments/{args.env_config}.yaml")
    eval_env_cfg = OmegaConf.load(f"./configs/environments/{args.eval_env_config}.yaml") if args.eval_env_config else env_cfg
    generator_cfg = OmegaConf.load(f"./configs/generator/{args.generator_config}.yaml")
    trainer_cfg = OmegaConf.load(f"./configs/trainer/{args.trainer_config}.yaml")
    replay_buffer_cfg = OmegaConf.load(f"./configs/replay_buffer/{args.replay_buffer_config}.yaml")
    configs = update_configs(args, model_cfg, env_cfg, eval_env_cfg, generator_cfg, trainer_cfg, replay_buffer_cfg)
    model_cfg, env_cfg, eval_env_cfg, generator_cfg, trainer_cfg, replay_buffer_cfg = configs
    if args.verbose:
        for config, name in zip(configs, ["model", "env", "eval_env", "generator", "trainer", "replay_buffer"]):
            print_config(config, name.upper())

    cfg = trainer_cfg  # The trainer reads its run settings from here
    cfg.run_name = args.run_name
    cfg.model_name = model_cfg.model_name
    for key in ["env_config", "generator_config", "trainer_config", "seed", "replicate"]:
        if key not in cfg and getattr(args, key, None) is not None:
            cfg[key] = getattr(args, key)
    logged_cfg: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)
    logged_cfg.update({k: v for k, v in vars(args).items() if k not in logged_cfg and v is not None})
    for config in [env_cfg, model_cfg, generator_cfg, replay_buffer_cfg]:
        logged_cfg.update({k: v for k, v in config.items() if k not in logged_cfg and v is not None})
    ml_logger = ml_log.setup_logging(log_dir=cfg.log_path, wandb_project=cfg.wandb_project, wandb_name=cfg.wandb_name,
                                     config=logged_cfg)
    for name in ["httpx", "pylatexenc"]:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Tinker: a LoRA to train, and samplers for its weights and for the frozen base model
    service_client = tinker.ServiceClient(base_url=cfg.get("base_url"))
    training_client = get_training_client(service_client, model_cfg, cfg)
    tools_from = env_cfg.pop("tools_from", None)
    if eval_env_cfg is not env_cfg:
        eval_env_cfg.pop("tools_from", None)
    tool_format = model_cfg.get("tool_format", "text")
    llm = TinkerLLM(model=model_cfg.model_name, renderer_name=model_cfg.get("renderer_name"), effort=model_cfg.get("effort"),
                    max_context_length=model_cfg.get("max_context_length"),
                    request_timeout=float(model_cfg.get("request_timeout", 1800)), tool_format=tool_format,
                    tools=load_env_tools(tools_from) if tool_format == "native" and tools_from else None)
    sampling_client = training_client.save_weights_and_get_sampling_client()
    llm.set_sampling_client(sampling_client.result() if hasattr(sampling_client, "result") and not hasattr(sampling_client, "sample") else sampling_client)
    if generator_cfg.get("score_with_base", False):
        llm.base_sampling_client = service_client.create_sampling_client(base_model=model_cfg.model_name)
    rich_print(f"-> [bright_yellow]Training a rank-{model_cfg.lora_rank} LoRA on[/bright_yellow] [bright_blue]{model_cfg.model_name}[/bright_blue]")

    env = load_env(**env_cfg)
    eval_env = load_env(**eval_env_cfg) if args.eval_env_config else env
    for _env in {id(env): env, id(eval_env): eval_env}.values():
        _env.tokenizer = llm.tokenizer
    cfg.run_url = ml_logger.get_logger_url() if ml_logger is not None else None
    cfg.run_cmd = " ".join(sys.argv)
    for _env in [env, eval_env]:
        for attr in ["run_url", "run_cmd"]:
            setattr(_env, attr, cfg.get(attr))

    replay_buffer = get_replay_buffer(hf_tokenizer=llm.tokenizer, **replay_buffer_cfg)
    trainer = get_trainer(
        cfg.trainer_name, cfg=cfg, llm=llm, optimizer=None, generator_cfg=generator_cfg, replay_buffer=replay_buffer,
        env=env, eval_env=eval_env, ml_logger=ml_logger, hf_tokenizer=llm.tokenizer,
        checkpoint_path=cfg.checkpoint_path, log_path=cfg.log_path, training_client=training_client,
    )
    trainer.train()


if __name__ == "__main__":
    main()
