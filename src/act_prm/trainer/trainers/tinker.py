"""
Policy-gradient training on Tinker: the `RLTrainer` loop, with Tinker doing the updates

`TinkerRLTrainer` keeps `RLTrainer.train` (rollouts, evals, best-checkpoint tracking, early stop,
logging) and overrides its model-specific hooks:
1. `_update`: build one `tinker.Datum` per training step, in the layout `prepare_minibatch` uses
   (the state's positions zeroed; old logprobs and advantages on the (thought + action) tokens),
   then for each of `num_substeps` chunks, call `forward_backward` and `optim_step`, and finally
   point the sampler at the new weights
2. `_save_checkpoint` / `_load_best`: save with the cookbook's `checkpoint_utils.save_checkpoint`
   (under a new name each time, as Tinker never overwrites one; the Tinker paths are recorded in
   the local checkpoint directory as `tinker_checkpoint.json`), and sample from the best one at the end
3. `_set_train_mode`, `_is_training`, `_free_memory`: nothing to do, as the model lives on Tinker

Losses (`loss_fn`): "importance_sampling" (default) or "ppo", with per-token advantages, for EM and
RL; "cross_entropy", with the advantage as each trained token's weight, for SFT.
"""

import json
import logging
import os
import time
from os.path import basename, join
from typing import Any

import tinker
import torch
from tinker_cookbook import checkpoint_utils

from .rl import RLTrainer

logger = logging.getLogger(__name__)


def get_client(value: Any) -> Any:
    """
    Return a sampling client from a Tinker call that returns either a client or a future of one.
    """
    return value.result() if hasattr(value, "result") and not hasattr(value, "sample") else value


def get_datum(tokens: list[int], state_len: int, old_logprobs: list[float], advantage: float, loss_fn: str) -> tinker.Datum:
    """
    Build one training datum: predict `tokens[1:]` from `tokens[:-1]`, training only the tokens after the state.

    Args:
        tokens (list[int]): The (state + thought + action) tokens.
        state_len (int): The state's length: the first trained token is `tokens[state_len]`.
        old_logprobs (list[float]): The sampler's logprobs of the trained tokens.
        advantage (float): The step's advantage (or, for "cross_entropy", its weight).
        loss_fn (str): "importance_sampling", "ppo" or "cross_entropy".
    """
    n_state, n_trained = state_len - 1, len(tokens) - state_len
    targets = torch.tensor(tokens[1:], dtype=torch.long)
    if loss_fn == "cross_entropy":
        weights = torch.tensor([0.0] * n_state + [float(advantage)] * n_trained, dtype=torch.float32)
        inputs = {"target_tokens": tinker.TensorData.from_torch(targets), "weights": tinker.TensorData.from_torch(weights)}
    else:
        logprobs = torch.tensor([0.0] * n_state + [float(lp) for lp in old_logprobs], dtype=torch.float32)
        advantages = torch.tensor([0.0] * n_state + [float(advantage)] * n_trained, dtype=torch.float32)
        inputs = {"target_tokens": tinker.TensorData.from_torch(targets), "logprobs": tinker.TensorData.from_torch(logprobs),
                  "advantages": tinker.TensorData.from_torch(advantages)}
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens[:-1]), loss_fn_inputs=inputs)


class TinkerRLTrainer(RLTrainer):
    """
    `RLTrainer` with a Tinker LoRA training client in place of a local model.

    Attributes:
        training_client (tinker.TrainingClient): The LoRA being trained.
        loss_fn (str): "importance_sampling", "ppo" or "cross_entropy".
        learning_rate (float): Adam's learning rate.
        checkpoints (dict[str, dict[str, str]]): Tinker paths per local checkpoint directory.
    """

    def __init__(self, *args: Any, training_client: tinker.TrainingClient, **kwargs: Any) -> None:
        """
        Set up the trainer.

        Args:
            training_client (tinker.TrainingClient): The LoRA training client.
            *args, **kwargs: Arguments for `RLTrainer` (`optimizer` may be None).
        """
        super().__init__(*args, **kwargs)
        self.training_client = training_client
        self.loss_fn = self.cfg.get("loss_fn", "importance_sampling")
        self.learning_rate = float(self.cfg.get("learning_rate", 1e-4))
        self.checkpoints: dict[str, dict[str, str]] = {}
        self._num_saves = 0

    # -----
    # Hooks
    # -----
    def _set_train_mode(self, llm: Any, training: bool) -> None:
        """Nothing to switch: the model lives on Tinker."""

    def _is_training(self, llm: Any) -> bool:
        """The model lives on Tinker, with no train mode."""
        return False

    def _free_memory(self) -> None:
        """No local GPU memory to free."""

    def _save_checkpoint(self, llm: Any, path: str) -> None:
        """
        Save the LoRA (state and sampler weights) on Tinker, and record its paths in `path`.
        """
        os.makedirs(path, exist_ok=True)
        # Tinker never overwrites a checkpoint name, and step_best and step_last are saved many
        # times, so each save gets its own name; the local directory points at the latest one
        self._num_saves += 1
        name = f"{basename(path.rstrip('/'))}-{self._num_saves:04d}"
        paths = checkpoint_utils.save_checkpoint(self.training_client, name=name, log_path=self.log_path,
                                                 loop_state={"path": path}, kind="both")
        self.checkpoints[path] = dict(paths)
        with open(join(path, "tinker_checkpoint.json"), "w") as file:
            json.dump(self.checkpoints[path], file, indent=2)
        logger.info("Saved Tinker checkpoint %s -> %s", path, paths)

    def _load_best(self, llm: Any) -> Any:
        """
        Sample from the best checkpoint's weights (if one was saved), and return the LLM.
        """
        paths = self.checkpoints.get(self.best_checkpoint_path)
        if paths and paths.get("sampler_path"):
            llm.set_sampling_client(get_client(self.training_client.create_sampling_client(paths["sampler_path"])))
            logger.info("Sampling from the best checkpoint: %s", paths["sampler_path"])
        return llm

    # ------
    # Update
    # ------
    def get_datums(self, train_trajectories: list[Any], cfg: Any) -> tuple[list[tinker.Datum], dict[str, float]]:
        """
        Build the datums of every training step, with `prepare_minibatch`'s filters.

        Returns:
            tuple[list[tinker.Datum], dict[str, float]]: The datums, and counts of what was kept and dropped.
        """
        datums, dropped_length, dropped_zero = [], 0, 0
        max_seq_len = cfg.get("max_seq_len", 32768)
        for trajectory in train_trajectories:
            for step in trajectory.episode_steps:
                if not getattr(step, "is_train", True):
                    continue
                tokens, state_len, old_logprobs = list(step.state_action_tokens), int(step.state_len), list(step.old_logprobs)
                if len(tokens) - 1 != state_len - 1 + len(old_logprobs) or len(tokens) > max_seq_len:
                    dropped_length += 1
                    continue
                if cfg.get("drop_zero_advantage", False) and float(step.advantage) == 0.0:
                    dropped_zero += 1
                    continue
                datums.append(get_datum(tokens, state_len, old_logprobs, float(step.advantage), self.loss_fn))
        stats = {"train/num_datums": float(len(datums)), "train/dropped_length_mismatch": float(dropped_length),
                 "train/dropped_zero_advantage": float(dropped_zero),
                 "train/num_tokens": float(sum(d.model_input.length for d in datums))}
        return datums, stats

    def _update(
        self,
        llm: Any,
        optimizer: Any,
        train_trajectories: list[Any],
        batch_idx: int,
        metrics: dict[str, Any],
        hf_tokenizer: Any,
        dataloader_batch_size: int,
        num_substeps: int,
        cfg: Any,
    ) -> None:
        """
        One policy update on Tinker: `num_substeps` rounds of `forward_backward` and `optim_step`,
        then sample from the new weights.
        """
        datums, stats = self.get_datums(train_trajectories, cfg)
        metrics.update(stats)
        if not datums:
            logger.warning("Step %d: no datums to train on", batch_idx)
            return
        num_substeps = max(1, min(int(num_substeps), len(datums)))
        chunk = -(-len(datums) // num_substeps)
        adam = tinker.AdamParams(learning_rate=self.learning_rate)
        losses = []
        t_start = time.time()
        for start in range(0, len(datums), chunk):
            output = self.training_client.forward_backward(datums[start:start + chunk], loss_fn=self.loss_fn).result()
            self.training_client.optim_step(adam_params=adam).result()
            losses.append({k: float(v) for k, v in (getattr(output, "metrics", None) or {}).items()})
        for key in losses[0]:
            metrics[f"train/{key}"] = sum(loss.get(key, 0.0) for loss in losses) / len(losses)
        llm.set_sampling_client(get_client(self.training_client.save_weights_and_get_sampling_client()))
        metrics["time/tinker_update"] = time.time() - t_start
        logger.info("Step %d: trained on %d datums in %d substeps (%.1fs)", batch_idx, len(datums), len(losses), metrics["time/tinker_update"])
