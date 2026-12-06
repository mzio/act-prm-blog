"""
The Act-PRM E-step on Tinker: sample thoughts and score them with a Tinker-hosted policy

`TinkerActPrmGenerator` keeps `ActPrmGenerator`'s E-step (rewards, EM weights, advantages,
generation logs) and replaces its three model calls:
1. `_sample_thoughts`: sample `group_size` thoughts for a logged action, from one of two prompts
   (`thought_source`):
   - "action_first": the reversal prompt, whose assistant turn starts with the logged action:
     "{action}\\n\\n<thought>\\n" (the E-step as in the PyTorch path)
   - "state": the policy's own prompt, given the state only: "<thought>\\n" (on-policy thoughts)
   - "scheduled": "action_first" for the first `action_first_batches` batches, then "state"
2. `_score_thoughts`: score p(action | state, thought) for each thought, with the thought written as
   "<thought>\\n{z}\\n</thought>\\n\\n{action}" in the assistant turn (the format the state-conditioned
   policy samples), and return the policy's logprobs over the (thought + action) span for the M-step
3. `_score_action_only`: the actions-only baseline (the same, without a thought)

With `train_targets: both`, each thought also trains its action-first completion: the reversal
prompt, then the sampled thought, with the same advantage as its (thought + action) step. The two
training schedules:
- thoughts from the action-first prompt for the first N batches, then on-policy:
  `thought_source: scheduled`, `action_first_batches: N`, `train_targets: state`
- joint: thoughts from the action-first prompt, trained both ways:
  `thought_source: action_first`, `train_targets: both`

The trainer recomputes nothing: the old logprobs of a (thought + action) step come from the policy
under the state-conditioned prompt (one `compute_logprobs` call), so importance sampling starts at a
ratio of 1 even when the thought was sampled from the action-first prompt.
"""

import logging
from typing import Any

import numpy as np

from act_prm.llm_handlers.tinker import TinkerLLM
from act_prm.replay_buffer.types import Trajectory, TrajectoryGroup

from .base import ActPrmGenerator
from .prompts import THOUGHT_BOS, THOUGHT_EOS, build_thought_prompt_messages

logger = logging.getLogger(__name__)

THOUGHT_SOURCES = ("action_first", "state", "scheduled")
TRAIN_TARGETS = ("state", "both")


def get_thought_text(thought: str) -> str:
    """
    Return a thought as it appears in the assistant turn, before the action.
    """
    return f"{THOUGHT_BOS}\n{thought}\n{THOUGHT_EOS}\n\n"


class TinkerActPrmGenerator(ActPrmGenerator):
    """
    The Act-PRM E-step with a Tinker-hosted policy (`TinkerLLM`).

    Attributes:
        thought_source (str): Where thoughts come from: "action_first", "state" or "scheduled".
        action_first_batches (int): With "scheduled", the batches that sample action-first.
        train_targets (str): "state" (train (thought + action) given the state) or "both" (also the
            action-first completion).
    """

    def __init__(
        self,
        *args: Any,
        thought_source: str = "action_first",
        action_first_batches: int = 0,
        train_targets: str = "state",
        eval_thought_source: str = "state",
        **kwargs: Any,
    ) -> None:
        """
        Set up the E-step.

        Args:
            thought_source (str): "action_first", "state" or "scheduled" (see the module docstring).
            action_first_batches (int): With "scheduled", batches 0..N-1 sample action-first.
            train_targets (str): "state" or "both".
            eval_thought_source (str): Where eval thoughts come from. "state" (default) measures what
                training targets, p(action | state, thought from the policy), whatever the schedule.
            *args, **kwargs: Arguments for `ActPrmGenerator`.

        Raises:
            ValueError: If `thought_source` or `train_targets` is unknown.
            TypeError: If the LLM is not a `TinkerLLM`.
        """
        super().__init__(*args, **kwargs)
        if thought_source not in THOUGHT_SOURCES:
            raise ValueError(f"thought_source must be one of {THOUGHT_SOURCES}, got {thought_source!r}")
        if train_targets not in TRAIN_TARGETS:
            raise ValueError(f"train_targets must be one of {TRAIN_TARGETS}, got {train_targets!r}")
        if not isinstance(self.llm, TinkerLLM):
            raise TypeError(f"TinkerActPrmGenerator needs a TinkerLLM, got {type(self.llm).__name__}")
        self.thought_source = thought_source
        self.action_first_batches = int(action_first_batches)
        self.train_targets = train_targets
        self.eval_thought_source = eval_thought_source
        self._batch_id = 0
        self._split = "train"
        self._samples: list[dict[str, Any]] = []  # Each step's sampled thoughts, for train_targets "both"

    # -------------
    # Rollout setup
    # -------------
    def _begin_rollout(self) -> dict[str, Any]:
        """Nothing to switch: the model lives on Tinker."""
        self._samples = []
        return {}

    def _end_rollout(self, state: dict[str, Any]) -> None:
        """Nothing to restore."""

    def get_thought_source(self, batch_id: int) -> str:
        """
        Return where this batch's thoughts come from ("action_first" or "state"). Evals use
        `eval_thought_source`.
        """
        if self._split != "train" and self.eval_thought_source in ("action_first", "state"):
            return self.eval_thought_source
        if self.thought_source == "scheduled":
            return "action_first" if batch_id < self.action_first_batches else "state"
        return self.thought_source

    def do_group_rollout(self, **kwargs: Any) -> dict[str, list[TrajectoryGroup]]:
        """
        Run the E-step over one logged trajectory; with `train_targets: both`, also add each
        thought's action-first completion to its step's group.
        """
        self._batch_id = int(kwargs.get("batch_id", 0) or 0)
        self._split = kwargs.get("split", "train")
        result = super().do_group_rollout(**kwargs)
        if self.train_targets == "both":
            self._add_action_first_steps(result["policy"])
        return result

    # --------------
    # E-step pieces
    # --------------
    def _sample_thoughts(
        self,
        state_messages: list[dict[str, str]],
        target_action: str,
        committed: list[str],
        group_size: int,
        max_tokens: int,
        temperature: float,
    ) -> tuple[list[str], list[int]]:
        """
        Sample `group_size` thoughts for a logged action (see `thought_source`).

        Returns:
            tuple[list[str], list[int]]: The thoughts, and their token counts.
        """
        source = self.get_thought_source(self._batch_id)
        if source == "action_first":
            messages = build_thought_prompt_messages(state_messages, target_action, committed, use_fewshot=self.use_fewshot)
            prompt = self.llm.render_prompt(messages[:-1], prefill=messages[-1]["content"])
        else:
            prompt = self.llm.render_prompt(state_messages, prefill=f"{THOUGHT_BOS}\n")
        samples = self.llm.sample_tokens(prompt, num_samples=group_size, max_tokens=max_tokens,
                                         temperature=temperature, stop=[THOUGHT_EOS])
        thoughts, thought_lens = [], []
        for tokens, _ in samples:
            text = self.llm.decode(tokens).split(THOUGHT_EOS)[0].strip()
            thought = text or "(no thought)"
            thoughts.append(thought)
            thought_lens.append(len(self.llm.encode(thought)))
        self._samples.append({"source": source, "prompt": prompt, "samples": samples})
        return thoughts, thought_lens

    def _score(
        self, system_prompt: str, state_messages: list[dict[str, str]], parts: list[list[str]],
    ) -> tuple[list[list[float]], list[list[float]], list[list[int]], int, list[int]]:
        """
        Score assistant turns given the state, each made of text parts ending with the action.

        Returns:
            tuple: per turn, the policy's logprobs over the turn (the M-step's old logprobs), the
            reward logprobs (the base model's with `score_with_base`, else the policy's), the full
            tokens, then the state's length (where the turn starts) and each turn's action-token count.
        """
        state = [{"role": "system", "content": system_prompt}] + [m for m in state_messages if m["role"] != "system"]
        state_len = len(self.llm.render_prompt(state, prefill=""))
        rendered = [self.llm.render_completion(state, *turn) for turn in parts]
        tokens = [r[0] for r in rendered]
        n_actions = [r[1][-1] for r in rendered]
        policy = self.llm.compute_logprobs_many(tokens)
        reward = self.llm.compute_logprobs_many(tokens, use_base=True) if self.score_with_base else policy
        gen_logprobs = [[float(lp) for lp in lps[state_len:]] for lps in policy]
        reward_logprobs = [[float(lp) for lp in lps[state_len:]] for lps in reward]
        return gen_logprobs, reward_logprobs, tokens, state_len, n_actions

    def _score_thoughts(
        self,
        system_prompt: str,
        state_messages: list[dict[str, str]],
        thoughts: list[str],
        target_action: str,
    ) -> tuple[list[float], list[list[float]], list[list[int]], int]:
        """
        Score p(action | state, thought) for each thought (length-normalized: the mean action-token
        logprob, exponentiated), and return what the M-step trains on.

        Returns:
            tuple: the likelihoods, the policy's logprobs over each (thought + action) span, the full
            token ids, and the state's length.
        """
        turns = [[get_thought_text(z), target_action] for z in thoughts]
        gen_logprobs, reward_logprobs, tokens, state_len, n_actions = self._score(system_prompt, state_messages, turns)
        likelihoods = [float(np.exp(np.mean(lps[-n:]))) for lps, n in zip(reward_logprobs, n_actions)]
        return likelihoods, gen_logprobs, tokens, state_len

    def _score_action_only(
        self, system_prompt: str, state_messages: list[dict[str, str]], target_action: str,
    ) -> tuple[list[float], list[int], int, float]:
        """
        Score the logged action with no thought (the actions-only baseline).

        Returns:
            tuple: the action's logprobs, the (state + action) token ids, the state's length, and p(x | s).
        """
        gen_logprobs, reward_logprobs, tokens, state_len, _ = self._score(system_prompt, state_messages, [[target_action]])
        likelihood = float(np.exp(np.mean(reward_logprobs[0]))) if reward_logprobs[0] else 0.0
        return gen_logprobs[0], tokens[0], state_len, likelihood

    # ------------------------------
    # Action-first completions ("both")
    # ------------------------------
    def _add_action_first_steps(self, groups: list[TrajectoryGroup]) -> None:
        """
        Add each thought's action-first completion (the reversal prompt, then the sampled thought) to
        its step's group, as a second single-step trajectory with the same advantage and reward.

        With `infer_thoughts`, each group holds one logged step's thoughts in sampling order, and
        `self._samples` holds each step's sampling call in the same order. A step whose thoughts came
        from the state-conditioned prompt has no action-first completion to add. The copies keep
        their originals' rewards, so reward means in the metrics do not change.
        """
        if not self.infer_thoughts:
            return
        if len(groups) != len(self._samples):
            logger.warning("Skipping action-first steps: %d groups but %d sampling calls", len(groups), len(self._samples))
            return
        for group, record in zip(groups, self._samples):
            if record["source"] != "action_first":
                continue
            new = []
            for trajectory, (tokens, logprobs) in zip(list(group.trajectories), record["samples"]):
                step = trajectory.episode_steps[0]
                af_step = step.model_copy(update={
                    "state_action_tokens": record["prompt"] + list(tokens),
                    "state_len": len(record["prompt"]),
                    "old_logprobs": list(logprobs),
                    "metrics": {**(step.metrics or {}), "action_first": 1.0},
                })
                new.append(Trajectory(episode_steps=[af_step], try_step=trajectory.try_step,
                                      discount_factor=trajectory.discount_factor, final_reward=trajectory.final_reward))
            group.trajectories.extend(new)
            group.final_rewards = list(group.final_rewards) + [t.final_reward for t in new]
            group.first_returns = group.get_first_returns()
