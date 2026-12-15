"""
Act-PRM environment over a base environment

We walk a base environment along a demonstration's actions, and let the Act-PRM generator write the
thought before each one. Each step takes a thought, plays the demonstrated action in the base
environment with that thought before it, and shows the next state and the next action to explain
(`state.action_target`, from `state.action_trajectory`). The reward (e.g., p(action | state,
thought)) comes from the generator, as in act-prm-tinker's `AsyncActPrmEnvWithBaseEnv`.

A demonstration can span several of the base env's episodes (e.g., an ARC-AGI-3 playthrough's
levels): {"start": the base env's start sample (a key of `base_env.get_start_samples()`),
"session_id": the base env's session to play in, "episodes": each episode's actions (tool-call
arguments)}. When the base env ends an episode, we follow its `next_sample_id` into the next one,
in the same session (e.g., the next level of the same game), with a fresh context: each episode
starts with the base env's own prompt, as a rollout's would.

Unlike act-prm-tinker's version, actions are native tool calls (the base env's own tools, e.g.,
arc_agi3_simple's one tool per game action), and observations may hold images. As there, a state holds the episode so
far as `prior_messages` + `model_response` + `new_messages` (here, the base env's), in the env's
message format; the generator's `get_messages_from_state` turns them into the policy's context. Each
earlier action is an assistant turn with its thought, in a thought style (`get_thought_parts`):
- "commentary": the thought as the turn's text, before the tool call
- "tagged": the same, inside <thought> tags
- "thinking": the thought as the model's native thinking

Example:
    >>> env = AsyncActPrmEnvWithBaseEnv(base_env=ArcAgi3SimpleEnv(), demonstrations={...})
    >>> state = env.reset(sample_id=0)
    >>> while True:  # get_messages_from_state(state): the context; state.action_target: the action to explain
    ...     result = env.step(current_state=state, thought="I'll call ACTION1 to see what moves.")
    ...     state = result.state
    ...     if result.done:
    ...         break
"""

import importlib
import json
import logging
import threading
from typing import Any

from pydantic import ConfigDict, Field

from ...llm_handlers.types import ActionFromLLM
from ..base import Environment
from ..types import EnvironmentState, EnvironmentStepResult

logger = logging.getLogger(__name__)

THOUGHT_BOS, THOUGHT_EOS = "<thought>", "</thought>"
THOUGHT_STYLES = ("tagged", "commentary", "thinking")
# Asked for a thought, the native thinking first restates the request ("We need to write the
# thought...", 33 of 36 base-model samples), often quoting the action it was given. An in-character
# opening keeps it a player's thought (0 of 12 restated or quoted the action) that ends in ~90 tokens
THINKING_LEAD = "Looking at the latest frame,"


def get_thought_parts(thought: str, thought_style: str = "tagged") -> list[dict[str, Any]]:
    """
    Return a thought as an assistant message's content parts, in a thought style.
    """
    if thought_style == "thinking":
        return [{"type": "thinking", "thinking": thought}]
    text = f"{THOUGHT_BOS}\n{thought}\n{THOUGHT_EOS}" if thought_style == "tagged" else thought
    return [{"type": "text", "text": text}]

# Demonstration loaders, by name: "module:function", called as function(path, max_actions)
DEMONSTRATION_LOADERS = {
    "arc_human_playthroughs": "act_prm.environments.arc_agi3.human_traces:load_playthroughs",
}


class ActPrmBaseEnvState(EnvironmentState):
    """
    State of the Act-PRM environment: the context before the next demonstrated action
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    demonstration_id: int  # the demonstration's index in its split
    episode_index: int  # which of the demonstration's episodes we are in (e.g., the level)
    num_episodes: int
    action_trajectory: list[dict[str, Any]]  # this episode's demonstrated actions (tool-call arguments)
    action_step_id: int  # the next action's index in `action_trajectory`
    action_target: dict[str, Any] | None  # the next action to explain (None: done)
    thoughts: list[str] = Field(default_factory=list)  # this episode's thoughts so far, one per action
    base_env_state: Any = Field(default=None, exclude=True, repr=False)  # the base env's state (e.g., its frame)


class ActPrmBaseEnvStepResult(EnvironmentStepResult):
    """
    Step result of the Act-PRM environment
    """

    state: ActPrmBaseEnvState
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any] | None = None
    base_result: Any = Field(default=None, exclude=True, repr=False)  # the base env's step result (e.g., a level's outcome)


def get_tool_call(name: str, args: dict[str, Any], call_id: str) -> Any:
    """
    Return a tool call for an assistant message (the renderer's `ToolCall`).
    """
    from tinker_cookbook.renderers import ToolCall

    return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)), id=call_id)


class AsyncActPrmEnvWithBaseEnv(Environment):
    """
    Act-PRM environment that walks a base environment along demonstrations
    """

    def __init__(
        self,
        base_env: Environment,
        demonstrations: dict[str, Any],
        thought_style: str = "commentary",
        keep_images: int = 2,
        tool_name: str = "game_action",
        split: str = "train",
        **kwargs: Any,
    ) -> None:
        """
        Args:
            base_env (Environment): The environment to act in. It must have `get_start_samples()`, and
                take a `session_id` in `reset`; its final states name the next episode
                (`next_sample_id`). If it has `close_session(state)`, we call it when a demonstration
                ends.
            demonstrations (dict[str, Any]): Which demonstrations to load: `name` (a key of
                `DEMONSTRATION_LOADERS`), `path`, `max_actions` (cut each demonstration at an
                episode boundary to at most this many actions; None: no cut), and `max_levels` (keep
                at most each demonstration's first this many episodes; None: all).
            thought_style (str): How a thought appears before its action: "commentary", "tagged" or
                "thinking".
            keep_images (int): Observations that keep their images, newest first, in the policy's
                context (for the generator's `get_messages_from_state`).
            tool_name (str): The tool every action calls, unless the base env names each action's tool
                (`base_env.action_to_tool_call(action) -> (name, arguments)`).
            split (str): The split to draw demonstrations from (the base env's split of the same name).
        """
        super().__init__(split=split, **kwargs)
        if thought_style not in THOUGHT_STYLES:
            raise ValueError(f"thought_style must be one of {THOUGHT_STYLES}, got {thought_style!r}")
        self.base_env = base_env
        self.demonstrations = dict(demonstrations)
        self.thought_style = thought_style
        self.keep_images = keep_images
        self.tool_name = tool_name
        self._lock = threading.Lock()  # The base env's sessions are not thread-safe; its calls are fast
        self.datasets = self.init_data()

    def init_data(self) -> dict[str, list[dict[str, Any]]]:
        """
        Load the demonstrations, and give each split the ones that start in the base env's split.
        """
        module_name, function_name = DEMONSTRATION_LOADERS[self.demonstrations["name"]].split(":")
        load = getattr(importlib.import_module(module_name), function_name)
        demos = load(self.demonstrations["path"], self.demonstrations.get("max_actions"),
                     max_levels=self.demonstrations.get("max_levels"))
        datasets = {}
        for split in self.base_env.datasets:
            self.base_env.split = split
            starts = self.base_env.get_start_samples()
            datasets[split] = [demo for demo in demos if demo["start"] in starts]
        self.base_env.split = self.split
        logger.info("act_prm_base_env: %s demonstrations", {s: len(d) for s, d in datasets.items()})
        return datasets

    def _get_state(self, demonstration_id: int, episode_index: int, base_env_state: Any, action_step_id: int,
                   thoughts: list[str], timestep: int, metadata: dict[str, Any] | None = None) -> ActPrmBaseEnvState:
        """
        Return the state before an episode's action `action_step_id`: the base env's messages so far,
        and the next demonstrated action.
        """
        demo = self.datasets[self.split][demonstration_id]
        trajectory = demo["episodes"][episode_index]
        return ActPrmBaseEnvState(
            system_prompt=base_env_state.system_prompt,
            prior_messages=list(base_env_state.prior_messages or []),
            model_response=base_env_state.model_response,
            new_messages=list(base_env_state.new_messages),
            tools=base_env_state.tools,
            sample_id=base_env_state.sample_id,
            generation_id=base_env_state.generation_id,
            batch_id=base_env_state.batch_id,
            try_step=base_env_state.try_step,
            timestep=timestep,
            split=self.split,
            metadata=metadata or dict(base_env_state.metadata or {}),
            demonstration_id=demonstration_id,
            episode_index=episode_index,
            num_episodes=len(demo["episodes"]),
            action_trajectory=trajectory,
            action_step_id=action_step_id,
            action_target=trajectory[action_step_id] if action_step_id < len(trajectory) else None,
            thoughts=list(thoughts),
            base_env_state=base_env_state,
        )

    def _start_episode(self, base_sample_id: int, session_id: str, generation_id: int, batch_id: int,
                       restart: bool = False) -> Any:
        """
        Start a base env episode in the demonstration's session (a fresh context); `restart` starts the
        session's game over (a demonstration's first episode).
        """
        with self._lock:
            self.base_env.split = self.split
            return self.base_env.reset(sample_id=base_sample_id, generation_id=generation_id, batch_id=batch_id,
                                       session_id=session_id, restart=restart)

    def _session_id(self, demo: dict[str, Any], generation_id: int, batch_id: int) -> str:
        return f"{demo['session_id']}/{generation_id}/{batch_id}"

    # -----
    # Reset
    # -----
    def reset(self, sample_id: int = 0, generation_id: int = 0, try_step: int = 0, batch_id: int = 0,
              **kwargs: Any) -> ActPrmBaseEnvState:
        """
        Start a demonstration: its first episode in the base env, before its first action.
        """
        demonstration_id = self.adjust_sample_id(sample_id)
        demo = self.datasets[self.split][demonstration_id]
        with self._lock:
            self.base_env.split = self.split
            start = self.base_env.get_start_samples()[demo["start"]]
        base_env_state = self._start_episode(start, self._session_id(demo, generation_id, batch_id), generation_id, batch_id,
                                             restart=True)
        return self._get_state(demonstration_id, 0, base_env_state, 0, [], 0)

    async def reset_async(self, **kwargs: Any) -> ActPrmBaseEnvState:
        return self.reset(**kwargs)

    # ----
    # Step
    # ----
    def step(self, **kwargs: Any) -> ActPrmBaseEnvStepResult:
        """
        Play the next demonstrated action with a thought before it; see `_step_impl`
        """
        return self._step_impl(**kwargs)

    async def step_async(self, **kwargs: Any) -> ActPrmBaseEnvStepResult:
        return self._step_impl(**kwargs)

    def _step_impl(
        self,
        current_state: ActPrmBaseEnvState,
        thought: str | None = None,
        parsed_actions: list[ActionFromLLM] | None = None,
        reward: float = 0.0,
        **kwargs: Any,
    ) -> ActPrmBaseEnvStepResult:
        """
        Add the thought and the demonstrated action to the context, and play the action in the base
        env. When the base env's episode ends, start the demonstration's next episode, or finish.

        Args:
            current_state (ActPrmBaseEnvState): The state before the action.
            thought (str | None): The thought before the action (None or "": no thought).
            parsed_actions (list[ActionFromLLM] | None): Alternatively, the generated reply: we take
                the first message's text as the thought (as act-prm-tinker's version does).
            reward (float): The thought's reward, from the generator.
        """
        if current_state.action_target is None:
            raise ValueError("The demonstration has no actions left: reset first")
        if thought is None and parsed_actions:
            thought = next((a.text or "" for a in parsed_actions if a.type == "message"), "")
        thought = (thought or "").strip()

        demo = self.datasets[self.split][current_state.demonstration_id]
        step_id, args = current_state.action_step_id, current_state.action_target
        call_id = f"call_{step_id}"
        # The base env names each action's tool (e.g., arc_agi3_simple: one tool per game action);
        # otherwise every action calls `tool_name` with the action as its arguments
        to_call = getattr(self.base_env, "action_to_tool_call", None)
        name, arguments = to_call(args) if to_call is not None else (self.tool_name, args)
        reply = {"role": "assistant", "content": get_thought_parts(thought, self.thought_style) if thought else [],
                 "tool_calls": [get_tool_call(name, arguments, call_id)]}
        call = ActionFromLLM(role="assistant", type="function_call", name=name, arguments=arguments, call_id=call_id)
        model_response = current_state.model_response or []
        current_messages = [*current_state.prior_messages,
                            *([model_response] if isinstance(model_response, dict) else model_response),
                            *current_state.new_messages]
        with self._lock:  # The base env's next state: prior_messages = current_messages, model_response = [reply]
            base_result = self.base_env.step(parsed_actions=[call], current_state=current_state.base_env_state,
                                             model_response=[reply], current_messages=current_messages)

        step_id += 1
        thoughts = [*current_state.thoughts, thought]
        episode_left = step_id < len(current_state.action_trajectory)
        metadata = {**(base_result.info or {}), "base_reward": float(base_result.reward), "reward": reward,
                    "episode_done": bool(base_result.done)}
        timestep = current_state.timestep + 1
        session_id = self._session_id(demo, current_state.generation_id, current_state.batch_id)

        if not base_result.done and episode_left:  # Next action of this episode
            state = self._get_state(current_state.demonstration_id, current_state.episode_index, base_result.state,
                                    step_id, thoughts, timestep, metadata)
            return ActPrmBaseEnvStepResult(state=state, reward=reward, done=False, truncated=False, info=metadata, base_result=base_result)

        if base_result.done != (not episode_left):  # The demonstration and the base env disagree on the episode's end
            logger.warning("Episode %d of demonstration %d: the base env %s with %d demonstrated actions left",
                           current_state.episode_index, current_state.demonstration_id,
                           "ended" if base_result.done else "did not end", len(current_state.action_trajectory) - step_id)
        next_episode = current_state.episode_index + 1
        next_sample_id = base_result.state.next_sample_id
        if base_result.done and not episode_left and next_episode < len(demo["episodes"]) and next_sample_id is not None:
            base_env_state = self._start_episode(next_sample_id, session_id, current_state.generation_id,
                                                 current_state.batch_id)
            state = self._get_state(current_state.demonstration_id, next_episode, base_env_state, 0, [], timestep,
                                    {**metadata, "new_episode": True})
            return ActPrmBaseEnvStepResult(state=state, reward=reward, done=False, truncated=False, info=metadata, base_result=base_result)

        # The demonstration is over
        if hasattr(self.base_env, "close_session"):  # Free the session's game
            with self._lock:
                self.base_env.close_session(base_result.state)
        state = self._get_state(current_state.demonstration_id, current_state.episode_index, base_result.state,
                                step_id, thoughts, timestep, {**metadata, "done": True})
        state.action_target = None
        return ActPrmBaseEnvStepResult(state=state, reward=reward, done=True, truncated=False, info=metadata, base_result=base_result)
