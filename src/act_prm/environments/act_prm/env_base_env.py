"""
Act-PRM environment over a base environment

We walk a base environment along a demonstration's actions (`base_env_state.action_trajectory`), and
let the Act-PRM generator write the thought before each one. Each step takes a thought, plays the
demonstrated action in the base environment with that thought before it, and shows the next state
and the next action to explain. The reward (e.g., p(action | state, thought)) comes from the
generator, as in act-prm-tinker's `AsyncActPrmEnvWithBaseEnv`.

Unlike act-prm-tinker's version, actions are native tool calls (the base env's own tool, e.g.
arc_agi3's `game_action`), observations may hold images, and the state keeps the conversation as
the policy sees it (`state.messages`, from `ChatContext`): the base env's prompt and observations,
and each earlier action as an assistant turn with its thought, in a thought style:
- "commentary": the thought as the turn's text, before the tool call
- "tagged": the same, inside <thought> tags
- "thinking": the thought as the model's native thinking

A step's thought goes into the context for every later state: later thoughts can build on it.

Example:
    >>> env = AsyncActPrmEnvWithBaseEnv(base_env=ArcAgi3SimpleEnv(), thought_style="commentary")
    >>> state = env.reset(sample_id=0)
    >>> while True:  # state.messages: the context; state.action_target: the action to explain
    ...     result = env.step(current_state=state, thought="I'll try ACTION1 to see what moves.")
    ...     state = result.state
    ...     if result.done:
    ...         break
"""

import copy
import json
import logging
import threading
from typing import Any

from pydantic import ConfigDict, Field

from ...llm_handlers.types import ActionFromLLM
from ..arc_agi3.context import THOUGHT_STYLES, ChatContext, get_thought_parts
from ..base import Environment
from ..types import EnvironmentState, EnvironmentStepResult

logger = logging.getLogger(__name__)


class ActPrmBaseEnvState(EnvironmentState):
    """
    State of the Act-PRM environment: the context before the next demonstrated action
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    action_target: dict[str, Any] | None  # the next demonstrated action's arguments (None: done)
    action_step_id: int  # its index in the trajectory
    action_trajectory: list[dict[str, Any]]  # the demonstrated actions' arguments
    thoughts: list[str] = Field(default_factory=list)  # the thoughts written so far, one per action
    messages: list[dict[str, Any]] = Field(default_factory=list, exclude=True, repr=False)  # the policy's context
    base_env_state: Any = Field(default=None, exclude=True, repr=False)
    context: Any = Field(default=None, exclude=True, repr=False)  # the ChatContext behind `messages`


class ActPrmBaseEnvStepResult(EnvironmentStepResult):
    """
    Step result of the Act-PRM environment
    """

    state: ActPrmBaseEnvState
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any] | None = None


def get_tool_call(name: str, args: dict[str, Any], call_id: str) -> Any:
    """
    Return a tool call for an assistant message (the renderer's `ToolCall`).
    """
    from tinker_cookbook.renderers import ToolCall

    return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)), id=call_id)


class AsyncActPrmEnvWithBaseEnv(Environment):
    """
    Act-PRM environment that walks a base environment along its demonstrated actions
    """

    def __init__(
        self,
        base_env: Environment,
        thought_style: str = "commentary",
        keep_images: int = 2,
        tool_name: str = "game_action",
        split: str = "train",
        **kwargs: Any,
    ) -> None:
        """
        Args:
            base_env (Environment): The environment to act in. Its states must have
                `action_trajectory` (each action's tool-call arguments) and `tools`.
            thought_style (str): How a thought appears before its action: "commentary", "tagged" or
                "thinking".
            keep_images (int): Observations that keep their images, newest first.
            tool_name (str): The base env's tool for actions.
            split (str): The split to draw samples from.
        """
        super().__init__(split=split, **kwargs)
        if thought_style not in THOUGHT_STYLES:
            raise ValueError(f"thought_style must be one of {THOUGHT_STYLES}, got {thought_style!r}")
        self.base_env = base_env
        self.base_env.split = split
        self.thought_style = thought_style
        self.keep_images = keep_images
        self.tool_name = tool_name
        self.datasets = self.init_data()
        self._lock = threading.Lock()  # The base env may not be thread-safe; its calls are fast

    def init_data(self) -> dict[str, list[Any]]:
        """
        Use the base env's samples
        """
        return self.base_env.datasets

    def _get_state(self, base_env_state: Any, context: ChatContext, action_trajectory: list[dict[str, Any]],
                   action_step_id: int, thoughts: list[str], timestep: int, metadata: dict[str, Any] | None = None) -> ActPrmBaseEnvState:
        """
        Return the state before action `action_step_id`, with a snapshot of the context.
        """
        done = action_step_id >= len(action_trajectory)
        return ActPrmBaseEnvState(
            system_prompt=context.system_prompt,
            new_messages=list(base_env_state.new_messages),
            model_response=None,
            prior_messages=[],
            tools=context.tools,
            sample_id=base_env_state.sample_id,
            generation_id=base_env_state.generation_id,
            batch_id=base_env_state.batch_id,
            try_step=base_env_state.try_step,
            timestep=timestep,
            split=self.split,
            metadata=metadata or dict(base_env_state.metadata or {}),
            action_target=None if done else action_trajectory[action_step_id],
            action_step_id=action_step_id,
            action_trajectory=action_trajectory,
            thoughts=list(thoughts),
            messages=copy.deepcopy(context.messages),
            base_env_state=base_env_state,
            context=context,
        )

    # -----
    # Reset
    # -----
    def reset(self, sample_id: int = 0, generation_id: int = 0, try_step: int = 0, batch_id: int = 0,
              **kwargs: Any) -> ActPrmBaseEnvState:
        """
        Start the base env's episode, before its first demonstrated action
        """
        with self._lock:
            self.base_env.split = self.split
            base_env_state = self.base_env.reset(sample_id=sample_id, generation_id=generation_id, try_step=try_step,
                                                 batch_id=batch_id)
        context = ChatContext(keep_images=self.keep_images, keep_thinking=self.thought_style == "thinking",
                              tool_name=self.tool_name)
        context.start(base_env_state)
        return self._get_state(base_env_state, context, list(base_env_state.action_trajectory), 0, [], 0)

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
        Add the thought and the demonstrated action to the context, play the action in the base env,
        and move to the next action.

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

        step_id = current_state.action_step_id
        args = current_state.action_target
        call_id = f"call_{step_id}"
        context: ChatContext = current_state.context
        reply = {"role": "assistant", "content": get_thought_parts(thought, self.thought_style) if thought else [],
                 "tool_calls": [get_tool_call(self.tool_name, args, call_id)]}
        context.add_reply(reply)
        call = ActionFromLLM(role="assistant", type="function_call", name=self.tool_name, arguments=args, call_id=call_id)
        with self._lock:
            base_result = self.base_env.step(parsed_actions=[call], current_state=current_state.base_env_state)
        context.observe(base_result.state)

        step_id += 1
        done = step_id >= len(current_state.action_trajectory)
        if base_result.done and not done:
            logger.warning("The base env ended its episode %d actions before the demonstration did",
                           len(current_state.action_trajectory) - step_id)
            done = True
        metadata = {**(base_result.info or {}), "base_reward": float(base_result.reward), "reward": reward, "done": done}
        new_state = self._get_state(base_result.state, context, current_state.action_trajectory, step_id,
                                    [*current_state.thoughts, thought], current_state.timestep + 1, metadata)
        if done:
            new_state.action_target = None
        return ActPrmBaseEnvStepResult(state=new_state, reward=reward, done=done, truncated=False, info=metadata)
