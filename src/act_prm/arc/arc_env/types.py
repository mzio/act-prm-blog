"""
Environment objects and types
"""

from typing import Any

from pydantic import BaseModel


class EnvironmentState(BaseModel):
    """
    State of the environment after a step.

    Generators read the messages and tools from this state to build the next model input.

    Attributes:
        system_prompt (str): System prompt for the policy.
        new_messages (list[dict[str, Any]]): Messages the environment added this step.
        model_response (dict[str, Any] | Any | None): Model response that produced this state.
        prior_messages (list[dict[str, Any]]): Messages before this step.
        tools (list[dict[str, Any]]): Tool descriptions for function calling.
        user_id (str): Key for per-user memory. arc_agi3 uses the game name.
        task_prompt (str | None): Short description of the sample, for retrieval.
        default_context (list[dict[str, Any]] | None): Few-shot examples, if any.
    """

    system_prompt: str
    new_messages: list[dict[str, Any]]
    model_response: dict[str, Any] | Any | None
    prior_messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    # Other metadata / info
    sample_id: int = 0
    generation_id: int = 0
    batch_id: int = 0
    timestep: int = 0
    try_step: int = 0
    split: str | None = None
    metadata: dict[str, Any] | None = None
    user_id: str = "user"  # Per-user (here: per-game) memory key
    # The episode to play next, set on an episode's final state. None ends the playthrough. arc_agi3
    # sets the same level's next try after a failed try, or the next level after a solved one
    next_sample_id: int | None = None
    next_try_step: int = 0

    # Other metadata helpful for ICL or retrieval
    task_prompt: str | None = None  # e.g., a short description of the sample
    default_context: list[dict[str, Any]] | None = None  # e.g., few-shot examples


class EnvironmentStepResult(BaseModel):
    """
    Result of one environment step, in Gym order.

    Attributes:
        state (EnvironmentState): State after the step.
        reward (float): Reward for the step.
        done (bool): Whether the episode ended.
        truncated (bool): Whether a limit (e.g., max turns) ended the episode.
        info (dict[str, Any] | None): Step metrics.
    """

    state: EnvironmentState
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any] | None = None
