"""
Types for LLM handlers
"""

from typing import Any

from pydantic import BaseModel


class ActionFromLLM(BaseModel):
    """
    One parsed piece of an LLM reply.

    A reply holds text messages (`type="message"`) and tool calls (`type="function_call"`).
    Environments take a list of these in `step(parsed_actions=...)`.

    Attributes:
        role (str): Message role, e.g., "assistant".
        type (str): "message" or "function_call".
        text (str | None): Message text.
        call_id (str | None): Tool call ID. The tool result refers back to it.
        name (str | None): Tool name.
        arguments (dict[str, Any] | None): Tool call arguments.
    """

    role: str
    type: str
    text: str | None = None
    call_id: str | None = None
    name: str | None = None
    arguments: dict[str, Any] | None = None


class ContextFullError(ValueError):
    """
    The prompt alone fills the model's context window: the episode cannot take another turn.
    """
