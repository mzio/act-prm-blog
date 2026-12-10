"""
Swap the env's policy-only text into a message (vendored from show-dont-tell-arc's
`strl.llm_handlers.anthropic_format.with_policy_only_text`)
"""

from typing import Any


def with_policy_only_text(text: str, state: Any) -> str:
    """
    Replace placeholders in a message with the environment's policy-only text.

    arc_agi3 with `record_frames: false` stores a placeholder where each frame goes. Only the
    prompt we send to the policy gets the real frames.

    Args:
        text (str): Message text, possibly with placeholders.
        state (Any): Environment state. We read `state.policy_only_text` if it exists.

    Returns:
        str: The text the policy sees.
    """
    for placeholder, policy_text in (getattr(state, "policy_only_text", None) or {}).items():
        text = text.replace(placeholder, policy_text)
    return text
