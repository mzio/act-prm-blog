"""
Tools for the ARC-AGI-3 environment
"""

from typing import Any

from ..base import BaseTool

# Describe each action in the official docs' words (docs.arcprize.org/actions), plus the human
# keybindings from the tool descriptions of the ARC-AGI-3-Agents starter templates. A human player
# gets the same information from the keyboard layout. Semantics vary by game.
ACTION_DESCRIPTIONS = {
    "RESET": "Restarts the current level from its beginning (only after you have acted on it)",
    "ACTION1": "Simple action - varies by game (semantically mapped to up; keys W / Up)",
    "ACTION2": "Simple action - varies by game (semantically mapped to down; keys S / Down)",
    "ACTION3": "Simple action - varies by game (semantically mapped to left; keys A / Left)",
    "ACTION4": "Simple action - varies by game (semantically mapped to right; keys D / Right)",
    "ACTION5": (
        "Simple action - varies by game (e.g., interact, select, rotate, attach/detach, execute, "
        "etc.; keys Space / F)"
    ),
    "ACTION6": "Complex action requiring x,y coordinates (0-63 range); a mouse click at (x, y)",
    "ACTION7": "Simple undo action (key Z)",
}
GAME_ACTION_NAMES = list(ACTION_DESCRIPTIONS)


# Describe RESET this way when a RESET ends the attempt (arc_agi3 `reset_ends_attempt: true`)
RESET_ENDS_ATTEMPT_DESCRIPTION = (
    "Restarts the current level from its beginning (only after you have acted on it). This ENDS "
    "your current attempt as failed; if you have attempts left, the next one starts fresh"
)


def get_action_descriptions(reset_ends_attempt: bool = False) -> dict[str, str]:
    """
    Return the action descriptions, with RESET's matched to the reset rule.

    Args:
        reset_ends_attempt (bool): Whether the agent's RESET ends its attempt.

    Returns:
        dict[str, str]: Description of each action name.
    """
    if not reset_ends_attempt:
        return dict(ACTION_DESCRIPTIONS)
    return {**ACTION_DESCRIPTIONS, "RESET": RESET_ENDS_ATTEMPT_DESCRIPTION}


def describe_actions(reset_ends_attempt: bool = False) -> str:
    """
    Format the action descriptions as one bullet per action.

    Args:
        reset_ends_attempt (bool): Whether the agent's RESET ends its attempt.

    Returns:
        str: The bullet list, in `ACTION_DESCRIPTIONS` order.
    """
    return "\n".join(f"- {name}: {desc}" for name, desc in get_action_descriptions(reset_ends_attempt).items())


class GameActionTool(BaseTool):
    """
    Submit one action to the game.

    The environment executes the call in `step`. `__call__` does nothing.

    Attributes:
        reset_ends_attempt (bool): Whether the agent's RESET ends its attempt. The RESET
            description depends on it.
    """

    name = "game_action"

    def __init__(self, reset_ends_attempt: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.reset_ends_attempt = bool(reset_ends_attempt)

    def __call__(self, **kwargs: Any) -> str:  # pragma: no cover - env.step handles the call
        return "[game_action handled by the environment]"

    def get_tool_desc(self) -> dict[str, Any]:
        """
        Return the tool description for function calling.
        """
        return {
            "type": "function",
            "name": self.name,
            "description": (
                "Take ONE action in the game. Only the actions listed as available in the latest "
                "observation can be used. Every action, including RESET, counts toward your "
                "action total."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": GAME_ACTION_NAMES,
                        "description": "The action to take. " + "; ".join(
                            f"{name}: {desc}"
                            for name, desc in get_action_descriptions(self.reset_ends_attempt).items()
                        ) + ".",
                    },
                    "x": {
                        "type": "integer",
                        "description": "ACTION6 only: column to click, 0-63 (0 is the left edge).",
                    },
                    "y": {
                        "type": "integer",
                        "description": "ACTION6 only: row to click, 0-63 (0 is the top edge).",
                    },
                },
                "required": ["action"],
            },
        }
