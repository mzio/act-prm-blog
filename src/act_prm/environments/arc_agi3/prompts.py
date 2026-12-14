"""
Prompts for the ARC-AGI-3 environment

We state no game rules: the agent has to discover each game's goal and mechanics. Action meanings
(`tools.ACTION_DESCRIPTIONS`) come from docs.arcprize.org/actions plus the human keybindings, i.e.,
what a human player knows.
"""

SYSTEM_PROMPT = (
    "You are playing an interactive puzzle game. You are not told its rules or its goal: "
    "discover them by acting and observing how the game responds."
)

GRID_DESCRIPTION = {
    "hex": (
        "The game is a 64x64 grid. Each cell is one hex digit, 0-f, naming one of 16 colors. "
        "Coordinates are (x, y) with (0, 0) at the top-left: x is the column (read it off the "
        "ruler above the grid) and y is the row (the `y=` label)."
    ),
    "list": (
        "The game is a 64x64 grid, one list of 64 integers (colors 0-15) per row. Coordinates "
        "are (x, y) with (0, 0) at the top-left: x is the index within a row, y is the row."
    ),
}

# Point the task prompt's grid section to the system prompt's image section, when images are on
GRID_IMAGE_NOTE = " Each observation also attaches an image of the game; the system prompt explains it."
GRID_IMAGE_ONLY = (
    "You see the game as images only, with no text grid. The system prompt explains how to read "
    "them."
)

# Describe how we render images, in a section appended to the system prompt when images are on
IMAGE_SYSTEM_SECTION = """

## How you see the game

{description}"""
IMAGE_DESCRIPTION = (
    "Each observation attaches each frame as an image of the game's 64x64 grid of cells. Each cell "
    "is a {scale}x{scale}-pixel block in one of 16 colors, so the image is {px}x{px} pixels. "
    "Coordinates are (x, y) in CELLS, with (0, 0) at the top-left: x is the column and y is the "
    "row. A cell's coordinates are its pixel position divided by {scale}, rounded down. For "
    "example, pixel ({ex_px}, {ey_px}) is cell ({ex}, {ey})."
)
STRIP_DESCRIPTION = (
    "Each observation attaches one image of your last {num_frames} frames side by side, oldest on "
    "the left. Labels above the panels name them: {labels}. A gray panel means there is no frame "
    "there yet. Each panel is the game's 64x64 grid of cells, and each cell is a {scale}x{scale}-"
    "pixel block in one of 16 colors. Coordinates are (x, y) in CELLS of the current frame (the "
    "rightmost panel), with (0, 0) at its top-left: x is the column and y is the row. The current "
    "panel's top-left pixel is ({x0}, {y0}). A cell's coordinates are therefore "
    "((pixel_x - {x0}) // {scale}, (pixel_y - {y0}) // {scale})."
)
# Add this to the image description when the observation also has the text grid
IMAGE_WITH_TEXT_NOTE = (
    " The observation text also shows the current frame as a text grid. The image and the text "
    "grid show the same cells and the same coordinates."
)

# Stand in for a frame's text grid with `frame_image: only` and `image_frames` > 1
STRIP_FRAME_PLACEHOLDER = "[this frame: the rightmost panel of the attached image]"

TASK_PROMPT_TEMPLATE = """# Game `{game_name}` -- level {level_number} of {num_levels}

{system_prompt}

Complete the current level in as FEW actions as possible. Every action counts, including RESET and actions spent on attempts that fail, so explore deliberately.

## The grid

{grid_description}

## Actions

Call `game_action` with exactly one action per turn. Only actions listed as available can be used;
for ACTION6 pass `x` and `y`.
{action_list}

{attempt_note}## Current observation

{observation}"""

# The task prompt when each action is its own tool (`ArcAgi3SimpleEnv`): the declared tools describe the
# actions, so the prompt lists none
TASK_PROMPT_TEMPLATE_TOOLS = """# Game `{game_name}` -- level {level_number} of {num_levels}

{system_prompt}

Complete the current level in as FEW actions as possible. Every action counts, including RESET and actions spent on attempts that fail, so explore deliberately.

## The grid

{grid_description}

## Actions

Each action is a tool: call exactly one per turn. Only the actions available now are declared, and they can change as you play.

{attempt_note}## Current observation

{observation}"""

NO_ACTION_TOOL_REPLY = (
    "No action was parsed. Respond with exactly one call to one of the declared action tools."
)

BUDGET_NOTE = "You have {budget} actions for each attempt at this level.\n\n"

ATTEMPTS_NOTE = (
    "If an attempt fails (the game ends, or you run out of actions for the attempt), the level "
    "restarts for another attempt, up to {max_attempts} attempts in total.\n\n"
)

NARRATE_NOTE = (
    "## Narrate as you play\n\n"
    "Before EVERY `game_action`, write 1-3 short sentences: what you have learned about the game "
    "so far (what the actions do, what seems to be the goal), and what you are trying next.\n\n"
)
NARRATE_REMINDER = "(Before acting: briefly note what you learned and what you will try next.)"

# General play tips (`play_tips`), from the failures of the RL runs (notebook 3.0, 2.5, 2.9, 2.15). None
# of them names a game's rules: they hold for any game
PLAY_TIPS_NOTE = (
    "## Play carefully\n\n"
    "- A RESET throws away your progress on the level. Use it only when you are stuck in a state "
    "you cannot undo.\n"
    "- An action that undoes your previous one (opposite moves, toggling back and forth) wastes "
    "both. Commit to one direction, and check what it changed.\n"
    "- A bar or strip that changes by one step with every action you take is usually a count of "
    "the actions you have left, not progress toward the goal.\n\n"
)

# Use the Standard system prompt of the official benchmarking harness (arc-agi-3-benchmarking,
# BenchmarkingAgent._build_system_prompt) without its last sentence. That sentence describes their
# free-text action parsing ("the final action mentioned in your reply will be executed"). Our
# tool-call protocol replaces it.
OFFICIAL_SYSTEM_PROMPT = (
    "You are playing a game. Your goal is to win. Include any context you want to carry "
    "forward in your reply, along with the action you want to take."
)
OFFICIAL_ACTION_NOTE = (
    "\n\n## Commentary and actions\n\n"
    "Before each action, write a short commentary in the first person. The commentary itself cannot "
    "act: describing a click or a key press does nothing. The only way to act is to call one of the "
    "declared action tools. So refer to actions by their tool names, not as clicks or key presses: for "
    "example, \"ACTION1 moved the blue square up one row, so I'll call ACTION1 again to bring it to "
    "the red circle\", or \"I'll try ACTION6 at (12, 40) to see whether the gray cell there responds\"."
)

# Tell the policy how to narrate (`ArcActPrmLLM(action_note=True)`): its text before a tool call is
# first-person commentary that cannot act, and says in plain words what the next action does and why,
# without its tool name (a commentary that only echoes "I'll call ACTION4" carries no reasoning)
_COMMENTARY_EXAMPLES = (
    "For example: \"The blue square slid one row up and now sits beside the red circle, so next I want "
    "to move it right onto the circle\", or \"Nothing changed when I tried the gray cell, so I want to "
    "try the larger gray block below it instead\"."
)
ACTION_NOTE = (
    "\n\n## Commentary and actions\n\n"
    "Before each `game_action` call, write a short commentary in the first person: what the latest "
    "frame shows that matters (what your last action changed, or that nothing changed), then what you "
    "want your next action to achieve and why. The commentary itself cannot act: the only way to act "
    "is to call `game_action`. Say what you will do in plain words (e.g., move the marker down, or try "
    "the gray cell), not by the actions' schema names (ACTION1, ACTION6). " + _COMMENTARY_EXAMPLES
)
# The same note for the per-action tools (`TASK_PROMPT_TEMPLATE_TOOLS`): each action is its own tool
ACTION_NOTE_TOOLS = (
    "\n\n## Commentary and actions\n\n"
    "Before each action, write a short commentary in the first person: what the latest frame shows "
    "that matters (what your last action changed, or that nothing changed), then what you want your "
    "next action to achieve and why. The commentary itself cannot act: the only way to act is to call "
    "one of the declared action tools. Say what you will do in plain words (e.g., move the marker "
    "down, or try the gray cell), not by the tools' names (ACTION1, ACTION6). " + _COMMENTARY_EXAMPLES
)

# Store this in place of the frames when `record_frames` is off. The policy's prompt gets the real
# frames in its place (`ArcAgi3State.policy_only_text`).
FRAMES_NOT_RECORDED = "[frames shown to the agent; not recorded]"

NO_ACTION_REPLY = (
    "No `game_action` call was parsed. Respond with exactly one `game_action` tool call, "
    "choosing from the available actions."
)
# With narration on, ask for the narration too, so the model doesn't drop it to fix the tool call
NO_ACTION_REPLY_NARRATE = (
    "No `game_action` call was parsed. Respond with your narration (what you learned, and what you "
    "will try next), while making sure you also end on exactly one `game_action` tool call, choosing "
    "from the available actions."
)
