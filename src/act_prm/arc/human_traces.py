"""
Human ARC-AGI-3 playthroughs as action-only logs, replayed through our environment

The public games dataset (`public_games-dataset/<game>/<guid>.recording.jsonl`) holds one human
playthrough per file: the opening frame, then one line per action with the frame it produced and
the levels completed so far. We keep each playthrough's level-1 segment (the actions up to the one
that completes level 1), and replay it through `ArcAgi3Env` with the v10 framing (the best setup of
show-dont-tell-arc's prompt search, notebook 3.3):
- `frame_image: only`: each observation attaches the current frame as a 512x512 image (8 px per
  cell) and no text grid; the text keeps the status line, a summary of the cells that changed, and
  the available actions
- `image_frames: 1`: one frame per image (no strip)
- `keep_images: 2`: the two newest observations keep their images (before / after); older ones keep
  their text only
- `reset_ends_attempt: false`, `max_resets_per_try: 2`, and a budget of 2x the human baseline per
  try (`level_budget_multiplier: 2`)
- reasoning `effort: 0.3`

Replaying (rather than rendering the recorded frames ourselves) gives exactly the observations a
policy sees in a rollout. We check that every replayed frame equals the recorded one, and that the
level completes on the same action as the human's.

A segment is kept when, under the rollout rules, it is a successful single try: at most
`2 x baseline` actions and at most 2 RESETs.

What the replay check found (2026-12-11): 22 games replay; we drop
- ft09: its recordings use keyboard actions, and our version of the game offers only ACTION6
- segments where the human hit an in-game GAME_OVER and played on (that ends a try in our env)
In s5i5, frames differ from the recording in up to 6 action-counter cells of the bottom row, and the
level completes on the human's action: we accept frames within `MAX_CELLS_DIFFERING` cells.
Some recordings (all of cn04's) start with an action instead of the opening RESET: their first
action belongs to the segment, and there is no recorded opening frame to check.
"""

import copy
import glob
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .arc_env.arc_agi3 import ArcAgi3Env
from .llm_types import ActionFromLLM

# The v10 env settings (show-dont-tell-arc notebook 3.3), with no narration: the human logs hold
# actions only, and Act-PRM supplies the thoughts
V10_ENV = {
    "eval_games": [],
    "test_games": [],
    "operation_mode": "offline",
    "environments_dir": "data/arc_agi3/environment_files",
    "level_budget_multiplier": 2.0,
    "max_level_actions_multiplier": 5.0,
    "reset_ends_attempt": False,
    "max_resets_per_try": 2,
    "reward_exponent": 1.0,
    "frame_image": "only",
    "image_frames": 1,
    "narrate": False,
    "num_tries": 1,
}
V10_KEEP_IMAGES = 2
V10_EFFORT = 0.3

# The frozen split of show-dont-tell-arc (configs/environments/arc_agi3/public_split.yaml): games
# stratified by input type, drawn once with random.Random(0)
TEST_GAMES = ["ar25", "dc22", "g50t", "r11l", "sc25", "sp80", "su15", "vc33"]

DATASET_DIR = "../show-dont-tell-arc/notebooks/data/public_games-dataset"
MAX_CELLS_DIFFERING = 8  # A replayed frame matches the recording within this many cells (s5i5: up to 6 counter cells)


@dataclass
class HumanTrace:
    """
    One human's level-1 segment, replayed through the environment.

    Attributes:
        game (str): The game name (e.g., "lp85").
        guid (str): The recording's id.
        baseline (int): The level's human-baseline actions (the official one, from the toolkit).
        actions (list[dict[str, Any]]): Each `game_action` call's arguments, in order.
        observations (list[dict[str, Any]]): The environment's message before each action, and the
            one after the last: `role` ("user" for the first, "tool" after), `text`, `image` (base64
            PNG, or None).
        system_prompt (str): The environment's system prompt.
        tools (list[dict[str, Any]]): The environment's tool descriptions (`game_action`).
        frames_matched (int): Replayed frames equal to the recorded ones.
        num_resets (int): RESETs in the segment.
    """

    game: str
    guid: str
    baseline: int
    actions: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    system_prompt: str
    tools: list[dict[str, Any]]
    frames_matched: int = 0
    num_resets: int = 0
    checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HumanTrace":
        return cls(**data)


def get_action_name(action_input: dict[str, Any]) -> str:
    """
    Return a recorded action's name: the recordings use ids (0 = RESET, 1-7 = ACTION1-7) or names.
    """
    action_id = action_input["id"]
    if isinstance(action_id, str):
        return action_id.upper()
    return "RESET" if int(action_id) == 0 else f"ACTION{int(action_id)}"


def get_action_args(action_input: dict[str, Any]) -> dict[str, Any]:
    """
    Return a recorded action as `game_action` arguments ({"action"}, plus "x" and "y" for ACTION6).
    """
    args: dict[str, Any] = {"action": get_action_name(action_input)}
    if args["action"] == "ACTION6":
        data = action_input.get("data") or {}
        args.update(x=int(data["x"]), y=int(data["y"]))
    return args


def load_recording(path: str) -> list[dict[str, Any]]:
    """
    Return a recording's steps (each line's `data`), skipping lines without an action.
    """
    with open(path) as file:
        steps = [json.loads(line).get("data", {}) for line in file]
    return [step for step in steps if "action_input" in step and step.get("frame")]


def get_level1_segment(steps: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """
    Return the steps after the opening frame up to the one that completes level 1, or None if the
    human never completed it.
    """
    segment = []
    start = 1 if get_action_name(steps[0]["action_input"]) == "RESET" else 0  # No opening RESET: no opening frame
    for step in steps[start:]:
        segment.append(step)
        if step["levels_completed"] >= 1:
            return segment
    return None


def make_env(game: str, **overrides: Any) -> ArcAgi3Env:
    """
    Return an environment for one game with the v10 settings.
    """
    return ArcAgi3Env(train_games=[game], **{**V10_ENV, **overrides})


def get_observation(state: Any) -> dict[str, Any]:
    """
    Return the environment's newest message as {"role", "text", "image"}.
    """
    message = state.new_messages[-1]
    role = "tool" if message.get("role") == "tool" else "user"
    text = str(message.get("output") if role == "tool" else message.get("content"))
    images = list(state.observation_images or [])
    return {"role": role, "text": text, "image": images[-1] if images else None}


def replay_segment(game: str, guid: str, steps: list[dict[str, Any]], segment: list[dict[str, Any]]) -> HumanTrace:
    """
    Replay a level-1 segment through a fresh environment, checking each frame against the recording.

    Args:
        game (str): The game name.
        guid (str): The recording's id.
        steps (list[dict[str, Any]]): The recording (its first step holds the opening frame).
        segment (list[dict[str, Any]]): The level-1 actions (`get_level1_segment`).

    Returns:
        HumanTrace: The replayed trace; `checks` holds what matched.
    """
    # A large budget, with no RESET cap: the replay must follow the human; we filter by the rollout
    # rules afterwards. The prompt does not show the budget (`announce_budget: false`)
    env = make_env(game, level_budget_multiplier=1000.0, max_level_actions_multiplier=None, max_resets_per_try=None)
    state = env.reset(sample_id=0, generation_id=0)
    baseline = int(env._game_infos[state.game_id].baseline_actions[0])
    observations = [get_observation(state)]
    has_opening = get_action_name(steps[0]["action_input"]) == "RESET"
    opening_matches = bool(np.array_equal(np.array(state.last_grid), np.array(steps[0]["frame"][-1]))) if has_opening else None
    actions, matched, errors, done_at, max_diff = [], 0, [], None, 0
    for index, step in enumerate(segment):
        args = get_action_args(step["action_input"])
        call = ActionFromLLM(role="assistant", type="function_call", name="game_action", arguments=args, call_id=f"call_{index}")
        result = env.step(parsed_actions=[call], model_response=None, current_state=state)
        state = result.state
        actions.append(args)
        observations.append(get_observation(state))
        if observations[-1]["text"].startswith(("Unknown action", "RESET is not", "ACTION6 needs")) or " is not available now" in observations[-1]["text"]:
            errors.append(index)
        if result.done:
            done_at = index
            break
        num_diff = int((np.array(state.last_grid) != np.array(step["frame"][-1])).sum())
        max_diff = max(max_diff, num_diff)
        matched += int(num_diff <= MAX_CELLS_DIFFERING)
    checks = {
        "opening_frame_matches": opening_matches,  # None: the recording has no opening frame
        "max_cells_differing": max_diff,
        "frames_matched": matched,
        "frames_checked": len(segment) - 1,  # The completing action ends the episode, with no new frame
        "completed_on_human_action": done_at == len(segment) - 1 and observations[-1]["text"].startswith("# LEVEL 1 COMPLETE"),
        "rejected_actions": errors,
        "level_complete_text": observations[-1]["text"][:120],
    }
    return HumanTrace(
        game=game, guid=guid, baseline=baseline, actions=actions, observations=observations,
        system_prompt=state.system_prompt if hasattr(state, "system_prompt") else "",
        tools=list(getattr(state, "tools", None) or []), frames_matched=matched,
        num_resets=sum(a["action"] == "RESET" for a in actions), checks=checks,
    )


def is_valid(trace: HumanTrace) -> bool:
    """
    Return whether a replayed trace matched the recording and completed level 1 on the human's
    last action.
    """
    c = trace.checks
    return (c["opening_frame_matches"] is not False and c["frames_matched"] == c["frames_checked"]
            and c["completed_on_human_action"] and not c["rejected_actions"])


def fits_single_try(trace: HumanTrace, budget_multiplier: float = V10_ENV["level_budget_multiplier"],
                    max_resets: int = V10_ENV["max_resets_per_try"]) -> bool:
    """
    Return whether a trace is a successful single try under the rollout rules.
    """
    return len(trace.actions) <= int(np.ceil(budget_multiplier * trace.baseline)) and trace.num_resets <= max_resets


def build_traces(games: list[str], dataset_dir: str = DATASET_DIR) -> list[HumanTrace]:
    """
    Replay every recording's level-1 segment of each game.
    """
    traces = []
    for game in [g for g in games if g != "ft09"]:  # ft09's recordings use actions our version lacks
        for path in sorted(glob.glob(os.path.join(dataset_dir, game, "*.recording.jsonl"))):
            steps = load_recording(path)
            segment = get_level1_segment(steps) if steps else None
            if segment:
                guid = os.path.basename(path).split(".")[0]
                traces.append(replay_segment(game, guid, steps, segment))
    return traces


def save_traces(traces: list[HumanTrace], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as file:
        for trace in traces:
            file.write(json.dumps(trace.to_dict()) + "\n")


def load_traces(path: str) -> list[HumanTrace]:
    with open(path) as file:
        return [HumanTrace.from_dict(json.loads(line)) for line in file]


# -------------------------------
# The policy's context at a step
# -------------------------------
def get_tool_call(args: dict[str, Any], index: int) -> dict[str, Any]:
    """
    Return a `game_action` call as a chat message's tool call.
    """
    from tinker_cookbook.renderers import ToolCall

    return ToolCall(function=ToolCall.FunctionBody(name="game_action", arguments=json.dumps(args)), id=f"call_{index}")


def get_state_messages(trace: HumanTrace, t: int, thoughts: list[str] | None = None,
                       keep_images: int = V10_KEEP_IMAGES) -> list[dict[str, Any]]:
    """
    Return the conversation a policy sees before action `t` (no system prompt or tools): the task
    prompt, then each earlier action as a `game_action` call and the environment's reply. The newest
    `keep_images` observations keep their images (`ChatContext` with `keep_images`).

    Args:
        trace (HumanTrace): The trace.
        t (int): The action to predict (0-indexed).
        thoughts (list[str] | None): Thoughts to show before the earlier actions (the first
            `len(thoughts)` of them), as each assistant turn's text.
        keep_images (int): Observations that keep their images, newest first.

    Returns:
        list[dict[str, Any]]: The messages, with content parts ({"type": "text"} / {"type": "image"}).
    """
    messages = []
    image_indices = []
    for i in range(t + 1):
        obs = trace.observations[i]
        parts = [{"type": "text", "text": obs["text"]}]
        if obs["image"]:
            parts.append({"type": "image", "image": f"data:image/png;base64,{obs['image']}"})
            image_indices.append(len(messages))
        if obs["role"] == "tool":
            messages.append({"role": "tool", "content": parts, "tool_call_id": f"call_{i - 1}", "name": "game_action"})
        else:
            messages.append({"role": "user", "content": parts})
        if i < t:
            text = f"<thought>\n{thoughts[i]}\n</thought>" if thoughts is not None and i < len(thoughts) else ""
            messages.append({"role": "assistant", "content": [{"type": "text", "text": text}] if text else [],
                             "tool_calls": [get_tool_call(trace.actions[i], i)]})
    for index in image_indices[:max(0, len(image_indices) - keep_images)]:
        messages[index] = {**messages[index], "content": [p for p in messages[index]["content"] if p["type"] != "image"]}
    return copy.deepcopy(messages)


# ------
# Splits
# ------
def get_splits(traces: list[HumanTrace], seed: int = 0, max_train_actions: int | None = 60) -> dict[str, list[HumanTrace]]:
    """
    Split the usable traces (replayed exactly, a successful single try) by game.

    - `train`: traces of the train games (every public game but the 8 test games and ft09), less one
      held out per game; traces longer than `max_train_actions` are left out (E-step cost grows with
      length)
    - `eval_seen`: the held-out trace of each train game (an unseen playthrough of a seen game)
    - `eval_unseen`: one trace per test game (a game no training trace comes from)
    We hold out the trace closest to the game's median length, so eval traces are typical ones.

    Returns:
        dict[str, list[HumanTrace]]: The traces of each split.
    """
    rng = np.random.default_rng(seed)
    usable = [t for t in traces if is_valid(t) and fits_single_try(t)]
    splits: dict[str, list[HumanTrace]] = {"train": [], "eval_seen": [], "eval_unseen": []}
    for game in sorted({t.game for t in usable}):
        mine = [t for t in usable if t.game == game]
        median = float(np.median([len(t.actions) for t in mine]))
        held = min(mine, key=lambda t: (abs(len(t.actions) - median), t.guid))
        if game in TEST_GAMES:
            splits["eval_unseen"].append(held)
            continue
        splits["eval_seen"].append(held)
        rest = [t for t in mine if t is not held and (max_train_actions is None or len(t.actions) <= max_train_actions)]
        splits["train"].extend(rest)
    order = rng.permutation(len(splits["train"]))
    splits["train"] = [splits["train"][i] for i in order]
    return splits
