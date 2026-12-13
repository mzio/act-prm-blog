"""
Simple ARC-AGI-3 environment: one level of one game per episode, from a human's playthrough

Each sample is a human's level segment (`data/arc_human_traces/levels.jsonl`, built by
`scripts/arc_build_human_traces.py`). `reset` starts the game with the `arc-agi` toolkit, replays the
human's actions for the earlier levels (so the level starts from the human's game state), and shows
the level's first frame. `step` plays one `game_action` call. The state also keeps the human's
actions for the level (`action_trajectory`), so `AsyncActPrmEnvWithBaseEnv` can walk them.

Compared to `ArcAgi3Env` (env.py), we keep one framing (show-dont-tell-arc's v10: images only,
512x512, one frame per image, a diff line) and one try per episode, with no shared game session,
retries, scorecard, or frame saving. Each episode owns its game, so episodes can run concurrently.
The observations equal `ArcAgi3Env`'s with the v10 settings (and so the stored human traces'),
see `scripts/check_arc_env_simple.py`.

A prompt is built from `prompts.py`:
- system prompt: `SYSTEM_PROMPT` + `IMAGE_SYSTEM_SECTION` (how to read the images)
- first user message: `TASK_PROMPT_TEMPLATE` (game and level, `SYSTEM_PROMPT` again, `GRID_IMAGE_ONLY`,
  the action list from `tools.describe_actions`), ending with the first observation
- each tool result: "Action taken." (or the level's outcome, or why an action was refused), then
  the observation
- an observation: the state and levels line, an image placeholder (the image rides along in
  `state.observation_images`), what changed since the last frame, and the available actions
"""

import base64
import json
import logging
import math
from typing import Any

import numpy as np
from pydantic import ConfigDict, Field

from ...llm_handlers.types import ActionFromLLM
from ..base import Environment
from ..types import EnvironmentState, EnvironmentStepResult
from .human_traces import TEST_GAMES, HumanTrace, get_splits
from .prompts import (
    GRID_IMAGE_ONLY,
    IMAGE_DESCRIPTION,
    IMAGE_SYSTEM_SECTION,
    NO_ACTION_REPLY,
    SYSTEM_PROMPT,
    TASK_PROMPT_TEMPLATE,
)
from .render import LEVEL_SCORE_CAP, describe_diff, frame_to_png, get_level_score
from .tools import GAME_ACTION_NAMES, GameActionTool, describe_actions

logger = logging.getLogger(__name__)


class ArcAgi3SimpleState(EnvironmentState):
    """
    State of one level episode

    We keep the toolkit's game on the environment (`ArcAgi3SimpleEnv._games`, by `episode_key`), and
    never serialize the frame or its images.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    episode_key: str
    game: str  # e.g., "lp85"
    guid: str  # the human recording
    level: int  # 0-indexed
    num_levels: int
    baseline: int  # the level's human-baseline actions
    budget: int  # actions allowed in the episode
    turn_limit: int  # model turns allowed in the episode
    level_actions: int = 0  # actions played on the level
    actions_since_reset: int = 0  # at 0, RESET is not available
    action_trajectory: list[dict[str, Any]]  # the human's `game_action` arguments for the level
    last_grid: Any = Field(default=None, exclude=True, repr=False)
    observation_images: list[str] = Field(default_factory=list, exclude=True, repr=False)  # base64 PNGs


class ArcAgi3SimpleStepResult(EnvironmentStepResult):
    """
    Step result of the simple ARC-AGI-3 environment
    """

    state: ArcAgi3SimpleState
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any] | None = None


def load_samples(traces_path: str) -> list[HumanTrace]:
    """
    Load the human level segments without their observations (we replay them instead).
    """
    traces = []
    with open(traces_path) as file:
        for line in file:
            data = json.loads(line)
            data["observations"] = []
            traces.append(HumanTrace.from_dict(data))
    return traces


class ArcAgi3SimpleEnv(Environment):
    """
    ARC-AGI-3 levels from human playthroughs, one level per episode
    """

    def __init__(
        self,
        traces_path: str = "data/arc_human_traces/levels.jsonl",
        environments_dir: str = "data/arc_agi3/environment_files",
        test_games: list[str] | None = None,
        max_train_actions: int | None = 100,
        eval_levels: int = 3,
        level_budget_multiplier: float = 2.0,
        reward_exponent: float = 1.0,
        image_scale: int = 8,
        max_diff_cells: int = 40,
        max_turns: int | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        seed: int = 0,
        split: str = "train",
        **kwargs: Any,
    ) -> None:
        """
        Args:
            traces_path (str): The human level segments (`HumanTrace`s, one JSON per line).
            environments_dir (str): The toolkit's downloaded game files.
            test_games (list[str] | None): Games held out for "test" and "eval" (None: `TEST_GAMES`).
            max_train_actions (int | None): Longest train segment, in actions.
            eval_levels (int): Levels per test game in the "eval" split (one segment each).
            level_budget_multiplier (float): Actions allowed per episode, as a multiple of the level's
                human baseline.
            reward_exponent (float): Power of the efficiency ratio in the reward of a solved level:
                `min((baseline / actions)^exponent, 1.15)`. 2 is the official RHAE score.
            image_scale (int): Pixels per cell (8: 512x512 images).
            max_diff_cells (int): Most changed cells the diff line lists one by one.
            max_turns (int | None): Model turns per episode (None: 1.25x the budget, plus 20).
            system_prompt (str): The system prompt (before the section on images).
            seed (int): Seed for the train order.
            split (str): The split `reset` draws from: "train", "eval" or "test".
        """
        super().__init__(max_turns=max_turns, seed=seed, split=split, **kwargs)
        self.traces_path = traces_path
        self.environments_dir = environments_dir
        self.test_games = list(test_games or TEST_GAMES)
        self.max_train_actions = max_train_actions
        self.eval_levels = eval_levels
        self.level_budget_multiplier = level_budget_multiplier
        self.reward_exponent = reward_exponent
        self.image_scale = image_scale
        self.max_diff_cells = max_diff_cells

        image_section = IMAGE_SYSTEM_SECTION.format(description=IMAGE_DESCRIPTION.format(
            scale=image_scale, px=64 * image_scale, ex_px=12 * image_scale + image_scale // 2,
            ey_px=32 * image_scale + 1, ex=12, ey=32,
        ))
        self.base_system_prompt = system_prompt
        self.system_prompt = system_prompt + image_section
        self.game_tool = GameActionTool()

        self._arcade = self.init_arcade()
        self._game_infos = {info.game_id: info for info in self._arcade.get_environments()}
        self._games: dict[str, Any] = {}  # episode_key -> the toolkit's game
        self.datasets = self.init_data()

    # -----
    # Setup
    # -----
    def init_arcade(self) -> Any:
        """
        Return the toolkit client, offline (from the downloaded game files).
        """
        from arc_agi import Arcade, OperationMode

        return Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=self.environments_dir)

    def init_data(self) -> dict[str, list[dict[str, Any]]]:
        """
        Split the usable human segments by game (`human_traces.get_splits`), and give each the actions
        that reach its level: the same human's segments of the earlier levels.
        """
        traces = load_samples(self.traces_path)
        by_guid: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = {}
        for trace in traces:
            by_guid.setdefault((trace.game, trace.guid), {})[trace.level] = trace.actions
        splits = get_splits(traces, seed=self.seed, max_train_actions=self.max_train_actions,
                            eval_levels=self.eval_levels)

        def to_sample(trace: HumanTrace) -> dict[str, Any]:
            earlier = by_guid[(trace.game, trace.guid)]
            prefix = [args for level in range(trace.level) for args in earlier[level]]
            return {"game": trace.game, "guid": trace.guid, "level": trace.level, "baseline": trace.baseline,
                    "actions": trace.actions, "prefix_actions": prefix}

        datasets = {name: [to_sample(t) for t in split] for name, split in splits.items()}
        logger.info("arc_agi3_simple: %s", {name: len(samples) for name, samples in datasets.items()})
        return datasets

    def get_game_id(self, game: str) -> str:
        """
        Return a game's newest versioned id (e.g., "ls20" -> "ls20-9607627b").
        """
        matches = sorted(g for g in self._game_infos if g == game or g.split("-")[0] == game)
        if not matches:
            raise ValueError(f"Unknown ARC-AGI-3 game {game!r}")
        return matches[-1]

    # -----------
    # Observation
    # -----------
    def get_available_actions(self, frame: Any, actions_since_reset: int) -> list[str]:
        """
        Return the actions available now: the game's own, plus RESET once the level has something
        to reset.
        """
        from arcengine import GameAction

        names = [GameAction.from_id(a).name for a in frame.available_actions if GameAction.from_id(a).name != "RESET"]
        return ["RESET", *names] if actions_since_reset > 0 else names

    def render_observation(self, frame: Any, prev_grid: Any | None, num_levels: int,
                           actions_since_reset: int) -> tuple[str, Any, list[str]]:
        """
        Return an observation's text, the grid it shows, and its image (base64 PNG).
        """
        frames = list(frame.frame or [])
        grid = frames[-1]
        parts = [f"State: {frame.state.name}  |  Levels completed: {frame.levels_completed} of {num_levels}"]
        if len(frames) > 1:
            parts.append(f"(Your action produced {len(frames)} animation frames; showing the last 1.)")
        parts.append(f"Frame:\n[image 1: this frame, {self.image_scale} px per cell]")
        parts.append(f"Change since your last observation: {describe_diff(prev_grid, grid, self.max_diff_cells)}")
        parts.append("Available actions: " + ", ".join(self.get_available_actions(frame, actions_since_reset)))
        image = base64.b64encode(frame_to_png(grid, self.image_scale)).decode("ascii")
        return "\n\n".join(parts), grid, [image]

    # -----
    # Reset
    # -----
    def reset(self, sample_id: int = 0, generation_id: int = 0, try_step: int = 0, batch_id: int = 0,
              **kwargs: Any) -> ArcAgi3SimpleState:
        """
        Start a level: start its game, replay the human's earlier levels, and show the first frame.
        """
        from arcengine import GameAction

        sample = self.datasets[self.split][self.adjust_sample_id(sample_id)]
        game_id = self.get_game_id(sample["game"])
        game = self._arcade.make(game_id)
        if game is None:
            raise RuntimeError(f"arc_agi could not create {game_id}")
        frame = self.own_frames(game.observation_space)
        actions_since_reset = 0
        for args in sample["prefix_actions"]:  # Reach the level as the human did
            if self.check_action(args, frame, actions_since_reset) is not None:
                continue  # A refused action (e.g., RESET at a level's start) is never played
            levels_completed = frame.levels_completed
            frame = self.play(game, GameAction, args)
            new_level = frame.levels_completed > levels_completed
            actions_since_reset = 0 if args["action"] == "RESET" or new_level else actions_since_reset + 1
        if frame.levels_completed != sample["level"]:
            raise RuntimeError(f"{game_id}: replaying {sample['guid']} reached level {frame.levels_completed + 1}, "
                               f"not {sample['level'] + 1}")

        num_levels = len(self._game_infos[game_id].baseline_actions)
        observation, grid, images = self.render_observation(frame, None, num_levels, actions_since_reset=0)
        prompt = TASK_PROMPT_TEMPLATE.format(
            game_name=sample["game"], level_number=sample["level"] + 1, num_levels=num_levels,
            system_prompt=self.base_system_prompt, grid_description=GRID_IMAGE_ONLY,
            action_list=describe_actions(), attempt_note="", observation=observation,
        )
        budget = max(1, math.ceil(self.level_budget_multiplier * sample["baseline"]))
        episode_key = f"{self.split}/{sample_id}/{generation_id}/{batch_id}/{try_step}"
        self._games[episode_key] = (game, frame)
        return ArcAgi3SimpleState(
            system_prompt=self.system_prompt,
            new_messages=[{"role": "user", "content": prompt}],
            model_response=None,
            prior_messages=[],
            tools=[self.game_tool.get_tool_desc()],
            # Step-wise metadata
            sample_id=sample_id,
            generation_id=generation_id,
            batch_id=batch_id,
            try_step=try_step,
            timestep=0,
            split=self.split,
            task_prompt=f"Game {sample['game']}, level {sample['level'] + 1} of {num_levels}",
            metadata={"game": sample["game"], "level": sample["level"] + 1, "guid": sample["guid"]},
            # ARC-AGI-3 fields
            episode_key=episode_key,
            game=sample["game"],
            guid=sample["guid"],
            level=sample["level"],
            num_levels=num_levels,
            baseline=sample["baseline"],
            budget=budget,
            turn_limit=self.max_turns or math.ceil(1.25 * (budget + 1)) + 20,
            action_trajectory=list(sample["actions"]),
            last_grid=grid,
            observation_images=images,
        )

    @staticmethod
    def play(game: Any, game_action_cls: Any, args: dict[str, Any]) -> Any:
        """
        Play one action on the toolkit's game; return the new frame (we copy its grids, which the
        toolkit reuses).
        """
        action = game_action_cls.from_name(args["action"])
        data = {"x": args["x"], "y": args["y"]} if args["action"] == "ACTION6" else {}
        if data:
            action.set_data(data)
        frame = game.step(action, data=data)
        if frame is None:
            raise RuntimeError(f"arc_agi failed to play {args}")
        return ArcAgi3SimpleEnv.own_frames(frame)

    @staticmethod
    def own_frames(frame: Any) -> Any:
        """
        Copy a frame's grids: the toolkit reuses its arrays, so a later step would change them.
        """
        frame.frame = [np.array(grid, copy=True) for grid in (frame.frame or [])]
        return frame

    # ----
    # Step
    # ----
    def step(self, **kwargs: Any) -> ArcAgi3SimpleStepResult:
        """
        Play one step; see `_step_impl`
        """
        return self._step_impl(**kwargs)

    def check_action(self, args: dict[str, Any], frame: Any, actions_since_reset: int) -> str | None:
        """
        Return why a `game_action` call cannot be played (None if it can). A refused call costs no
        action.
        """
        name = str(args.get("action", "")).strip().upper()
        available = self.get_available_actions(frame, actions_since_reset)
        if name not in GAME_ACTION_NAMES:
            return f"Unknown action {name!r}. Choose one of: {', '.join(available)}."
        if name == "RESET" and actions_since_reset == 0:
            return "RESET is not available: the level is already at its start."
        if name not in available:
            return f"{name} is not available now. Choose one of: {', '.join(available)}."
        if name == "ACTION6":
            x, y = args.get("x"), args.get("y")
            if not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 63 for v in (x, y)):
                return f"ACTION6 needs integer x and y in 0-63; got x={x!r}, y={y!r}."
        return None

    def _step_impl(
        self,
        parsed_actions: list[ActionFromLLM],
        current_state: ArcAgi3SimpleState,
        model_response: Any = None,
        current_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ArcAgi3SimpleStepResult:
        """
        Play the reply's first `game_action` call, and say what happened.
        """
        from arcengine import GameAction, GameState

        game, frame = self._games[current_state.episode_key]
        level = current_state.level
        level_actions = current_state.level_actions
        actions_since_reset = current_state.actions_since_reset
        grid, images = current_state.last_grid, []
        done, truncated, reward = False, False, 0.0
        env_messages: list[dict[str, Any]] = []

        calls = [a for a in parsed_actions if a.type == "function_call"]
        game_calls = [a for a in calls if a.name == self.game_tool.name]
        if not game_calls:  # Ask for a call; no action is played
            other = ", ".join(sorted({a.name or "?" for a in calls}))
            env_messages.append({"role": "user", "content": f"Unknown tool(s): {other}. {NO_ACTION_REPLY}" if calls else NO_ACTION_REPLY})
        else:
            call = game_calls[0]
            args = dict(call.arguments or {})
            args["action"] = str(args.get("action", "")).strip().upper()
            error = self.check_action(args, frame, actions_since_reset)
            if error is not None:
                output = f"Action not taken (no action was counted): {error}"
            else:
                frame = self.play(game, GameAction, args)
                level_actions += 1
                actions_since_reset = 0 if args["action"] == "RESET" else actions_since_reset + 1
                if frame.levels_completed > level or frame.state == GameState.WIN:
                    done = True
                    reward = get_level_score(current_state.baseline, level_actions, True, exponent=self.reward_exponent)
                    score = get_level_score(current_state.baseline, level_actions, True)
                    output = (f"# LEVEL {level + 1} COMPLETE (in {level_actions} actions).\n"
                              f"Level score (RHAE): {score:.3f} (max RHAE = {LEVEL_SCORE_CAP:g})")
                elif frame.state == GameState.GAME_OVER or level_actions >= current_state.budget:
                    done = True
                    reason = ("the game ended (GAME_OVER)" if frame.state == GameState.GAME_OVER
                              else "you ran out of actions for this attempt")
                    output = f"# LEVEL {level + 1} FAILED: {reason}.\nLevel score (RHAE): 0.000 (max RHAE = {LEVEL_SCORE_CAP:g})"
                else:
                    output = "Action taken."
            if len(game_calls) > 1:
                output += f"\n\n(Only your first game_action was executed; {len(game_calls) - 1} more ignored.)"
            if not done:
                observation, grid, images = self.render_observation(frame, grid, current_state.num_levels, actions_since_reset)
                output = f"{output}\n\n{observation}"
            env_messages.append({"role": "tool", "type": "function_call_output", "call_id": call.call_id, "output": output})

        timestep = current_state.timestep + 1
        if not done and timestep >= current_state.turn_limit:
            done, truncated = True, True
            env_messages.append({"role": "user", "content": (
                f"# LEVEL {level + 1} FAILED: the episode reached its limit of {current_state.turn_limit} turns.")})
        if done:
            self._games.pop(current_state.episode_key, None)
        else:
            self._games[current_state.episode_key] = (game, frame)

        metadata = {**(current_state.metadata or {}), "reward": reward, "done": done, "truncated": truncated,
                    "level_actions": level_actions, "solved": float(done and reward > 0)}
        new_state = current_state.model_copy(update={
            "new_messages": env_messages,
            "model_response": model_response,
            "prior_messages": current_messages or [],
            "timestep": timestep,
            "level_actions": level_actions,
            "actions_since_reset": actions_since_reset,
            "last_grid": grid,
            "observation_images": images,
            "metadata": metadata,
        })
        return ArcAgi3SimpleStepResult(state=new_state, reward=reward, done=done, truncated=truncated, info=metadata)


class AsyncArcAgi3SimpleEnv(ArcAgi3SimpleEnv):
    """
    Asynchronous simple ARC-AGI-3 environment
    """

    async def reset_async(self, **kwargs: Any) -> ArcAgi3SimpleState:
        """
        Asynchronous reset -> assumes `reset` is fast (the toolkit plays ~1 ms per action)
        """
        return super().reset(**kwargs)

    async def step_async(self, **kwargs: Any) -> ArcAgi3SimpleStepResult:
        """
        Asynchronous step -> assumes `step` is fast
        """
        return super().step(**kwargs)
