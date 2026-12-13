"""
Simple ARC-AGI-3 environment

The same game logic as `ArcAgi3Env` (env.py) with its v10 settings, in fewer lines:
- each sample is one level of one game, `(game_id, level)`, listed game by game in level order
- a live game session (the `arc-agi` toolkit's game) persists across a game's levels: `reset` starts
  a level's episode in the session, with a fresh task prompt, and `step` plays one `game_action`
- a level's episode ends when it is solved, fails (GAME_OVER, or its attempt budget runs out), or
  hits the turn limit. Its final state names the episode to play next (`next_sample_id`,
  `next_try_step`): the next level after a solve, the same level's next try after a failure (while
  `num_tries` and the level's total action cap allow one), or None to stop
- `reset` raises `SkipSample` for a level the session cannot play (already solved, not reached yet,
  given up on, or out of tries or actions)

We keep one framing: each observation attaches the current frame as a 512x512 image (no text
grid), with a line on what changed. We leave out env.py's other styles (text grids, frame strips,
the official harness's turn text), narration, play tips, multi-attempt episodes, scorecards, and
frame saving.

Unlike env.py, which keeps one session per game, we key sessions by `(game_id, session_id)`: several
playthroughs of a game (e.g., one per human demonstration) can run at once. `reset` takes the
`session_id` (default "0").

Each game action is its own tool (`tools.SimpleActionTool`, `tools.ClickActionTool` for ACTION6 with
x and y), and a state declares only the actions available then (`state.tools`, named in
`state.available_actions`): RESET once the level has something to reset (and the try has RESETs
left), and the game's own actions. The prompts describe no actions; the tool declaration does.

A prompt is built from `prompts.py`:
- system prompt: `SYSTEM_PROMPT` + `IMAGE_SYSTEM_SECTION` (how to read the images)
- a level's first user message: `TASK_PROMPT_TEMPLATE_TOOLS` (game and level, `SYSTEM_PROMPT`,
  `GRID_IMAGE_ONLY`, a note that actions are tools), ending with the first observation
- each tool result: "Action taken." (or the level's outcome, or why an action was refused), then the
  next observation
- an observation: the state and levels line, an image placeholder, and what changed since the last
  frame. The frame itself rides on the message, as `"images"`: base64
  PNGs. Messages stay in the env's format (a tool result is {"role": "tool", "type":
  "function_call_output", "call_id", "name", "output", "images"}); the generator's
  `get_messages_from_state` turns a state's messages into chat messages for the renderer, and keeps
  the newest images
"""

import base64
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import ConfigDict, Field

from ...llm_handlers.types import ActionFromLLM
from ..base import Environment, SkipSample
from ..types import EnvironmentState, EnvironmentStepResult
from .prompts import (
    GRID_IMAGE_ONLY,
    IMAGE_DESCRIPTION,
    IMAGE_SYSTEM_SECTION,
    NO_ACTION_TOOL_REPLY,
    SYSTEM_PROMPT,
    TASK_PROMPT_TEMPLATE_TOOLS,
)
from .render import LEVEL_SCORE_CAP, describe_diff, frame_to_png, get_level_score
from .tools import ACTION_TOOL_DESCRIPTIONS, from_tool_call, get_action_tool, to_tool_call

logger = logging.getLogger(__name__)

# The held-out games of show-dont-tell-arc's frozen split (configs/environments/arc_agi3/public_split.yaml)
TEST_GAMES = ["ar25", "dc22", "g50t", "r11l", "sc25", "sp80", "su15", "vc33"]
SYNTHETIC_GAME = re.compile(r"^s\d{3}$")  # Our synthetic games: s001, s002, ...


@dataclass
class GameSession:
    """
    One live play of one game, shared by the episodes of its levels

    Attributes:
        game_id (str): Versioned game ID, e.g., "ls20-9607627b".
        game (Any): The toolkit's game (arc_agi EnvironmentWrapper).
        baselines (list[int]): Human-baseline actions per level.
        frame (Any): The latest toolkit response (arcengine FrameDataRaw).
        level_actions (list[int]): Actions spent per level, across tries.
        level_solved (list[bool]): Whether each level was solved.
        level_resets (list[int]): RESETs the agent chose, per level.
        failed_level (int | None): The level whose last try failed.
        actions_since_reset (int): Actions since the level (re)started. At 0, RESET is not available
            (it would reset the whole game).
        active (bool): Whether an episode is in progress.
        try_start_actions (int): The level's action count when its current try began.
        try_start_resets (int): The level's RESET count when its current try began.
    """

    game_id: str
    game: Any
    baselines: list[int]
    frame: Any
    level_actions: list[int] = field(default_factory=list)
    level_solved: list[bool] = field(default_factory=list)
    level_resets: list[int] = field(default_factory=list)
    failed_level: int | None = None
    actions_since_reset: int = 0
    active: bool = False
    try_start_actions: int = 0
    try_start_resets: int = 0

    @property
    def levels_completed(self) -> int:
        return int(self.frame.levels_completed)


class ArcAgi3SimpleState(EnvironmentState):
    """
    State of one level's episode. The session lives on the environment (`session_key`); we never
    serialize the frame or its image.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_key: str  # "{game_id}/{session_id}"
    game_id: str
    level: int  # 0-indexed
    num_levels: int
    budget: int  # actions allowed in this try
    turn_limit: int  # model turns allowed in this episode
    try_actions: int = 0  # actions played in this try
    available_actions: list[str] = Field(default_factory=list)  # the actions declared as tools now
    last_grid: Any = Field(default=None, exclude=True, repr=False)  # the frame shown last (for the diff)


class ArcAgi3SimpleStepResult(EnvironmentStepResult):
    """
    Step result of the simple ARC-AGI-3 environment
    """

    state: ArcAgi3SimpleState
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any] | None = None


class ArcAgi3SimpleEnv(Environment):
    """
    ARC-AGI-3 games, one level per episode, with each game's levels chained in a live session
    """

    def __init__(
        self,
        train_games: list[str] | None = None,
        eval_games: list[str] | None = None,
        test_games: list[str] | None = None,
        environments_dir: str = "data/arc_agi3/environment_files",
        level_budget_multiplier: float = 2.0,
        max_level_actions_multiplier: float | None = 5.0,
        max_resets_per_try: int | None = 2,
        num_tries: int | None = 1,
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
            train_games (list[str] | None): Games of the train split, by name ("ls20") or versioned ID.
                None: every public game not in another split.
            eval_games (list[str] | None): Games of the eval split.
            test_games (list[str] | None): Games of the test split (None: `TEST_GAMES`).
            environments_dir (str): The toolkit's downloaded game files (played offline).
            level_budget_multiplier (float): Actions per try, as a multiple of the level's human
                baseline.
            max_level_actions_multiplier (float | None): Cap on a level's actions across all tries, as
                a multiple of its baseline (5 matches the official harness). None: no cap.
            max_resets_per_try (int | None): Most RESETs the agent may choose per try. None: no cap.
            num_tries (int | None): Most tries per level. None: until the level's action cap runs out.
            reward_exponent (float): Power of the efficiency ratio in a solved level's reward:
                `min((baseline / actions)^exponent, 1.15)`. 2 is the official RHAE score.
            image_scale (int): Pixels per cell (8: 512x512 images).
            max_diff_cells (int): Most changed cells the diff line lists one by one.
            max_turns (int | None): Model turns per episode (None: 1.25x the budget, plus 20).
            system_prompt (str): The system prompt (before the section on images).
            seed (int): Seed for shuffling.
            split (str): The split `reset` draws from: "train", "eval" or "test".
        """
        super().__init__(max_turns=max_turns, num_tries=num_tries, seed=seed, split=split, **kwargs)
        self.environments_dir = environments_dir
        self.level_budget_multiplier = level_budget_multiplier
        self.max_level_actions_multiplier = max_level_actions_multiplier
        self.max_resets_per_try = max_resets_per_try
        self.reward_exponent = reward_exponent
        self.image_scale = image_scale
        self.max_diff_cells = max_diff_cells

        image_section = IMAGE_SYSTEM_SECTION.format(description=IMAGE_DESCRIPTION.format(
            scale=image_scale, px=64 * image_scale, ex_px=12 * image_scale + image_scale // 2,
            ey_px=32 * image_scale + 1, ex=12, ey=32,
        ))
        self.base_system_prompt = system_prompt
        self.system_prompt = system_prompt + image_section

        self._arcade = self.init_arcade()
        self._game_infos = {info.game_id: info for info in self._arcade.get_environments()}
        self._sessions: dict[str, GameSession] = {}
        self.datasets = self.init_data(train_games, eval_games, list(TEST_GAMES if test_games is None else test_games))

    # -----
    # Setup
    # -----
    def init_arcade(self) -> Any:
        """
        Return the toolkit client, offline (from the downloaded game files).
        """
        from arc_agi import Arcade, OperationMode

        return Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=self.environments_dir)

    def get_game_id(self, game: str) -> str:
        """
        Return a game's newest versioned ID (e.g., "ls20" -> "ls20-9607627b").
        """
        matches = sorted(g for g in self._game_infos if g == game or g.split("-")[0] == game)
        if not matches:
            raise ValueError(f"Unknown ARC-AGI-3 game {game!r}")
        return matches[-1]

    def init_data(self, train_games: list[str] | None, eval_games: list[str] | None,
                  test_games: list[str]) -> dict[str, list[tuple[str, int]]]:
        """
        Return each split's samples, `(game_id, level)`, game by game in level order.
        """
        held_out = {self.get_game_id(g) for g in (eval_games or []) + test_games}
        split_games = {
            "train": ([self.get_game_id(g) for g in train_games] if train_games is not None else sorted(
                g for g in self._game_infos if g not in held_out and not SYNTHETIC_GAME.match(g.split("-")[0]))),
            "eval": [self.get_game_id(g) for g in (eval_games or [])],
            "test": [self.get_game_id(g) for g in test_games],
        }
        datasets = {
            name: [(g, level) for g in games for level in range(len(self._game_infos[g].baseline_actions))]
            for name, games in split_games.items()
        }
        logger.info("arc_agi3_simple: %s", {name: f"{len(games)} games, {len(datasets[name])} levels"
                                             for name, games in split_games.items()})
        return datasets

    def get_start_samples(self) -> dict[str, int]:
        """
        Return each game's level-1 sample in the current split, by game name (e.g., "ls20").
        """
        starts: dict[str, int] = {}
        for index, (game_id, level) in enumerate(self.datasets[self.split]):
            if level == 0:
                starts.setdefault(game_id.split("-")[0], index)
        return starts

    # --------
    # Sessions
    # --------
    def get_session(self, game_id: str, session_id: str) -> GameSession:
        """
        Return the session's live game, starting it (at level 1) the first time.
        """
        key = f"{game_id}/{session_id}"
        if key not in self._sessions:
            game = self._arcade.make(game_id)
            if game is None:
                raise RuntimeError(f"arc_agi could not create {game_id}")
            num_levels = len(self._game_infos[game_id].baseline_actions)
            self._sessions[key] = GameSession(
                game_id=game_id, game=game, baselines=[int(b) for b in self._game_infos[game_id].baseline_actions],
                frame=self.own_frames(game.observation_space), level_actions=[0] * num_levels,
                level_solved=[False] * num_levels, level_resets=[0] * num_levels,
            )
        return self._sessions[key]

    def close_session(self, state: ArcAgi3SimpleState) -> None:
        """
        Drop the game of a state's session (e.g., when a playthrough ends).
        """
        self._sessions.pop(state.session_key, None)

    @staticmethod
    def own_frames(frame: Any) -> Any:
        """
        Copy a frame's grids: the toolkit reuses its arrays, so a later step would change them.
        """
        frame.frame = [np.array(grid, copy=True) for grid in (frame.frame or [])]
        return frame

    def play(self, session: GameSession, name: str, args: dict[str, Any]) -> None:
        """
        Play one action on the session's game.
        """
        from arcengine import GameAction

        action = GameAction.from_name(name)
        data = {"x": args["x"], "y": args["y"]} if name == "ACTION6" else {}
        if data:
            action.set_data(data)
        frame = session.game.step(action, data=data)
        if frame is None:
            raise RuntimeError(f"arc_agi failed to play {name} {data} on {session.game_id}")
        session.frame = self.own_frames(frame)

    def get_budget(self, session: GameSession, level: int) -> int:
        """
        Return the actions allowed per try at a level.
        """
        return max(1, math.ceil(self.level_budget_multiplier * session.baselines[level]))

    def get_level_cap(self, session: GameSession, level: int) -> int | None:
        """
        Return the actions a level may use across all its tries (None: no cap).
        """
        if self.max_level_actions_multiplier is None:
            return None
        return math.ceil(self.max_level_actions_multiplier * session.baselines[level])

    def has_room_for_retry(self, session: GameSession, level: int) -> bool:
        """
        Return whether a new try fits under the level cap: it needs its RESET and one action.
        """
        cap = self.get_level_cap(session, level)
        return cap is None or session.level_actions[level] + 2 <= cap

    # -----------
    # Observation
    # -----------
    def get_available_actions(self, session: GameSession, level: int) -> list[str]:
        """
        Return the actions available now: the game's own, plus RESET once the level has something to
        reset (and the try has RESETs left).
        """
        from arcengine import GameAction

        names = [GameAction.from_id(a).name for a in session.frame.available_actions]
        names = [n for n in names if n != "RESET"]
        resets_left = (self.max_resets_per_try is None
                       or session.level_resets[level] - session.try_start_resets < self.max_resets_per_try)
        return ["RESET", *names] if session.actions_since_reset > 0 and resets_left else names

    @staticmethod
    def get_tools(available: list[str]) -> list[dict[str, Any]]:
        """
        Return the tool descriptions of the available actions.
        """
        return [get_action_tool(name).get_tool_desc() for name in available]

    @staticmethod
    def action_to_tool_call(action: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """
        Return an action ({"action": "ACTION6", "x": 31, "y": 60}) as a tool call (name, arguments), e.g.,
        for `AsyncActPrmEnvWithBaseEnv` to play a demonstrated action.
        """
        return to_tool_call(action)

    def render_observation(self, session: GameSession, level: int, prev_grid: Any | None) -> tuple[str, Any, list[str]]:
        """
        Return an observation's text, the grid it shows, and its image (base64 PNG).
        """
        frames = list(session.frame.frame or [])
        grid = frames[-1]
        parts = [f"State: {session.frame.state.name}  |  Levels completed: {session.levels_completed} of {len(session.baselines)}"]
        if len(frames) > 1:
            parts.append(f"(Your action produced {len(frames)} animation frames; showing the last 1.)")
        parts.append(f"Frame:\n[image 1: this frame, {self.image_scale} px per cell]")
        parts.append(f"Change since your last observation: {describe_diff(prev_grid, grid, self.max_diff_cells)}")
        image = base64.b64encode(frame_to_png(grid, self.image_scale)).decode("ascii")
        return "\n\n".join(parts), grid, [image]

    def get_metrics(self, session: GameSession, level: int) -> dict[str, Any]:
        """
        Return a level's metrics, for `state.metadata` and the step's `info`.
        """
        return {
            "game_id": session.game_id,
            "level": level + 1,
            "level_solved": float(session.level_solved[level]),
            "level_actions": float(session.level_actions[level]),
            "level_baseline_actions": float(session.baselines[level]),
            "level_score": get_level_score(session.baselines[level], session.level_actions[level], session.level_solved[level]),
            "game_levels_completed": float(session.levels_completed),
        }

    # -----
    # Reset
    # -----
    def reset(self, sample_id: int = 0, generation_id: int = 0, try_step: int = 0, batch_id: int = 0,
              session_id: str = "0", restart: bool = False, **kwargs: Any) -> ArcAgi3SimpleState:
        """
        Start a level's episode in its game's session.

        Args:
            sample_id (int): Index of the `(game_id, level)` sample in the current split.
            generation_id (int): Index of the rollout in its group.
            try_step (int): The try at this level (a later try starts with a counted level RESET).
            batch_id (int): Index of the batch.
            session_id (str): Which live play of the game to continue.
            restart (bool): Whether to start the session's game over first (e.g., to replay a
                playthrough from level 1, even if an earlier walk of it stopped midway).

        Raises:
            SkipSample: If the session already solved the level, has not reached it, gave up on it, or
                has no tries or actions left for it.
            RuntimeError: If the session has an episode in progress.
        """
        game_id, level = self.datasets[self.split][self.adjust_sample_id(sample_id)]
        if restart:
            self._sessions.pop(f"{game_id}/{session_id}", None)
        session = self.get_session(game_id, session_id)
        if session.active:
            raise RuntimeError(f"{game_id} session {session_id!r} already has an episode in progress")
        if session.levels_completed > level:
            raise SkipSample(f"{game_id} level {level + 1} is already solved")
        if session.levels_completed < level:
            raise SkipSample(f"{game_id} level {level + 1} is unreachable: level {session.levels_completed + 1} is not solved")
        if self.num_tries is not None and try_step >= self.num_tries:
            raise SkipSample(f"{game_id} level {level + 1}: no tries left ({self.num_tries} allowed)")
        if session.failed_level == level:
            if try_step == 0:
                raise SkipSample(f"{game_id} level {level + 1} was already given up on")
            if not self.has_room_for_retry(session, level):
                raise SkipSample(f"{game_id} level {level + 1}: its total action cap is used up")
            if session.actions_since_reset > 0:  # A new try starts with a counted level RESET
                self.play(session, "RESET", {})
                session.level_actions[level] += 1
                session.actions_since_reset = 0
            session.failed_level = None
        session.try_start_actions = session.level_actions[level]
        session.try_start_resets = session.level_resets[level]
        session.active = True

        observation, grid, images = self.render_observation(session, level, prev_grid=None)
        game_name = game_id.split("-")[0]
        prompt = TASK_PROMPT_TEMPLATE_TOOLS.format(
            game_name=game_name, level_number=level + 1, num_levels=len(session.baselines),
            system_prompt=self.base_system_prompt, grid_description=GRID_IMAGE_ONLY,
            attempt_note="", observation=observation,
        )
        available = self.get_available_actions(session, level)
        budget = self.get_budget(session, level)
        return ArcAgi3SimpleState(
            system_prompt=self.system_prompt,
            new_messages=[{"role": "user", "content": prompt, "images": images}],
            model_response=None,
            prior_messages=[],
            tools=self.get_tools(available),
            # Step-wise metadata
            sample_id=sample_id,
            generation_id=generation_id,
            batch_id=batch_id,
            try_step=try_step,
            timestep=0,
            split=self.split,
            user_id=game_name,
            task_prompt=f"Game {game_name}, level {level + 1} of {len(session.baselines)}",
            metadata=self.get_metrics(session, level),
            # ARC-AGI-3 fields
            session_key=f"{game_id}/{session_id}",
            game_id=game_id,
            level=level,
            num_levels=len(session.baselines),
            budget=budget,
            turn_limit=self.max_turns or math.ceil(1.25 * (budget + 1)) + 20,
            available_actions=available,
            last_grid=grid,
        )

    # ----
    # Step
    # ----
    def step(self, **kwargs: Any) -> ArcAgi3SimpleStepResult:
        """
        Play one step; see `_step_impl`
        """
        return self._step_impl(**kwargs)

    def check_action(self, session: GameSession, level: int, args: dict[str, Any]) -> str | None:
        """
        Return why a `game_action` call cannot be played (None if it can). A refused call costs no
        action.
        """
        name = args["action"]
        available = self.get_available_actions(session, level)
        if name not in ACTION_TOOL_DESCRIPTIONS:
            return f"Unknown action {name!r}. Choose one of: {', '.join(available)}."
        if name == "RESET" and session.actions_since_reset == 0:
            return "RESET is not available: the level is already at its start."
        if name == "RESET" and "RESET" not in available:
            return f"RESET is not available: you used your {self.max_resets_per_try} RESETs for this try."
        if name not in available:
            return f"{name} is not available now. Choose one of: {', '.join(available)}."
        if name == "ACTION6":
            x, y = args.get("x"), args.get("y")
            if not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 63 for v in (x, y)):
                return f"ACTION6 needs integer x and y in 0-63; got x={x!r}, y={y!r}."
        return None

    def settle(self, session: GameSession, level: int, try_actions: int, budget: int) -> tuple[bool, float, str]:
        """
        Settle the level after an action: return whether the episode ended, its reward, and the text
        for the agent.
        """
        from arcengine import GameState

        frame = session.frame
        if frame.levels_completed > level or frame.state == GameState.WIN:
            session.level_solved[level] = True
            session.actions_since_reset = 0  # A RESET at the next level's start would reset the game
            actions = session.level_actions[level]
            score = get_level_score(session.baselines[level], actions, True)
            reward = get_level_score(session.baselines[level], actions, True, exponent=self.reward_exponent)
            return True, reward, (f"# LEVEL {level + 1} COMPLETE (in {actions} actions).\n"
                                  f"Level score (RHAE): {score:.3f} (max RHAE = {LEVEL_SCORE_CAP:g})")
        cap = self.get_level_cap(session, level)
        if cap is not None and session.level_actions[level] >= cap:
            reason = f"the level's total action budget ({cap} actions) is used up"
        elif frame.state == GameState.GAME_OVER:
            reason = "the game ended (GAME_OVER)"
        elif try_actions >= budget:
            reason = "you ran out of actions for this attempt"
        else:
            return False, 0.0, "Action taken."
        session.failed_level = level
        return True, 0.0, f"# LEVEL {level + 1} FAILED: {reason}.\nLevel score (RHAE): 0.000 (max RHAE = {LEVEL_SCORE_CAP:g})"

    def get_next_episode(self, session: GameSession, sample_id: int, level: int, try_step: int) -> tuple[int | None, int]:
        """
        Return the episode to play after one ends, as (sample id, try), or (None, 0) to stop: the next
        level after a solve (unless it was the last), the same level's next try after a failure (if
        tries and the level's action cap allow one).
        """
        if session.level_solved[level]:
            return (sample_id + 1, 0) if level + 1 < len(session.baselines) else (None, 0)
        if self.num_tries is not None and try_step + 1 >= self.num_tries:
            return None, 0
        return (sample_id, try_step + 1) if self.has_room_for_retry(session, level) else (None, 0)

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
        session = self._sessions[current_state.session_key]
        level = current_state.level
        try_actions = current_state.try_actions
        grid, images = current_state.last_grid, []
        done, truncated, reward = False, False, 0.0
        env_messages: list[dict[str, Any]] = []

        calls = [a for a in parsed_actions if a.type == "function_call"]
        if not calls:  # Ask for a call; no action is played
            env_messages.append({"role": "user", "content": NO_ACTION_TOOL_REPLY})
        else:
            call = calls[0]
            args = from_tool_call(call.name or "", call.arguments)
            error = self.check_action(session, level, args)
            if error is not None:
                output = f"Action not taken (no action was counted): {error}"
            else:
                self.play(session, args["action"], args)
                session.level_actions[level] += 1
                try_actions += 1
                if args["action"] == "RESET":
                    session.level_resets[level] += 1
                    session.actions_since_reset = 0
                else:
                    session.actions_since_reset += 1
                done, reward, output = self.settle(session, level, try_actions, current_state.budget)
            if len(calls) > 1:
                output += f"\n\n(Only your first action was played; {len(calls) - 1} more ignored.)"
            if not done:
                observation, grid, images = self.render_observation(session, level, grid)
                output = f"{output}\n\n{observation}"
            env_messages.append({"role": "tool", "type": "function_call_output", "call_id": call.call_id,
                                 "name": call.name or "", "output": output, "images": images})

        timestep = current_state.timestep + 1
        if not done and timestep >= current_state.turn_limit:
            done, truncated = True, True
            session.failed_level = level
            env_messages.append({"role": "user", "content": (
                f"# LEVEL {level + 1} FAILED: the episode reached its limit of {current_state.turn_limit} turns.")})
        next_sample_id, next_try_step = None, 0
        if done:
            session.active = False
            next_sample_id, next_try_step = self.get_next_episode(
                session, self.adjust_sample_id(current_state.sample_id), level, current_state.try_step)

        available = self.get_available_actions(session, level)
        metadata = {**self.get_metrics(session, level), "reward": reward, "done": done, "truncated": truncated}
        new_state = current_state.model_copy(update={
            "new_messages": env_messages,
            "model_response": model_response,
            "prior_messages": current_messages or [],
            "timestep": timestep,
            "try_actions": try_actions,
            "last_grid": grid,
            "available_actions": available,
            "tools": self.get_tools(available),
            "metadata": metadata,
            "next_sample_id": next_sample_id,
            "next_try_step": next_try_step,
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
