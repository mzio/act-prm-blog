"""
ARC-AGI-3 environment, with one sample per level of a game

Levels of a game share mechanics and get harder. We treat each level as its own episode: after level
k ends, the rollout loop stores (and can reflect on) its trajectory before level k+1 starts. The game
itself is one continuous play, so we keep one live game session per game across its samples.

We follow the competition rules (docs.arcprize.org/toolkit/competition_mode):
1. We call `make()` once per game, and never re-create the session.
2. We only issue level resets. A RESET right after a level starts would reset the whole game, so we
   refuse it and don't count it.
3. Every action counts toward the level's RHAE score, including RESETs and failed attempts.

Each attempt gets `level_budget_multiplier` x the level's human baseline actions. Running out of
actions, or the game's own GAME_OVER, fails the attempt. Later levels stay unreachable until the
agent solves the current one (their samples raise `SkipSample`).

Run a game's samples one at a time, in level order.
"""

import asyncio
import base64
import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Annotated, Any

import numpy as np
from pydantic import ConfigDict, Field, SkipValidation

from ...llm_handlers.types import ActionFromLLM
from ..base import Environment, SkipSample
from ..types import EnvironmentState, EnvironmentStepResult
from .prompts import (
    ATTEMPTS_NOTE,
    BUDGET_NOTE,
    FRAMES_NOT_RECORDED,
    GRID_DESCRIPTION,
    GRID_IMAGE_NOTE,
    GRID_IMAGE_ONLY,
    IMAGE_DESCRIPTION,
    IMAGE_SYSTEM_SECTION,
    IMAGE_WITH_TEXT_NOTE,
    NARRATE_NOTE,
    NARRATE_REMINDER,
    NO_ACTION_REPLY,
    NO_ACTION_REPLY_NARRATE,
    OFFICIAL_ACTION_NOTE,
    OFFICIAL_SYSTEM_PROMPT,
    PLAY_TIPS_NOTE,
    STRIP_DESCRIPTION,
    STRIP_FRAME_PLACEHOLDER,
    SYSTEM_PROMPT,
    TASK_PROMPT_TEMPLATE,
)
from .render import (
    LEVEL_SCORE_CAP,
    StripLayout,
    describe_diff,
    frame_to_ansi,
    frame_to_png,
    frames_to_strip_png,
    get_game_score,
    get_level_score,
    render_grid,
    strip_labels,
    strip_scale,
)
from .tools import GAME_ACTION_NAMES, GameActionTool, describe_actions

logger = logging.getLogger(__name__)

# Synthetic games (strl.synthetic) are named s001, s002, ...; no public game's name has this form
SYNTHETIC_GAME = re.compile(r"^s\d{3}$")


def is_synthetic(game_id: str) -> bool:
    """
    Return whether a game (name or versioned ID) is one of our synthetic games.
    """
    return bool(SYNTHETIC_GAME.match(game_id.split("-")[0]))


def _own_frames(frame_data: Any) -> Any:
    """
    Copy the frames of a toolkit response.

    Some games (e.g., bp35, lf52) render into a reused buffer. Their arrays change in place on the
    next step. Without a copy, our next diff compares the new frame with itself ("No cells
    changed").

    Args:
        frame_data (Any): A toolkit response (arcengine FrameDataRaw).

    Returns:
        Any: The same response, with copies of its frames.
    """
    frame_data.frame = [np.array(grid, copy=True) for grid in (frame_data.frame or [])]
    return frame_data


@dataclass
class _GameSession:
    """
    One live play of one game.

    All level samples of the game share this session.

    Attributes:
        game_id (str): Versioned game ID, e.g., "ls20-9607627b".
        wrapper (Any): The toolkit's EnvironmentWrapper for the game.
        baselines (list[int]): Human baseline actions per level.
        frame (Any): The latest toolkit response (arcengine FrameDataRaw).
        level_actions (list[int]): All actions spent per level.
        level_solved (list[bool]): Whether the agent solved each level.
        level_attempts (list[int]): Attempts started per level, across tries and in-episode retries
            (RHAE charges all of them).
        level_agent_resets (list[int]): RESETs the agent chose, per level.
        failed_level (int | None): The level the agent gave up on. Later levels are unreachable.
        actions_since_reset (int): Actions since the level (re)started. At 0, a RESET would reset
            the whole game.
        active (bool): Whether an episode is in progress on this session.
        try_start_resets (dict[int, int]): The level's agent RESET count when its current try began.
        try_start_actions (dict[int, int]): The level's action count when its current try began,
            per level. The try's own actions (and its per-try score) count from there.
    """

    game_id: str
    wrapper: Any
    baselines: list[int]
    frame: Any
    level_actions: list[int] = field(default_factory=list)
    level_solved: list[bool] = field(default_factory=list)
    level_attempts: list[int] = field(default_factory=list)
    level_agent_resets: list[int] = field(default_factory=list)
    failed_level: int | None = None
    actions_since_reset: int = 0
    active: bool = False
    try_start_actions: dict[int, int] = field(default_factory=dict)
    try_start_resets: dict[int, int] = field(default_factory=dict)

    @property
    def levels_completed(self) -> int:
        """
        Return the number of levels the agent has completed in this play.
        """
        return int(self.frame.levels_completed)

    def get_level_scores(self) -> list[float]:
        """
        Return the RHAE score of every level so far. Unsolved levels score 0.
        """
        return [
            get_level_score(b, a, s)
            for b, a, s in zip(self.baselines, self.level_actions, self.level_solved)
        ]


class ArcAgi3State(EnvironmentState):
    """
    State for one level, i.e., one episode.

    We keep the game session on the environment, not on the state. We never serialize the last five
    attributes.

    Attributes:
        game_id (str): Versioned game ID.
        level_index (int): The level, 0-indexed.
        attempt_index (int): The attempt within this episode, 0-indexed.
        attempt_actions (int): Actions in the current attempt.
        level_budget (int): Actions allowed per attempt.
        turn_limit (int): Model turns allowed this episode. `max_turns` sets it, or `_get_turn_limit`
            derives it from the budget.
        last_grid (Any): The last frame shown to the agent. The next step diffs against it.
        observation_images (list[str]): Base64 PNGs of the frames in the latest observation, for
            policies that take images. We keep them out of messages: stored steps, retrieval and
            reflection prompts see only text, with a placeholder per image.
        policy_only_text (dict[str, str]): With `record_frames=False`, the frame text behind each
            placeholder. Stored messages keep the placeholder, and generators swap in the real text
            for the prompt (`strl.llm_handlers.with_policy_only_text`).
        frame_history (list[Any]): With `image_frames` > 1, the frames of the agent's previous
            observations in this episode, oldest first. The env keeps the last `image_frames` - 1.
        rendered_frame (str | None): With `render_terminal` and `frames_in_panels`, this step's
            frame drawn for the terminal. The verbose rollout panels print it under [Next Obs].
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    game_id: str
    level_index: int
    attempt_index: int = 0
    attempt_actions: int = 0
    level_budget: int = 0
    turn_limit: int = 0
    last_grid: Annotated[Any, SkipValidation] = Field(default=None, exclude=True, repr=False)
    observation_images: list[str] = Field(default_factory=list, exclude=True, repr=False)
    policy_only_text: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)
    frame_history: list[Any] = Field(default_factory=list, exclude=True, repr=False)
    rendered_frame: str | None = Field(default=None, exclude=True, repr=False)


class ArcAgi3StepResult(EnvironmentStepResult):
    """
    Step result for the ARC-AGI-3 environment.
    """

    state: ArcAgi3State
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any] | None = None


class ArcAgi3Env(Environment):
    """
    ARC-AGI-3 games on the `arc-agi` toolkit, with one sample per (game, level).

    Each split lists its samples game by game, in level order. We keep one live session per game
    across its samples. Each episode's reward is the official RHAE score of its level. `get_run_summary`
    reports the official per-game and total scores.
    """

    def __init__(
        self,
        train_games: list[str] | str | None = None,
        eval_games: list[str] | None = None,
        test_games: list[str] | None = None,
        operation_mode: str = "normal",
        environments_dir: str = "data/arc_agi3/environment_files",
        level_budget_multiplier: float = 1.0,
        level_budget_padding: int = 0,
        default_level_budget: int = 100,
        max_level_actions_multiplier: float | None = 5.0,
        max_level_attempts: int = 1,
        reset_ends_attempt: bool = True,
        max_resets_per_try: int | None = None,
        announce_budget: bool = False,
        announce_score: bool = True,
        reward_type: str = "level_score",
        reward_exponent: float = 2.0,
        observation_style: str = "compact",
        narrate: bool = False,
        play_tips: bool = False,
        frame_image: str = "none",
        image_scale: int = 8,
        image_frames: int = 1,
        record_frames: bool = True,
        render_terminal: bool = False,
        save_frames: bool = False,
        artifact_root: str = ".arc_frames",
        frame_format: str = "hex",
        show_diff: bool = True,
        max_diff_cells: int = 40,
        max_animation_frames: int = 1,
        max_turns: int | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        split: str = "train",
        **kwargs: Any,
    ) -> None:
        """
        Build the toolkit client and resolve the games of each split.

        Args:
            train_games (list[str] | str | None): Games of the train split, as names ("ls20") or
                versioned IDs ("ls20-9607627b"). None means every available public game not in
                another split; "synthetic" means every synthetic game (s001, s002, ...).
            eval_games (list[str] | None): Games of the eval split.
            test_games (list[str] | None): Games of the test split.
            operation_mode (str): Toolkit mode: "normal", "offline", "online" or "competition".
            environments_dir (str): Folder for the toolkit's game files. Never show this path to
                the agent.
            level_budget_multiplier (float): Actions per attempt, as a multiple of the level's
                human baseline. The default 1.0 gives each try the human baseline: a try that
                solves the level within it scores at least 1.0, and a try that runs out fails.
            level_budget_padding (int): Extra actions per attempt. The budget per attempt is
                `ceil(multiplier * baseline) + padding`.
            default_level_budget (int): Actions per attempt for a level with no baseline.
            max_level_actions_multiplier (float | None): Hard cap on all actions a level may use,
                across every attempt and try, as a multiple of its human baseline. 5.0 matches the
                per-level budget of the official benchmarking harness. None sets no cap.
            max_level_attempts (int): Attempts per level within one episode.
            reset_ends_attempt (bool): Whether the agent's own RESET ends its attempt as failed. If
                True, the episode ends, and the agent uses up a try. If False, RESET restarts the
                level within the attempt.
            max_resets_per_try (int | None): Most RESETs the agent may choose per try. Past it, RESET
                leaves the available actions, and a RESET call is refused (no action counted).
                None: no cap.
            announce_budget (bool): Whether to tell the agent its budget per attempt. Humans
                never see baselines. Default: ``False``.
            announce_score (bool): Whether a try's final message gives the level's RHAE score,
                e.g., for reflection. A score above 0 implies the human baseline. Default:
                ``True``.
            reward_type (str): Which actions the reward counts. "level_score" counts every action
                spent on the level across tries (as the official RHAE score does). "try_score"
                counts this try's actions alone, its first RESET included. We log both
                (`level_score`, `try_score`), always with the official exponent.
            reward_exponent (float): Power of the efficiency ratio in the reward:
                `solved * min((baseline / actions)^exponent, 1.15)`. 2 is the official RHAE. 1
                gives slow solves more credit (e.g., 0.33 instead of 0.11 at 3x the baseline).
            observation_style (str): "compact" (ours, about 3x fewer tokens) or "official".
                "official" uses the turn text of the official benchmarking harness: list rows, up to
                7 animation frames (all as text), a `New Level:` marker, their system prompt and no
                diff. It overrides `frame_format`, `show_diff`, `max_animation_frames` and
                `system_prompt`.
            narrate (bool): Whether to ask the agent what it has learned and what it will try next,
                before every action. Stored trajectories keep these notes for retrieval and
                reflection.
            play_tips (bool): Whether to add general play tips to the task prompt (`PLAY_TIPS_NOTE`):
                RESETs discard progress, undoing a move wastes both, and a bar that changes with every
                action is usually a count of actions left.
            frame_image (str): "none", "with_text" (an image plus the text grid) or "only" (an
                image, with a placeholder in place of the text grid). With images on, we add a
                section on them to the system prompt.
            image_scale (int): Pixels per cell. 8 gives 512x512 images.
            image_frames (int): Frames per image. With N > 1, we attach one image per observation:
                the agent's last N frames side by side, oldest on the left, labeled "Frame t-(N-1)"
                to "Frame t (current)". Gray panels stand in for missing history early in a level.
                We shrink the scale below `image_scale` to keep the image within 1568 pixels wide.
                With `frame_image="none"`, N > 1 turns on "with_text".
            record_frames (bool): Whether stored trajectories keep the frames. If False, only the
                policy sees frames and diffs, and stored trajectories keep a placeholder. Retrieval
                and reflection then only see the narration and the status and action lines (pair it
                with `narrate=True`).
            render_terminal (bool): Whether to print each new frame to the terminal, in
                truecolor half-blocks.
            save_frames (bool): Whether to save each frame as a PNG under `artifact_root`, plus
                an animated GIF per episode.
            artifact_root (str): Folder for saved frames. A rollout loop can make one per run
                (<artifact_root>/<run_name>/<game>/level<k>_try<t>/).
            frame_format (str): "hex" or "list".
            show_diff (bool): Whether to describe what changed since the last observation.
            max_diff_cells (int): Most changed cells the diff lists one by one.
            max_animation_frames (int): Animation frames to show per action, counting back from
                the last.
            max_turns (int | None): Most model turns per episode, including replies with no valid
                action (which cost no game action). None derives each level's limit from its attempt
                budget (`_get_turn_limit`). An int sets the same limit for every level.
            system_prompt (str): System prompt for the policy.
            split (str): Split that `reset` draws samples from.
            **kwargs: Arguments for `Environment`, e.g., `num_tries` (int | None): most tries per
                level, each a new episode (`try_step`). None allows tries until the level's
                total action cap runs out. Default: ``None``.
        """
        _negative_rewards = kwargs.pop("negative_rewards", False)
        # Limit tries by the level's total action cap, not by a count, unless the config sets one
        kwargs.setdefault("num_tries", None)
        # The number of levels a playthrough chains from its start sample (None: all of them)
        self.samples_per_playthrough = kwargs.pop("samples_per_playthrough", None) or None
        super().__init__(max_turns=max_turns, split=split, **kwargs)
        self.negative_rewards = _negative_rewards  # Unused: the RHAE level score is the reward

        self.operation_mode = operation_mode.lower()
        self.environments_dir = environments_dir
        self.level_budget_multiplier = float(level_budget_multiplier)
        self.level_budget_padding = int(level_budget_padding)
        self.max_level_actions_multiplier = (
            float(max_level_actions_multiplier) if max_level_actions_multiplier is not None else None
        )
        self.default_level_budget = int(default_level_budget)
        self.max_level_attempts = max(1, int(max_level_attempts))
        self.announce_budget = bool(announce_budget)
        self.announce_score = bool(announce_score)
        if reward_type not in ("level_score", "try_score"):
            raise ValueError(f"reward_type must be 'level_score' or 'try_score', got {reward_type!r}")
        self.reward_type = reward_type
        self.reward_exponent = float(reward_exponent)
        self.observation_style = observation_style
        if observation_style not in ("compact", "official"):
            raise ValueError(f"observation_style must be 'compact' or 'official', got {observation_style!r}")
        self.narrate = bool(narrate)
        self.play_tips = bool(play_tips)
        if frame_image not in ("none", "with_text", "only"):
            raise ValueError(f"frame_image must be none | with_text | only, got {frame_image!r}")
        self.frame_image = frame_image
        self.image_scale = int(image_scale)
        self.image_frames = max(1, int(image_frames))
        if self.image_frames > 1 and frame_image == "none":
            # Asking for a strip turns images on. Keep the text grid too, by default
            self.frame_image = "with_text"
        # The strip keeps all panels at one scale, small enough for Claude's image size limit
        self.strip_layout = (
            StripLayout(self.image_frames, strip_scale(self.image_frames, self.image_scale))
            if self.image_frames > 1 else None
        )
        self.record_frames = bool(record_frames)
        self.render_terminal = bool(render_terminal)
        # A rollout loop sets this when the generator is verbose. `_show_frame` then returns step
        # frames for the [Next Obs] panels (`state.rendered_frame`) instead of printing them.
        self.frames_in_panels = False
        self.save_frames = bool(save_frames)
        self.artifact_root = artifact_root
        self._episode_frames: dict[tuple[str, int, int], list[str]] = {}  # (game, level, try) -> PNG paths
        self.frame_format = frame_format
        self.show_diff = bool(show_diff)
        self.max_diff_cells = int(max_diff_cells)
        self.max_animation_frames = max(1, int(max_animation_frames))
        self.base_system_prompt = system_prompt
        if observation_style == "official":
            # Match BenchmarkingAgent: rows as lists, MAX_ANIMATION_FRAMES = 7, no diff
            self.frame_format, self.show_diff, self.max_animation_frames = "list", False, 7
            self.base_system_prompt = OFFICIAL_SYSTEM_PROMPT
        # The policy's system prompt adds a section on the images, when images are on
        self.system_prompt = self.base_system_prompt + self._get_image_system_section()
        self.reset_ends_attempt = bool(reset_ends_attempt)
        self.max_resets_per_try = max_resets_per_try
        self.game_tool = GameActionTool(reset_ends_attempt=self.reset_ends_attempt)

        self._arcade = self._init_arcade()
        self._scorecard_id: str | None = None
        self._sessions: dict[str, _GameSession] = {}
        self._game_infos: dict[str, Any] = {}
        self.datasets = self._init_data(train_games, eval_games, test_games)

    # -----
    # Setup
    # -----
    def _init_arcade(self) -> Any:
        """
        Build the toolkit client.

        The toolkit reads ARC_API_KEY from the environment. Load .env first. Without a key, the
        toolkit fetches an anonymous one.

        Returns:
            Any: The toolkit client (arc_agi Arcade).
        """
        from arc_agi import Arcade, OperationMode

        os.makedirs(self.environments_dir, exist_ok=True)
        return Arcade(
            operation_mode=OperationMode(self.operation_mode),
            environments_dir=self.environments_dir,
        )

    def _init_data(
        self,
        train_games: list[str] | str | None,
        eval_games: list[str] | None,
        test_games: list[str] | None,
    ) -> dict[str, list[tuple[str, int]]]:
        """
        Resolve the games of each split into (game_id, level) samples.

        We resolve game names to versioned IDs. Each split lists its samples game by game, in level
        order. A rollout loop runs them in this order.

        Args:
            train_games (list[str] | str | None): Games of the train split. None means every public
                game not held out; "synthetic" means every synthetic game (`is_synthetic`).
            eval_games (list[str] | None): Games of the eval split.
            test_games (list[str] | None): Games of the test split.

        Returns:
            dict[str, list[tuple[str, int]]]: Samples of each split.

        Raises:
            RuntimeError: If the toolkit finds no games.
            ValueError: If a game is unknown or has no baseline actions.
        """
        infos = {info.game_id: info for info in self._arcade.get_environments()}
        if not infos:
            raise RuntimeError(
                f"arc_agi found no games (operation_mode={self.operation_mode!r}). "
                "In offline mode, download them first with operation_mode: normal."
            )

        def resolve(name: str) -> str:
            matches = sorted(g for g in infos if g == name or g.split("-")[0] == name)
            if not matches:
                raise ValueError(f"Unknown ARC-AGI-3 game {name!r}. Available: {sorted(infos)}")
            return matches[-1]

        held_out = {resolve(g) for g in (eval_games or []) + (test_games or [])}
        if isinstance(train_games, (list, tuple)) and list(train_games) == ["synthetic"]:  # From the command line
            train_games = "synthetic"
        if train_games is None:  # Every public game not held out (never the synthetic games)
            train_ids = sorted(g for g in infos if g not in held_out and not is_synthetic(g))
        elif train_games == "synthetic":  # Every synthetic game (s001, s002, ...)
            train_ids = sorted(g for g in infos if g not in held_out and is_synthetic(g))
        else:
            train_ids = [resolve(g) for g in train_games]
        split_games = {
            "train": train_ids,
            "eval": [resolve(g) for g in (eval_games or [])],
            "test": [resolve(g) for g in (test_games or [])],
        }

        datasets: dict[str, list[tuple[str, int]]] = {}
        for split_name, game_ids in split_games.items():
            samples = []
            for game_id in game_ids:
                info = infos[game_id]
                self._game_infos[game_id] = info
                if not info.baseline_actions:
                    raise ValueError(
                        f"{game_id} has no baseline_actions, so its level count is unknown."
                    )
                samples.extend((game_id, level) for level in range(len(info.baseline_actions)))
            datasets[split_name] = samples
            logger.info(
                "arc_agi3 %s: %d games, %d levels (%s)",
                split_name, len(game_ids), len(samples), ", ".join(game_ids) or "-",
            )
        return datasets

    def get_start_samples(self) -> dict[str, int]:
        """
        Return each game's level-1 sample in the current split, by game name (e.g., "ls20").

        A playthrough starts at level 1. Each try's final state names the next episode (see
        `_get_next_episode`).
        """
        starts: dict[str, int] = {}
        for index, (game_id, level) in enumerate(self.datasets[self.split]):
            if level == 0:
                starts.setdefault(game_id.split("-")[0], index)
        return starts

    def _get_next_episode(self, session: _GameSession, sample_id: int, level: int, try_step: int) -> tuple[int | None, int]:
        """
        Return the episode to play after a try ends: its sample id and try, or (None, 0) to stop.

        - Solved: the next level's first try, unless it was the game's last level or the last of
          `samples_per_playthrough` levels
        - Failed: the same level's next try, if `num_tries` allows one and the level's total action
          cap has room for a counted RESET and one action. Otherwise the playthrough stops: later
          levels are unreachable

        Args:
            session (_GameSession): The game's session.
            sample_id (int): The sample id of the try that ended.
            level (int): Its level.
            try_step (int): Its try.
        """
        if session.level_solved[level]:
            last = len(session.baselines) if self.samples_per_playthrough is None else min(
                len(session.baselines), self.samples_per_playthrough,
            )
            return (sample_id + 1, 0) if level + 1 < last else (None, 0)
        if self.num_tries is not None and try_step + 1 >= self.num_tries:
            return None, 0
        return (sample_id, try_step + 1) if self._has_room_for_retry(session, level) else (None, 0)

    def _get_session(self, game_id: str) -> _GameSession:
        """
        Return the game's live session.

        We create the session (one `make`) when a sample of the game first needs it.

        Raises:
            RuntimeError: If the toolkit cannot create the game.
        """
        if game_id in self._sessions:
            return self._sessions[game_id]
        if self._scorecard_id is None:
            self._scorecard_id = self._arcade.open_scorecard(tags=["show-dont-tell-arc"])
            logger.info("arc_agi3: opened scorecard %s", self._scorecard_id)
        wrapper = self._arcade.make(game_id, scorecard_id=self._scorecard_id)
        if wrapper is None:
            raise RuntimeError(f"arc_agi could not create {game_id} (see the toolkit log above).")
        baselines = [int(b) for b in self._game_infos[game_id].baseline_actions]
        session = _GameSession(
            game_id=game_id,
            wrapper=wrapper,
            baselines=baselines,
            frame=_own_frames(wrapper.observation_space),  # make() starts the game; no RESET needed
            level_actions=[0] * len(baselines),
            level_solved=[False] * len(baselines),
            level_attempts=[0] * len(baselines),
            level_agent_resets=[0] * len(baselines),
        )
        self._sessions[game_id] = session
        return session

    def _get_budget(self, session: _GameSession, level: int) -> int:
        """
        Return the actions allowed per attempt at a level.
        """
        baseline = session.baselines[level] if level < len(session.baselines) else 0
        if baseline <= 0:
            return self.default_level_budget
        return max(1, math.ceil(self.level_budget_multiplier * baseline) + self.level_budget_padding)

    def _get_turn_limit(self, budget: int) -> int:
        """
        Return the model turns allowed in one episode.

        `max_turns` sets the limit if given. Otherwise we allow every attempt's actions and reset,
        plus 25% and 20 more turns for replies that parse to no valid action.
        """
        if self.max_turns is not None:
            return int(self.max_turns)
        return math.ceil(1.25 * self.max_level_attempts * (budget + 1)) + 20

    def _get_level_cap(self, session: _GameSession, level: int) -> int | None:
        """
        Return the total actions a level may use across all attempts, or None for no cap.
        """
        baseline = session.baselines[level] if level < len(session.baselines) else 0
        if self.max_level_actions_multiplier is None or baseline <= 0:
            return None
        return math.ceil(self.max_level_actions_multiplier * baseline)

    def _has_room_for_retry(self, session: _GameSession, level: int) -> bool:
        """
        Check whether a new attempt fits under the level cap.

        A new attempt needs its counted RESET plus one action.
        """
        cap = self._get_level_cap(session, level)
        return cap is None or session.level_actions[level] + 2 <= cap

    # -----------
    # Observation
    # -----------
    def _get_available_actions(self, session: _GameSession) -> list[str]:
        """
        Return the actions available now.

        These are the game's advertised actions, plus RESET once the level has something to reset.
        """
        from arcengine import GameAction

        names = [GameAction.from_id(a).name for a in session.frame.available_actions]
        names = [n for n in names if n != "RESET"]
        if session.actions_since_reset > 0 and not self._is_reset_capped(session):
            names.insert(0, "RESET")
        return names

    def _is_reset_capped(self, session: _GameSession) -> bool:
        """
        Return whether the agent used all its RESETs for the current try (`max_resets_per_try`).
        """
        if self.max_resets_per_try is None:
            return False
        level = min(session.levels_completed, len(session.level_agent_resets) - 1)  # Levels play in order
        return session.level_agent_resets[level] - session.try_start_resets.get(level, 0) >= self.max_resets_per_try

    def _render_observation(
        self,
        session: _GameSession,
        prev_grid: Any | None,
        new_level: bool = False,
        frame_history: list[Any] | None = None,
    ) -> tuple[str, Any, list[str], dict[str, str]]:
        """
        Render the session's latest frame as an observation.

        Args:
            session (_GameSession): The game session.
            prev_grid (Any | None): The frame of the previous observation, for the diff.
            new_level (bool): Whether the observation opens a new level. The official style marks
                this.
            frame_history (list[Any] | None): Frames of the previous observations, oldest first.
                The frame strip (`image_frames` > 1) shows them left of the current frame.

        Returns:
            tuple[str, Any, list[str], dict[str, str]]: The observation text, the grid it shows,
            base64 PNGs of the shown frames (with `frame_image` on), and the policy-only text (with
            `record_frames` off, see `_assemble`).
        """
        frames = list(session.frame.frame or [])
        grid = frames[-1] if frames else None
        images: list[str] = []
        if self.observation_style == "official":
            head, frame_parts, tail = self._render_official(session, frames, new_level, images)
            self._add_frame_strip(images, grid, frame_history)
            text, policy_only = self._assemble(head, frame_parts, tail)
            return text, grid, images, policy_only

        shown = frames[-self.max_animation_frames:]
        head = [
            f"State: {session.frame.state.name}  |  "
            f"Levels completed: {session.levels_completed} of {len(session.baselines)}",
        ]
        frame_parts = []
        if len(frames) > 1:
            frame_parts.append(
                f"(Your action produced {len(frames)} animation frames; showing the last {len(shown)}.)"
            )
        for i, f in enumerate(shown):
            label = "Frame" if len(shown) == 1 else f"Frame {i + 1} of {len(shown)}"
            frame_parts.append(f"{label}:\n{self._get_frame_text(f, self.frame_format, images)}")
        if self.show_diff and grid is not None:
            frame_parts.append(f"Change since your last observation: {describe_diff(prev_grid, grid, self.max_diff_cells)}")
        tail = ["Available actions: " + ", ".join(self._get_available_actions(session))]
        self._add_frame_strip(images, grid, frame_history)
        text, policy_only = self._assemble(head, frame_parts, tail)
        return text, grid, images, policy_only

    def _add_frame_strip(self, images: list[str], grid: Any | None, frame_history: list[Any] | None) -> None:
        """
        Append the frame strip of this observation to `images`, if `image_frames` > 1.

        The strip shows the last `image_frames` frames, with the current one on the right. We pad
        missing history on the left with None (a gray panel).
        """
        if self.strip_layout is None or grid is None:
            return
        history = list(frame_history or [])[-(self.image_frames - 1):]
        grids = [None] * (self.image_frames - 1 - len(history)) + history + [grid]
        png = frames_to_strip_png(grids, scale=self.strip_layout.scale)
        images.append(base64.b64encode(png).decode("ascii"))

    def _get_next_frame_history(self, state: "ArcAgi3State") -> list[Any]:
        """
        Return the frame history for the observation after `state`.

        We add the frame `state` showed, and keep the last `image_frames` - 1 frames.
        """
        if self.strip_layout is None or state.last_grid is None:
            return list(state.frame_history)
        return [*state.frame_history, state.last_grid][-(self.image_frames - 1):]

    def _assemble(
        self, head: list[str], frame_parts: list[str], tail: list[str],
    ) -> tuple[str, dict[str, str]]:
        """
        Join the parts of an observation.

        With `record_frames` off, we replace the frame-derived parts (frames, image placeholders,
        diff) of the stored text with one placeholder. The returned dict maps the placeholder back
        to those parts, for the policy's prompt only.

        Returns:
            tuple[str, dict[str, str]]: The stored text, and the policy-only text.
        """
        if self.record_frames or not frame_parts:
            return "\n\n".join([*head, *frame_parts, *tail]), {}
        return (
            "\n\n".join([*head, FRAMES_NOT_RECORDED, *tail]),
            {FRAMES_NOT_RECORDED: "\n\n".join(frame_parts)},
        )

    def _get_grid_description(self) -> str:
        """
        Describe how to read a frame, for the task prompt.

        We describe the text grid. With images on, we point to the system prompt's image section
        (`_get_image_system_section`). With `frame_image: only`, we say the agent sees images only.
        """
        if self.frame_image == "only":
            return GRID_IMAGE_ONLY
        text = GRID_DESCRIPTION[self.frame_format]
        return text + GRID_IMAGE_NOTE if self.frame_image == "with_text" else text

    def _get_image_system_section(self) -> str:
        """
        Describe how we render images, as a section for the end of the system prompt.

        We describe one image per frame, or the frame strip (`image_frames` > 1), with the scale and
        the pixel-to-cell mapping for clicks. With `frame_image: with_text`, we add that the text
        grid shows the same frame.

        Returns:
            str: The section, or an empty string with images off.
        """
        if self.frame_image == "none":
            return ""
        if self.strip_layout is not None:
            layout = self.strip_layout
            x0, y0 = layout.get_panel_origin(layout.num_frames - 1)
            description = STRIP_DESCRIPTION.format(
                num_frames=layout.num_frames,
                labels=", ".join(f'"{label}"' for label in strip_labels(layout.num_frames)),
                scale=layout.scale,
                x0=x0,
                y0=y0,
            )
        else:
            scale = self.image_scale
            description = IMAGE_DESCRIPTION.format(
                scale=scale, px=64 * scale, ex_px=12 * scale + scale // 2, ey_px=32 * scale + 1, ex=12, ey=32,
            )
        if self.frame_image == "with_text":
            description += IMAGE_WITH_TEXT_NOTE
        return IMAGE_SYSTEM_SECTION.format(description=description)

    def _get_frame_text(self, frame: Any, frame_format: str, images: list[str]) -> str:
        """
        Render one frame for an observation.

        With images on, we also append the frame's PNG to `images` (with `image_frames` > 1,
        `_add_frame_strip` adds one strip instead). With `frame_image: only`, we replace the grid
        text with a placeholder that names the image.
        """
        if self.frame_image == "none":
            return render_grid(frame, frame_format)
        if self.strip_layout is not None:  # The strip carries the image (`_add_frame_strip`)
            return STRIP_FRAME_PLACEHOLDER if self.frame_image == "only" else render_grid(frame, frame_format)
        images.append(base64.b64encode(frame_to_png(frame, self.image_scale)).decode("ascii"))
        placeholder = f"[image {len(images)}: this frame, {self.image_scale} px per cell]"
        if self.frame_image == "only":
            return placeholder
        return f"{placeholder}\n{render_grid(frame, frame_format)}"

    def _render_official(
        self, session: _GameSession, frames: list[Any], new_level: bool, images: list[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """
        Render the turn text of the official benchmarking harness.

        We follow BenchmarkingAgent.build_frame_content: a state and levels header, up to 7 evenly
        spaced animation frames as list rows, and the actions. On a level's first turn, we put a
        `New Level:` marker before the last frame.

        Returns:
            tuple[list[str], list[str], list[str]]: The head, frame and tail parts for `_assemble`.
        """
        n, target = len(frames), self.max_animation_frames
        if n > target:  # BenchmarkingAgent.interpolate_frames
            frames = [frames[-1]] if target == 1 else [
                frames[round(i * (n - 1) / (target - 1))] for i in range(target)
            ]
        head = [f"State: {session.frame.state.name}\nLevels completed: {session.levels_completed}"]
        frame_parts = []
        for i, f in enumerate(frames):
            lines = ["", "New Level:", ""] if new_level and i == len(frames) - 1 else []
            lines.append(f"Frame {i}:")
            lines.append(self._get_frame_text(f, "list", images))
            frame_parts.append("\n".join(lines))
        actions = [
            f"- {a} x y  (where x and y are integers 0-63)" if a == "ACTION6" else f"- {a}"
            for a in self._get_available_actions(session)
        ]
        return head, frame_parts, ["Available actions:\n" + "\n".join(actions)]

    def _get_try_actions(self, session: _GameSession, level: int) -> int:
        """
        Return the actions spent on a level in its current try, including the RESET that began it.
        """
        return session.level_actions[level] - session.try_start_actions.get(level, 0)

    def _get_reward(self, session: _GameSession, level: int) -> float:
        """
        Return a solved level's reward: its efficiency over the level's or the try's actions (`reward_type`).
        """
        actions = session.level_actions[level] if self.reward_type == "level_score" else self._get_try_actions(session, level)
        return get_level_score(session.baselines[level], actions, session.level_solved[level], exponent=self.reward_exponent)

    def _get_try_score(self, session: _GameSession, level: int) -> float:
        """
        Return the RHAE score of a level over its current try's actions alone.
        """
        return get_level_score(session.baselines[level], self._get_try_actions(session, level), session.level_solved[level])

    def _get_score_text(self, score: float) -> str:
        """
        Return the line that gives a try's level score, or nothing with `announce_score` off.
        """
        return f"\nLevel score (RHAE): {score:.3f} (max RHAE = {LEVEL_SCORE_CAP:g})" if self.announce_score else ""

    def _get_metrics(self, session: _GameSession, level: int, attempt_index: int) -> dict[str, Any]:
        """
        Return the metrics of a level, for `state.metadata` and the step `info`.
        """
        scores = session.get_level_scores()
        return {
            "game_id": session.game_id,
            "level": level + 1,
            "level_solved": float(session.level_solved[level]),
            "level_actions": float(session.level_actions[level]),
            "level_baseline_actions": float(session.baselines[level]),
            "level_attempt_budget": float(self._get_budget(session, level)),
            "level_score": scores[level],
            "try_actions": float(self._get_try_actions(session, level)),
            "try_score": self._get_try_score(session, level),
            "level_attempts": float(session.level_attempts[level]),
            "level_agent_resets": float(session.level_agent_resets[level]),
            "game_levels_completed": float(session.levels_completed),
            "game_score": get_game_score(scores),
        }

    # -----
    # Reset
    # -----
    def reset(
        self,
        sample_id: int = 0,
        generation_id: int = 0,
        try_step: int = 0,
        batch_id: int = 0,
        **kwargs: Any,
    ) -> ArcAgi3State:
        """
        Start the episode for one level.

        The episode continues the game's live session.

        Args:
            sample_id (int): Index of the (game, level) sample in the current split.
            generation_id (int): Index of the rollout within its group.
            try_step (int): Index of the try. We start a later try at a failed level with a counted
                level RESET.
            batch_id (int): Index of the batch.
            **kwargs: Unused.

        Returns:
            ArcAgi3State: The first state of the episode.

        Raises:
            SkipSample: If the agent already solved the level, cannot reach it, gave up on it,
                used up its total action budget, or has no tries left (`num_tries`).
            RuntimeError: If another episode on the same game is in progress.
        """
        game_id, level = self.datasets[self.split][self.adjust_sample_id(sample_id)]
        session = self._get_session(game_id)
        if session.active:
            raise RuntimeError(
                f"arc_agi3: {game_id} already has an episode in progress. Levels share one game "
                "session, so run sequentially (--tasks_per_batch 1, --group_size 1, no --concurrent)."
            )

        reached = session.levels_completed
        if reached > level:
            raise SkipSample(f"{game_id} level {level + 1} is already solved")
        if reached < level:
            raise SkipSample(
                f"{game_id} level {level + 1} is unreachable: level {reached + 1} was not solved"
            )
        if self.num_tries is not None and try_step >= self.num_tries:
            raise SkipSample(f"{game_id} level {level + 1}: no tries left ({self.num_tries} allowed)")
        if session.failed_level == level and try_step > 0 and not self._has_room_for_retry(session, level):
            raise SkipSample(
                f"{game_id} level {level + 1}: its total action budget "
                f"({self._get_level_cap(session, level)} = {self.max_level_actions_multiplier:g}x baseline) is used up"
            )
        session.try_start_actions[level] = session.level_actions[level]
        session.try_start_resets[level] = session.level_agent_resets[level]
        if session.failed_level == level:
            if try_step == 0:
                raise SkipSample(f"{game_id} level {level + 1} was already given up on")
            # Start a new try at a failed level with a counted LEVEL reset. Competition mode
            # allows it.
            self._do_reset(session, level)
            session.failed_level = None
            session.level_attempts[level] += 1

        budget = self._get_budget(session, level)
        observation, grid, images, policy_only = self._render_observation(
            session, prev_grid=None, new_level=level > 0,
        )
        attempt_note = BUDGET_NOTE.format(budget=budget) if self.announce_budget else ""
        if self.max_level_attempts > 1:
            attempt_note += ATTEMPTS_NOTE.format(max_attempts=self.max_level_attempts)
        if self.narrate:
            attempt_note += NARRATE_NOTE
        if self.play_tips:
            attempt_note += PLAY_TIPS_NOTE
        game_name = game_id.split("-")[0]
        if self.observation_style == "official":
            # Put the official turn text first, then our additions (tool protocol, attempts,
            # narration)
            notes = f"\n\n{attempt_note.strip()}" if attempt_note else ""
            prompt = f"{observation}\n\n{OFFICIAL_ACTION_NOTE}{notes}"
        else:
            prompt = TASK_PROMPT_TEMPLATE.format(
                game_name=game_name,
                level_number=level + 1,
                num_levels=len(session.baselines),
                system_prompt=self.base_system_prompt,
                grid_description=self._get_grid_description(),
                action_list=describe_actions(self.reset_ends_attempt),
                attempt_note=attempt_note,
                observation=observation,
            )
        self._show_frame(session, level, try_step, step=0, label="start")
        if session.level_attempts[level] == 0:  # Count the first attempt at this level
            session.level_attempts[level] = 1
        session.active = True
        return ArcAgi3State(
            system_prompt=self.system_prompt,
            new_messages=[{"role": "user", "content": prompt}],
            model_response=None,
            prior_messages=[],
            tools=[self.game_tool.get_tool_desc()],
            # Keep track for ICL / retrieval
            task_prompt=f"Game {game_name}, level {level + 1} of {len(session.baselines)}",
            default_context=[],
            # Per-game memory: --use_same_user_ids scopes retrieval to this game
            user_id=game_name,
            # Step-wise metadata
            sample_id=sample_id,
            generation_id=generation_id,
            batch_id=batch_id,
            try_step=try_step,
            timestep=0,
            split=self.split,
            metadata=self._get_metrics(session, level, 0),
            # ARC-AGI-3 fields
            game_id=game_id,
            level_index=level,
            level_budget=budget,
            turn_limit=self._get_turn_limit(budget),
            last_grid=grid,
            observation_images=images,
            policy_only_text=policy_only,
        )

    def _step_game(self, session: _GameSession, game_action: Any, data: dict[str, Any] | None = None) -> None:
        """
        Send one action to the toolkit, and keep its response on the session.

        When the engine raises, the toolkit's `step` logs the error and returns None. We raise
        instead: a None frame would break every later observation.

        Raises:
            RuntimeError: If the toolkit fails to step the game.
        """
        frame = session.wrapper.step(game_action, data=data or {})
        if frame is None:
            raise RuntimeError(
                f"arc_agi3: the toolkit failed to step {session.game_id} with {game_action.name} "
                f"{data or {}} (see the toolkit log above)"
            )
        session.frame = _own_frames(frame)

    def _do_reset(self, session: _GameSession, level: int) -> bool:
        """
        Issue a counted LEVEL reset.

        The scorecard charges RESETs as actions. We send nothing if nothing has happened since the
        level (re)started, e.g., right after the agent's own RESET ended its attempt. A RESET then
        would reset the WHOLE game and wipe every solved level.

        Returns:
            bool: Whether we sent a RESET.
        """
        from arcengine import GameAction

        if session.actions_since_reset == 0:
            return False
        self._step_game(session, GameAction.RESET)
        session.level_actions[level] += 1
        session.actions_since_reset = 0
        return True

    # ----
    # Step
    # ----
    def step(self, **kwargs: Any) -> ArcAgi3StepResult:
        """
        Perform one step of the environment.
        """
        return self._step_impl(**kwargs)

    def _parse_game_action(self, action: ActionFromLLM, session: _GameSession) -> tuple[Any, str | None]:
        """
        Validate one `game_action` call.

        Invalid calls never reach the game, and cost no action.

        Returns:
            tuple[Any, str | None]: The GameAction and None, or None and the error text.
        """
        from arcengine import GameAction

        args = action.arguments or {}
        name = str(args.get("action", "")).strip().upper()
        available = self._get_available_actions(session)
        if name not in GAME_ACTION_NAMES:
            return None, f"Unknown action {name!r}. Choose one of: {', '.join(available)}."
        if name == "RESET" and session.actions_since_reset == 0:
            return None, "RESET is not available: the level is already at its start."
        if name == "RESET" and self._is_reset_capped(session):
            return None, f"RESET is not available: you used your {self.max_resets_per_try} RESETs for this try."
        if name not in available:
            return None, f"{name} is not available now. Choose one of: {', '.join(available)}."
        game_action = GameAction.from_name(name)
        if name == "ACTION6":
            x, y = args.get("x"), args.get("y")
            if not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 63 for v in (x, y)):
                return None, f"ACTION6 needs integer x and y in 0-63; got x={x!r}, y={y!r}."
            game_action.set_data({"x": x, "y": y})
        return game_action, None

    def _step_impl(
        self,
        parsed_actions: list[ActionFromLLM],
        model_response: Any,
        current_state: ArcAgi3State,
        current_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ArcAgi3StepResult:
        """
        Execute the first `game_action` call, then settle success, failure or retry.

        Args:
            parsed_actions (list[ActionFromLLM]): The model's parsed reply.
            model_response (Any): The raw model response. The next state keeps it.
            current_state (ArcAgi3State): The state the model acted on.
            current_messages (list[dict[str, Any]] | None): The messages so far. The next state
                keeps them.
            **kwargs: Unused.

        Returns:
            ArcAgi3StepResult: The next state, the reward, done, truncated and the metrics.
        """
        session = self._sessions[current_state.game_id]
        level = current_state.level_index
        attempt_index = current_state.attempt_index
        attempt_actions = current_state.attempt_actions
        prev_grid = current_state.last_grid
        frame_history = list(current_state.frame_history)  # Advances only with a new observation
        done, truncated, reward = False, False, 0.0
        rendered_frame: str | None = None
        images: list[str] = []
        policy_only: dict[str, str] = {}
        env_messages: list[dict[str, Any]] = []

        calls = [a for a in parsed_actions if a.type == "function_call"]
        game_calls = [a for a in calls if (a.name or "") == self.game_tool.name]

        if not game_calls:
            other = ", ".join(sorted({a.name or "?" for a in calls}))
            reply = NO_ACTION_REPLY_NARRATE if self.narrate else NO_ACTION_REPLY
            content = f"Unknown tool(s): {other}. {reply}" if calls else reply
            env_messages.append({"role": "user", "content": content})
        else:
            call = game_calls[0]
            game_action, error = self._parse_game_action(call, session)
            if error is not None:
                output = f"Action not taken (no action was counted): {error}"
            else:
                data = game_action.action_data.model_dump() if game_action.is_complex() else {}
                self._step_game(session, game_action, data=data)
                session.level_actions[level] += 1
                attempt_actions += 1
                session.actions_since_reset = 0 if game_action.name == "RESET" else session.actions_since_reset + 1
                output = self._settle(
                    session, level, attempt_actions, attempt_index,
                    agent_reset=game_action.name == "RESET",
                )
                if game_action.name == "RESET":
                    session.level_agent_resets[level] += 1
                where = f" at ({game_action.action_data.x}, {game_action.action_data.y})" if game_action.is_complex() else ""
                rendered_frame = self._show_frame(
                    session, level, current_state.try_step, step=current_state.timestep + 1,
                    label=f"{game_action.name}{where}", done=output["done"],
                )
                done, reward = output["done"], output["reward"]
                if output["retry"]:
                    attempt_index += 1
                    attempt_actions = 0
                output = output["text"]

            if len(game_calls) > 1:
                output += f"\n\n(Only your first game_action was executed; {len(game_calls) - 1} more ignored.)"
            if not done:
                frame_history = self._get_next_frame_history(current_state)
                observation, prev_grid, images, policy_only = self._render_observation(
                    session, prev_grid, frame_history=frame_history,
                )
                if self.observation_style == "official" and output == "Action taken.":
                    output = observation  # Their turn holds only the frame content
                else:
                    output = f"{output}\n\n{observation}"
                if self.narrate:
                    output += f"\n\n{NARRATE_REMINDER}"
            env_messages.append({
                "role": "tool",
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": output,
            })

        timestep = current_state.timestep + 1
        if not done and timestep >= current_state.turn_limit:
            done, truncated = True, True
            session.failed_level = level
            env_messages.append({"role": "user", "content": (
                f"# LEVEL {level + 1} FAILED: the episode reached its limit of "
                f"{current_state.turn_limit} turns."
            )})
        next_sample_id, next_try_step = None, 0
        if done:
            session.active = False
            next_sample_id, next_try_step = self._get_next_episode(
                session, self.adjust_sample_id(current_state.sample_id), level, current_state.try_step,
            )

        metadata = self._get_metrics(session, level, attempt_index)
        metadata.update({"reward": reward, "done": done, "truncated": truncated})
        new_state = current_state.model_copy(update={
            "new_messages": env_messages,
            "model_response": model_response,
            "prior_messages": current_messages or [],
            "timestep": timestep,
            "attempt_index": attempt_index,
            "attempt_actions": attempt_actions,
            "last_grid": prev_grid,
            "observation_images": images,
            "policy_only_text": policy_only,
            "rendered_frame": rendered_frame,
            "frame_history": frame_history,
            "metadata": metadata,
            "next_sample_id": next_sample_id,
            "next_try_step": next_try_step,
        })
        return ArcAgi3StepResult(
            state=new_state, reward=reward, done=done, truncated=truncated, info=metadata,
        )

    def _settle(
        self, session: _GameSession, level: int, attempt_actions: int, attempt_index: int,
        agent_reset: bool = False,
    ) -> dict[str, Any]:
        """
        Settle the level after a counted action.

        The level ends, the attempt fails, or play continues.

        Returns:
            dict[str, Any]: Whether the episode ended (`done`), whether a new attempt began
            (`retry`), the reward, and the text for the agent.
        """
        from arcengine import GameState

        frame = session.frame
        if frame.levels_completed > level or frame.state == GameState.WIN:
            session.level_solved[level] = True
            session.actions_since_reset = 0  # A RESET at the next level's start resets the game
            score = session.get_level_scores()[level]
            reward = self._get_reward(session, level)
            return {
                "done": True, "retry": False, "reward": reward,
                "text": f"# LEVEL {level + 1} COMPLETE (in {session.level_actions[level]} actions).{self._get_score_text(score)}",
            }

        cap = self._get_level_cap(session, level)
        if cap is not None and session.level_actions[level] >= cap:
            reason = f"the level's total action budget ({cap} actions) is used up"
        elif agent_reset and self.reset_ends_attempt:
            reason = "you reset the level, which ends this attempt"
        elif frame.state == GameState.GAME_OVER:
            reason = "the game ended (GAME_OVER)"
        elif attempt_actions >= self._get_budget(session, level):
            reason = "you ran out of actions for this attempt"
        else:
            return {"done": False, "retry": False, "reward": 0.0, "text": "Action taken."}

        attempts_used = attempt_index + 1  # Count the attempt that just failed
        if attempts_used < self.max_level_attempts and self._has_room_for_retry(session, level):
            reset_issued = self._do_reset(session, level)
            session.level_attempts[level] += 1
            return {
                "done": False, "retry": True, "reward": 0.0,
                "text": (
                    f"# ATTEMPT {attempts_used} FAILED: {reason}.\n"
                    + ("The level has been reset (the reset counts as one action). " if reset_issued
                       else "The level is back at its start. ")
                    + f"Attempt {attempts_used + 1} of {self.max_level_attempts}."
                ),
            }
        session.failed_level = level
        return {
            "done": True, "retry": False, "reward": 0.0,
            "text": f"# LEVEL {level + 1} FAILED: {reason}.{self._get_score_text(0.0)}",
        }

    # --------
    # Watching
    # --------
    def _show_frame(
        self, session: _GameSession, level: int, try_step: int, step: int, label: str,
        done: bool = False,
    ) -> str | None:
        """
        Print or save the session's current frame.

        With `render_terminal`, we print the frame. With `save_frames`, we save it as a PNG, and
        stitch an episode's frames into a GIF at its end. With `frames_in_panels`, we return a
        step's rendering (step > 0) for the verbose [Next Obs] panel instead of printing it.

        Returns:
            str | None: The terminal rendering, or None.
        """
        if not (self.render_terminal or self.save_frames):
            return None
        frames = list(session.frame.frame or [])
        if not frames:
            return None
        rendered = None
        grid = frames[-1]
        game = session.game_id.split("-")[0]
        header = (
            f"{game}  level {level + 1}/{len(session.baselines)}  try {try_step}  step {step}  "
            f"{label}  |  {session.frame.state.name}, actions on level {session.level_actions[level]}"
        )
        if self.render_terminal:
            text = f"{header}\n{frame_to_ansi(grid)}"
            if self.frames_in_panels and step > 0:
                rendered = text
            else:
                print(f"\n{text}", flush=True)
        if self.save_frames:
            import os

            key = (session.game_id, level, try_step)
            folder = os.path.join(self.artifact_root, game, f"level{level + 1}_try{try_step}")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"step{step:04d}.png")
            with open(path, "wb") as f:
                f.write(frame_to_png(grid, self.image_scale))
            self._episode_frames.setdefault(key, []).append(path)
            if done:
                self._write_episode_gif(key, folder)
        return rendered

    def _write_episode_gif(self, key: tuple[str, int, int], folder: str) -> None:
        """
        Write an animated GIF of one episode's saved frames.

        We write `episode.gif` to the episode folder, at 150 ms per frame.
        """
        import os

        from PIL import Image

        paths = self._episode_frames.pop(key, [])
        if paths:
            images = [Image.open(p) for p in paths]
            images[0].save(
                os.path.join(folder, "episode.gif"), save_all=True, append_images=images[1:],
                duration=150, loop=0,
            )

    # ---------
    # Reporting
    # ---------
    def get_run_summary(self) -> tuple[dict[str, float], list[dict[str, Any]]]:
        """
        Build the official ARC-AGI-3 report for this run.

        Samples log per-level metrics (e.g., `get_level_score`), but the official numbers are per game
        and per run. Call this once at the end of a run.

        - Game score: RHAE over all levels of the game (`render.get_game_score`). Unsolved levels
          score 0.
        - Total score: the mean game score over every game in the split. Unplayed games count 0 (as
          in competition mode). `total_score_played_games` averages only the games we started, for
          partial runs.
        - Cross-check: the toolkit's scorecard computes the same scores from its own action
          counts. `scorecard_max_abs_diff` should be about 0.

        Returns:
            tuple[dict[str, float], list[dict[str, Any]]]: Scalar metrics, and one row per game.
        """
        games = list(dict.fromkeys(game_id for game_id, _ in self.datasets[self.split]))
        scorecard = self._get_scorecard_scores()
        rows: list[dict[str, Any]] = []
        for game_id in games:
            baselines = [int(b) for b in self._game_infos[game_id].baseline_actions]
            session = self._sessions.get(game_id)
            level_scores = session.get_level_scores() if session else [0.0] * len(baselines)
            rows.append({
                "game_id": game_id,
                "played": session is not None,
                "levels_completed": session.levels_completed if session else 0,
                "num_levels": len(baselines),
                "level_actions": list(session.level_actions) if session else [0] * len(baselines),
                "level_attempts": list(session.level_attempts) if session else [0] * len(baselines),
                "level_baseline_actions": baselines,
                "level_scores": [round(s, 4) for s in level_scores],
                "game_score": get_game_score(level_scores),
                "scorecard_game_score": scorecard.get(game_id),
            })
        played = [r for r in rows if r["played"]]
        metrics: dict[str, float] = {
            "arc/total_score": sum(r["game_score"] for r in rows) / max(1, len(rows)),
            "arc/total_score_played_games": sum(r["game_score"] for r in played) / max(1, len(played)),
            "arc/games": float(len(rows)),
            "arc/games_played": float(len(played)),
            "arc/games_completed": float(sum(r["levels_completed"] == r["num_levels"] for r in rows)),
            "arc/levels_completed": float(sum(r["levels_completed"] for r in rows)),
            "arc/levels_total": float(sum(r["num_levels"] for r in rows)),
            "arc/actions": float(sum(sum(r["level_actions"]) for r in rows)),
        }
        checked = [r for r in played if r["scorecard_game_score"] is not None]
        if checked:
            metrics["arc/scorecard_total_score_played_games"] = (
                sum(r["scorecard_game_score"] for r in checked) / len(checked)
            )
            metrics["arc/scorecard_max_abs_diff"] = max(
                abs(r["game_score"] - r["scorecard_game_score"]) for r in checked
            )
        return metrics, rows

    def _get_scorecard_scores(self) -> dict[str, float]:
        """
        Read each game's score from the toolkit's scorecard.

        The scorecard reports percent. We convert each score to [0, 1.15].

        Returns:
            dict[str, float]: The score of each game ID. The dict is empty if we opened no
            scorecard or cannot read it.
        """
        if self._scorecard_id is None:
            return {}
        try:
            card = self._arcade.get_scorecard(self._scorecard_id)
            return {env.id: env.score / 100.0 for env in (card.environments if card else [])}
        except Exception as e:  # noqa: BLE001 - We run the cross-check as a best effort
            logger.warning("arc_agi3: could not read scorecard %s (%s)", self._scorecard_id, e)
            return {}

    async def close_rollout(self, state: Any) -> None:
        """
        Clear the session's in-progress flag.

        We keep the session open: the next level's sample continues the same play.
        """
        session = self._sessions.get(getattr(state, "game_id", ""), None)
        if session is not None:
            session.active = False


class AsyncArcAgi3Env(ArcAgi3Env):
    """
    Asynchronous ARC-AGI-3 environment.

    Online and competition modes step over HTTP. We run `reset_async` and `step_async` in a worker
    thread.
    """

    async def reset_async(
        self,
        sample_id: int = 0,
        generation_id: int = 0,
        try_step: int = 0,
        batch_id: int = 0,
        **kwargs: Any,
    ) -> ArcAgi3State:
        """
        Reset the environment in a worker thread.
        """
        return await asyncio.to_thread(
            super().reset,
            sample_id=sample_id,
            generation_id=generation_id,
            try_step=try_step,
            batch_id=batch_id,
            **kwargs,
        )

    async def step_async(self, **kwargs: Any) -> ArcAgi3StepResult:
        """
        Step the environment in a worker thread.
        """
        return await asyncio.to_thread(super().step, **kwargs)
