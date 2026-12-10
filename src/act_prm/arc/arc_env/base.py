"""
Parent environment and tool classes
"""

from abc import ABC, abstractmethod
from typing import Any

from .types import EnvironmentState, EnvironmentStepResult


class SkipSample(Exception):
    """
    Signal that `reset` cannot play a sample right now.

    Environments whose samples depend on each other raise this. For example, arc_agi3 raises it for
    level k+1 until the agent solves level k. A rollout loop should count the sample as skipped,
    not crashed, and write nothing to the replay buffer.
    """


class Environment(ABC):
    """
    Parent class for environments.

    Subclasses fill `self.datasets` with the samples of each split, and implement `reset` and
    `step`.

    A playthrough is a chain of episodes from one start sample (`get_start_samples`). An episode's
    final state names the next one (`next_sample_id`, `next_try_step`), and the rollout loop resets
    to it, until a final state has `next_sample_id` None. By default, a playthrough is one episode.
    arc_agi3 chains a game's levels, with tries per level.

    Attributes:
        datasets (dict[str, list[Any]]): Samples for each split.
        split (str): Split that `reset` draws samples from.
        num_tries (int | None): Most tries per sample, for envs that chain tries. None: no count limit.
        samples_per_playthrough (int | None): Samples a playthrough chains, from its start sample,
            for envs that chain samples (arc_agi3: levels per game). None chains all.
    """

    def __init__(
        self,
        max_turns: int | None = None,
        num_tries: int | None = 1,
        split: str = "train",
        seed: int = 0,
        data_seed: int | None = None,
        verbose: bool = False,
        samples_per_playthrough: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.max_turns = max_turns
        self.num_tries = num_tries
        self.split = split
        self.seed = seed
        self.data_seed = data_seed if data_seed is not None else seed
        self.verbose = verbose
        self.samples_per_playthrough = samples_per_playthrough or None  # 0 plays all, like None
        self.datasets: dict[str, list[Any]] = {self.split: []}

    def __len__(self) -> int:
        """
        Return the number of samples in the current split.
        """
        return len(self.datasets[self.split])

    def adjust_sample_id(self, sample_id: int) -> int:
        """
        Wrap a sample index into the range of the current split.
        """
        return sample_id % len(self.datasets[self.split])

    @abstractmethod
    def reset(
        self,
        sample_id: int,
        generation_id: int,
        try_step: int = 0,
        batch_id: int = 0,
    ) -> EnvironmentState:
        """
        Start a new episode on one sample.
        """
        raise NotImplementedError

    @abstractmethod
    def step(self, **kwargs: Any) -> EnvironmentStepResult:
        """
        Perform one step of the environment.
        """
        raise NotImplementedError

    async def reset_async(self, **kwargs: Any) -> EnvironmentState:
        """
        Start an episode (see `reset`). Subclasses may run it off the event loop.
        """
        return self.reset(**kwargs)

    async def step_async(self, **kwargs: Any) -> EnvironmentStepResult:
        """
        Perform one step (see `step`). Subclasses may run it off the event loop.
        """
        return self.step(**kwargs)

    def get_start_samples(self) -> dict[str, int]:
        """
        Return the samples a playthrough starts from, by label, in the current split.

        By default, every sample starts a playthrough, labeled by its index.
        """
        return {str(index): index for index in range(len(self))}

    def get_run_summary(self) -> tuple[dict[str, float], list[dict[str, Any]]]:
        """
        Return the run's scalar metrics, and one row per playthrough. The default reports nothing.
        """
        return {}, []

    async def close_rollout(self, state: Any) -> None:
        """
        Make a best-effort cleanup after one rollout.

        Generators call this in a `finally` after each rollout. Overrides must be idempotent. The
        default does nothing.
        """
        return None


class BaseTool(ABC):
    """
    Parent tool class.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    @abstractmethod
    def __call__(self, **kwargs: Any) -> Any:
        """
        Execute the tool.
        """
        raise NotImplementedError

    @abstractmethod
    def get_tool_desc(self) -> dict[str, Any]:
        """
        Return the tool description for function calling.
        """
        raise NotImplementedError
