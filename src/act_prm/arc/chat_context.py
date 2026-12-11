"""
Chat context and policy for one episode

We keep an episode as chat messages: the environment's observations and the model's replies.
For each step, we:
1. Render the messages with the LLM, and sample a reply (`ChatPolicy.act`)
2. Add the reply, then the environment's next observation (`ChatPolicy.observe`)
3. Drop old images, old text grids and reply thinking (`keep_images`, `keep_text_grids`,
   `keep_thinking`)

Old observations keep their text: the model still reads what happened at every step.
"""

import json
from collections.abc import Callable
from typing import Any

from .policy_text import with_policy_only_text
from ..llm_handlers.types import ActionFromLLM

# Keep this in history in place of a reply cut off at the token limit (see `ChatContext.add_reply`)
TRUNCATED_REPLY = "[My reply hit the token limit before I chose an action. I should think more briefly.]"


def _get_content_parts(content: Any) -> list[dict[str, Any]]:
    """
    Return a message's content as a list of content parts.
    """
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content)


class ChatContext:
    """
    An episode's conversation, without the system prompt and the tool declaration.

    We take the system prompt and tools from the environment's first state. The LLM adds them when
    it renders the conversation.

    Attributes:
        messages (list[dict[str, Any]]): The conversation, as chat message dicts.
        system_prompt (str): The environment's system prompt.
        tools (list[dict[str, Any]]): The environment's tool descriptions.
    """

    def __init__(
        self,
        keep_images: int = 1,
        keep_text_grids: int | None = None,
        grid_remover: Callable[[str], str] | None = None,
        keep_thinking: bool = False,
        tool_name: str = "game_action",
    ) -> None:
        """
        Set how much of each observation and reply stays in context.

        Args:
            keep_images (int): Number of newest observations that keep their images. We strip
                images from all earlier messages. 0 drops every image.
            keep_text_grids (int | None): Number of newest observations that keep their text
                grids (e.g., arc_agi3's hex grid with `frame_image: with_text`). We pass every
                earlier observation's text through `grid_remover`. None keeps every grid.
            grid_remover (Callable[[str], str] | None): Function that removes the grids from an
                observation's text. None uses arc_agi3's `omit_frame_grids`, which puts a one-line
                placeholder in place of each grid.
            keep_thinking (bool): Whether replies keep their thinking. Default: ``False``. Without
                it, history keeps each reply's text and tool calls.
            tool_name (str): Tool name for the environment's tool results.
        """
        self.keep_images = max(0, int(keep_images))
        self.keep_text_grids = None if keep_text_grids is None else max(0, int(keep_text_grids))
        if grid_remover is None:
            from ..environments.arc_agi3.render import omit_frame_grids

            grid_remover = omit_frame_grids
        self.grid_remover = grid_remover
        self.keep_thinking = keep_thinking
        self.tool_name = tool_name

        self.messages: list[dict[str, Any]] = []
        self.system_prompt: str = ""
        self.tools: list[dict[str, Any]] = []
        # Indices of the messages that carry images, and of each observation's messages, oldest first
        self._image_message_indices: list[int] = []
        self._observation_message_indices: list[list[int]] = []

    def start(self, state: Any) -> None:
        """
        Start a new conversation from the environment's first state.

        Args:
            state (Any): The state `env.reset` returned.
        """
        self.messages = []
        self.system_prompt = state.system_prompt
        self.tools = list(state.tools or [])
        self._image_message_indices = []
        self._observation_message_indices = []
        self.observe(state)

    def observe(self, state: Any) -> None:
        """
        Add the environment's new messages to the conversation.

        We add tool outputs as tool messages, and other messages as user messages. We put the
        observation's images after the last new message's text. Then we strip images from all but
        the newest `keep_images` observations, and text grids from all but the newest
        `keep_text_grids`.

        Args:
            state (Any): The state after `reset` or `step`.
        """
        new_messages: list[dict[str, Any]] = []
        for env_message in state.new_messages:
            if env_message.get("role") == "tool":
                new_messages.append({
                    "role": "tool",
                    "content": with_policy_only_text(str(env_message["output"]), state),
                    "tool_call_id": str(env_message["call_id"]),
                    "name": self.tool_name,
                })
            else:
                new_messages.append({
                    "role": "user", "content": with_policy_only_text(str(env_message["content"]), state),
                })
        images = list(getattr(state, "observation_images", None) or [])
        if new_messages and images:
            last = new_messages[-1]
            last["content"] = _get_content_parts(last["content"]) + [
                {"type": "image", "image": f"data:image/png;base64,{image_b64}"} for image_b64 in images
            ]
            self._image_message_indices.append(len(self.messages) + len(new_messages) - 1)
        if new_messages:
            self._observation_message_indices.append(
                list(range(len(self.messages), len(self.messages) + len(new_messages)))
            )
        self.messages.extend(new_messages)
        self._drop_old_images()
        self._drop_old_grids()

    def add_reply(self, reply: dict[str, Any], truncated: bool = False) -> None:
        """
        Add the model's reply, without its thinking unless `keep_thinking`.

        A reply cut off at the token limit parses as one raw text part, unfinished thinking
        included. We keep `TRUNCATED_REPLY` in its place: thousands of tokens of half-thoughts
        would otherwise stay in every later prompt.

        Args:
            reply (dict[str, Any]): A parsed reply (e.g., from `TinkerLLM.sample`).
            truncated (bool): Whether sampling stopped at the token limit.
        """
        if truncated and not reply.get("tool_calls"):
            self.messages.append({"role": "assistant", "content": [{"type": "text", "text": TRUNCATED_REPLY}]})
            return
        parts = _get_content_parts(reply["content"])
        if not self.keep_thinking:
            parts = [part for part in parts if part["type"] != "thinking"]
        message: dict[str, Any] = {"role": "assistant", "content": parts}
        if reply.get("tool_calls"):
            message["tool_calls"] = list(reply["tool_calls"])
        self.messages.append(message)

    def _drop_old_images(self) -> None:
        """
        Strip the images from all but the newest `keep_images` image-carrying messages.
        """
        num_to_drop = len(self._image_message_indices) - self.keep_images
        for index in self._image_message_indices[:max(0, num_to_drop)]:
            message = self.messages[index]
            message["content"] = [part for part in _get_content_parts(message["content"]) if part["type"] != "image"]
        self._image_message_indices = self._image_message_indices[max(0, num_to_drop):]

    def _drop_old_grids(self) -> None:
        """
        Remove the text grids from all but the newest `keep_text_grids` observations.

        We remove an observation's grids once, when it falls out of the newest `keep_text_grids`.
        The text before each removed grid stays the same, and Tinker's prefix cache still applies up
        to it.
        """
        if self.keep_text_grids is None:
            return
        num_to_drop = len(self._observation_message_indices) - self.keep_text_grids
        for indices in self._observation_message_indices[:max(0, num_to_drop)]:
            for index in indices:
                message = self.messages[index]
                if isinstance(message["content"], str):
                    message["content"] = self.grid_remover(message["content"])
                else:
                    message["content"] = [
                        {**part, "text": self.grid_remover(part["text"])} if part["type"] == "text" else part
                        for part in message["content"]
                    ]
        self._observation_message_indices = self._observation_message_indices[max(0, num_to_drop):]

    def export_messages(self, start: int = 0, end: int | None = None) -> list[dict[str, Any]]:
        """
        Serialize part of the conversation to plain message dicts, e.g., for a replay buffer.

        We write each message as {"role", "content"}, with string content: its text parts, `[image]`
        per image, and its thinking only with `keep_thinking`. We write tool calls after the text,
        as `<tool_call>{"name": ..., "arguments": ...}</tool_call>` (the form
        `replay_buffer.memory.features` parses).

        Args:
            start (int): Index of the first message.
            end (int | None): Index after the last message. None means the end.

        Returns:
            list[dict[str, Any]]: The messages.
        """
        exported = []
        for message in self.messages[start:end]:
            pieces = []
            for part in _get_content_parts(message["content"]):
                if part["type"] == "text":
                    pieces.append(part["text"])
                elif part["type"] == "image":
                    pieces.append("[image]")
                elif part["type"] == "thinking" and self.keep_thinking:
                    pieces.append(f"<thinking>{part['thinking']}</thinking>")
            for call in message.get("tool_calls") or []:
                arguments = json.loads(call.function.arguments or "{}")
                pieces.append(f"<tool_call>{json.dumps({'name': call.function.name, 'arguments': arguments})}</tool_call>")
            exported.append({"role": message["role"], "content": "\n".join(piece for piece in pieces if piece)})
        return exported


class ChatPolicy:
    """
    A policy for the rollout loop: an LLM that replies to a `ChatContext`.

    Call `start` with an episode's first state, then alternate `act` and `observe`.

    Example:
        >>> policy = ChatPolicy(llm, ChatContext(keep_images=1, keep_text_grids=1))
        >>> policy.start(state)
        >>> actions, stats = await policy.act()
        >>> result = env.step(parsed_actions=actions, model_response=None, current_state=state)
        >>> policy.observe(result.state)

    Attributes:
        llm (Any): The LLM, e.g., `TinkerLLM`. It needs `sample_replies_async` and
            `get_actions`.
        context (ChatContext): The conversation.
        turn_stats (list[Any]): Statistics of each call to `act`.
        last_sample (Any): The last call's `SampledReply` (reply, tokens, logprobs, statistics).
    """

    def __init__(self, llm: Any, context: ChatContext | None = None) -> None:
        """
        Pair an LLM with a conversation.

        Args:
            llm (Any): The LLM.
            context (ChatContext | None): The conversation. None uses `ChatContext()`.
        """
        self.llm = llm
        self.context = context or ChatContext()
        self.turn_stats: list[Any] = []
        self.last_sample: Any = None

    @property
    def messages(self) -> list[dict[str, Any]]:
        """
        Return the conversation.
        """
        return self.context.messages

    def export_messages(self, start: int = 0, end: int | None = None) -> list[dict[str, Any]]:
        """
        Serialize part of the conversation (see `ChatContext.export_messages`).
        """
        return self.context.export_messages(start, end)

    def start(self, state: Any) -> None:
        """
        Start a new episode from the environment's first state.
        """
        self.turn_stats = []
        self.context.start(state)

    def observe(self, state: Any) -> None:
        """
        Add the environment's new messages to the conversation.
        """
        self.context.observe(state)

    async def act(self) -> tuple[list[ActionFromLLM], Any]:
        """
        Sample the model's next reply, add it to the conversation, and parse it into actions.

        Returns:
            tuple[list[ActionFromLLM], Any]: The reply's text and tool calls as actions, and the
            call's statistics (`TurnStats`).
        """
        # Use this call's own record: other policies may share the LLM concurrently
        samples = await self.llm.sample_replies_async(
            system_prompt=self.context.system_prompt, messages=self.context.messages, tools=self.context.tools,
        )
        self.last_sample = samples[0]
        self.context.add_reply(self.last_sample.reply, truncated=self.last_sample.stats.stop_reason == "length")
        stats = self.last_sample.stats
        stats.turn = len(self.turn_stats)
        self.turn_stats.append(stats)
        return self.llm.get_actions([self.last_sample.reply]), stats
