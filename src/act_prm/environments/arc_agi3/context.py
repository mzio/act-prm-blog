"""
The policy's context for an ARC-AGI-3 episode, and how thoughts appear in it

We keep an episode as chat messages: the environment's observations and the model's replies
(`ChatContext`, from show-dont-tell-arc's `strl.generator.chat_context`). Each step adds the reply,
then the environment's next observation, and drops old images, old text grids and reply thinking
(`keep_images`, `keep_text_grids`, `keep_thinking`). Old observations keep their text: the model
still reads what happened at every step.

A thought before an action takes one of three forms (`THOUGHT_STYLES`, `get_thought_parts`):
- "tagged": a text message, `<thought>\\n{z}\\n</thought>`
- "commentary": a text message holding the thought alone (narration before the tool call)
- "thinking": a thinking message, Inkling's native chain of thought
"""

import json
from collections.abc import Callable
from typing import Any

THOUGHT_BOS, THOUGHT_EOS = "<thought>", "</thought>"
THOUGHT_STYLES = ("tagged", "commentary", "thinking")
# Asked for a thought, the native thinking first restates the request ("We need to write the
# thought...", 33 of 36 base-model samples), often quoting the action it was given. An in-character
# opening keeps it a player's thought (0 of 12 restated or quoted the action) that ends in ~90 tokens
THINKING_LEAD = "Looking at the latest frame,"


def get_thought_parts(thought: str, thought_style: str = "tagged") -> list[dict[str, Any]]:
    """
    Return a thought as an assistant message's content parts, in a thought style.
    """
    if thought_style == "thinking":
        return [{"type": "thinking", "thinking": thought}]
    text = f"{THOUGHT_BOS}\n{thought}\n{THOUGHT_EOS}" if thought_style == "tagged" else thought
    return [{"type": "text", "text": text}]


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
            from .render import omit_frame_grids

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
