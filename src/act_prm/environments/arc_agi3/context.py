"""
The policy's context for an ARC-AGI-3 episode, and how thoughts appear in it

An env state holds the episode so far, as in act-prm-tinker and critic-actor-rl: `prior_messages`
(everything before the last reply), `model_response` (the last reply), and `new_messages` (the env's
reply to it). Messages stay in the env's format: an observation carries its frames as `"images"`
(base64 PNGs), and a tool result is {"role": "tool", "type": "function_call_output", "call_id",
"output", "images"}. `get_messages_from_state` turns them into chat messages for the renderer, and
decides what stays in context: the newest `keep_images` observations keep their images, and replies
drop their thinking unless `keep_thinking`. Old observations keep their text: the model still reads
what happened at every step.

A thought before an action takes one of three forms (`THOUGHT_STYLES`, `get_thought_parts`):
- "tagged": a text message, `<thought>\\n{z}\\n</thought>`
- "commentary": a text message holding the thought alone (narration before the tool call)
- "thinking": a thinking message, Inkling's native chain of thought
"""

from typing import Any

THOUGHT_BOS, THOUGHT_EOS = "<thought>", "</thought>"
THOUGHT_STYLES = ("tagged", "commentary", "thinking")
# Asked for a thought, the native thinking first restates the request ("We need to write the
# thought...", 33 of 36 base-model samples), often quoting the action it was given. An in-character
# opening keeps it a player's thought (0 of 12 restated or quoted the action) that ends in ~90 tokens
THINKING_LEAD = "Looking at the latest frame,"

# Keep this in history in place of a reply cut off at the token limit: thousands of tokens of
# half-thoughts would otherwise stay in every later prompt
TRUNCATED_REPLY = "[My reply hit the token limit before I chose an action. I should think more briefly.]"


def get_thought_parts(thought: str, thought_style: str = "tagged") -> list[dict[str, Any]]:
    """
    Return a thought as an assistant message's content parts, in a thought style.
    """
    if thought_style == "thinking":
        return [{"type": "thinking", "thinking": thought}]
    text = f"{THOUGHT_BOS}\n{thought}\n{THOUGHT_EOS}" if thought_style == "tagged" else thought
    return [{"type": "text", "text": text}]


def get_content_parts(content: Any) -> list[dict[str, Any]]:
    """
    Return a message's content as a list of content parts.
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content)


def get_chat_message(message: dict[str, Any], tool_name: str = "game_action") -> dict[str, Any]:
    """
    Return an env-format message as a chat message: a tool result as a tool message, and an
    observation's images as image parts after its text.
    """
    images = [{"type": "image", "image": f"data:image/png;base64,{image}"} for image in message.get("images") or []]
    if message.get("type") == "function_call_output":
        return {"role": "tool", "content": get_content_parts(str(message["output"])) + images,
                "tool_call_id": str(message["call_id"]), "name": tool_name}
    chat_message = {k: v for k, v in message.items() if k not in ("images", "type")}
    if images or isinstance(message.get("content"), str):
        chat_message["content"] = get_content_parts(message.get("content")) + images
    return chat_message


def get_messages_from_state(state: Any, keep_images: int = 2, keep_thinking: bool = False,
                            tool_name: str = "game_action") -> list[dict[str, Any]]:
    """
    Return the conversation a state shows the policy (no system prompt or tools: the LLM adds them
    when it renders): `prior_messages + model_response + new_messages`, as chat messages.

    Args:
        state (Any): An env state (`prior_messages`, `model_response`, `new_messages`).
        keep_images (int): Observations that keep their images, newest first. 0 drops every image.
        keep_thinking (bool): Whether replies keep their thinking.
        tool_name (str): The tool whose results the env returns.

    Returns:
        list[dict[str, Any]]: The messages, with content parts ({"type": "text" | "image" | "thinking"}).
    """
    model_response = state.model_response or []
    if isinstance(model_response, dict):
        model_response = [model_response]
    raw = [*(state.prior_messages or []), *model_response, *(state.new_messages or [])]
    messages = [get_chat_message(m, tool_name) for m in raw]
    # Drop images from all but the newest `keep_images` observations
    with_images = [i for i, m in enumerate(messages) if any(p.get("type") == "image" for p in get_content_parts(m.get("content")))]
    for i in with_images[:max(0, len(with_images) - keep_images)]:
        messages[i] = {**messages[i], "content": [p for p in messages[i]["content"] if p.get("type") != "image"]}
    if not keep_thinking:
        for i, m in enumerate(messages):
            if m["role"] == "assistant" and isinstance(m.get("content"), list):
                messages[i] = {**m, "content": [p for p in m["content"] if p.get("type") != "thinking"]}
    return messages
