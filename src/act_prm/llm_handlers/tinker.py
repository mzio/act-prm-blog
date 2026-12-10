"""
A Tinker-hosted LLM: render chats into tokens, sample from them, and score them

The Act-PRM generators work on token ids: they prompt with chats whose last assistant turn is left
open (e.g., the action-first prompt ends with "{action}\\n\\n<thought>\\n"), and score fixed
completions. So this handler exposes token-level calls on top of Tinker's sampling client:
1. `render_prompt`: a chat as a generation prompt, optionally with the assistant turn already
   started (`prefill`). Inkling's renderer (`tml_v0`) writes an assistant turn as
   `<|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>`, so a
   prefill is the generation prompt, that header, then the prefill's tokens
2. `render_completion`: a prompt plus a fixed completion, closed like a finished assistant turn
3. `sample_tokens` and `compute_logprobs`: Tinker's sampling client, called synchronously (the
   generators are synchronous), with a timeout

After each training step, the trainer passes new weights with `set_sampling_client`.

With `tool_format: "native"`, the handler declares the tools and renders actions as Inkling's own
tool calls, at the token boundary. Callers keep the text form: an assistant turn is
"[<thought>...</thought>\n\n]<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>", and a tool
result is a `role: "tool"` message. The handler renders:
- the tools as a `tool_declare` system message after the system prompt (as
  `create_conversation_prefix_with_tools` does)
- a turn's text before its tool call as a text message, then the call as a tool-call message:
  `<|message_model|>{name}<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`
- a tool result as `<|message_tool|>{name}<|content_text|>...`, named after the call before it
`parse_turn` turns a sampled native turn back into the text form.

Example:
    >>> llm = TinkerLLM("thinkingmachines/Inkling-2-Mini:peft:65536:free")
    >>> llm.set_sampling_client(service_client.create_sampling_client(base_model=llm.model_name))
    >>> prompt = llm.render_prompt(messages, prefill="ACTION\\n\\n<thought>\\n")
    >>> samples = llm.sample_tokens(prompt, num_samples=4, max_tokens=96, stop=["</thought>"])
"""

import json
import re
from typing import Any

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.model_info import get_recommended_renderer_name
from tinker_cookbook.renderers import Message, ToolCall
from tinker_cookbook.tokenizer_utils import get_tokenizer

from .base import LLM

# The special tokens that open and close an assistant turn in Inkling's `tml_v0` renderer
ASSISTANT_HEADER = ("message_model", "content_text")
THINKING_HEADER = ("message_model", "content_thinking")
ASSISTANT_END = ("end_message", "content_model_end_sampling")
TOOL_FORMATS = ("text", "native")
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)


def split_tool_call(content: str) -> tuple[str, dict[str, Any] | None]:
    """
    Split an assistant turn's text into the text before its first tool call and the call
    ({"name", "arguments"}), or (the whole text, None) if it has no tool call that parses.
    """
    match = TOOL_CALL_RE.search(content)
    if match is None:
        return content, None
    try:
        call = json.loads(match.group(1))
    except json.JSONDecodeError:
        return content, None
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return content, None
    arguments = call.get("arguments", {})
    return content[:match.start()].strip(), {"name": call["name"], "arguments": arguments if isinstance(arguments, dict) else {}}


def load_env_tools(env_name: str) -> list[dict[str, Any]]:
    """
    Return an environment's tool descriptions (`name`, `description`, `parameters`), from
    `act_prm.environments.{env_name}.tools.TOOL_CLASSES`.
    """
    from importlib import import_module
    tool_classes = import_module(f"act_prm.environments.{env_name}.tools").TOOL_CLASSES
    return [tool_class().get_tool_desc() for tool_class in tool_classes.values()]


def get_tool_call_text(name: str, arguments: dict[str, Any]) -> str:
    """
    Return a tool call in the text form the traces use.
    """
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments}, ensure_ascii=False)}\n</tool_call>"


class TinkerLLM(LLM):
    """
    A model on Tinker, called at the token level.

    Attributes:
        model_name (str): The Tinker base model (e.g., "thinkingmachines/Inkling-2-Mini:peft:65536:free").
        tokenizer (Any): The model's tokenizer.
        renderer (renderers.Renderer): Renders chats into model inputs.
        sampling_client (tinker.SamplingClient | None): The policy's current weights.
        base_sampling_client (tinker.SamplingClient | None): The frozen base model (to score with
            `score_with_base`).
        tool_format (str): "text" (tool calls as `<tool_call>` text, no tool declaration) or "native"
            (declared tools and Inkling's tool-call messages).
        tools (list[dict[str, Any]]): The tools to declare with "native" (`name`, `description`,
            `parameters`).
    """

    def __init__(
        self,
        model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        renderer_name: str | None = None,
        effort: float | None = None,
        max_context_length: int | None = None,
        request_timeout: float = 1800.0,
        tool_format: str = "text",
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Load the tokenizer and renderer.

        Args:
            model (str): The Tinker base model.
            renderer_name (str | None): The cookbook renderer. None uses the model's recommended one.
            effort (float | None): Thinking effort for renderers that take one ("tml_v0"). Act-PRM
                prompts prefill the assistant turn, so the model writes text, not thinking.
            max_context_length (int | None): The context window. A longer prompt raises `ValueError`.
            request_timeout (float): Most seconds to wait for one Tinker request.
            tool_format (str): "text" or "native" (see the module docstring).
            tools (list[dict[str, Any]] | None): The tools to declare with "native".
            **kwargs: Arguments for `LLM`.

        Raises:
            ValueError: If `tool_format` is unknown, or "native" has no tools.
        """
        super().__init__(model=model, **kwargs)
        self.renderer_name = renderer_name or get_recommended_renderer_name(model)
        self.tokenizer = get_tokenizer(model)
        self.renderer = renderers.get_renderer(self.renderer_name, self.tokenizer, model_name=model)
        self.effort = effort
        self.max_context_length = max_context_length
        self.request_timeout = request_timeout
        self.sampling_client: tinker.SamplingClient | None = None
        self.base_sampling_client: tinker.SamplingClient | None = None
        special = self.tokenizer.tml_tokenizer.encode_special
        self.assistant_header = [int(special(name)) for name in ASSISTANT_HEADER]
        self.thinking_header = [int(special(name)) for name in THINKING_HEADER]
        self.end_message = int(special("end_message"))
        self.assistant_end = [int(special(name)) for name in ASSISTANT_END]
        self.tool_call_header = int(special("content_invoke_tool_json"))
        if tool_format not in TOOL_FORMATS:
            raise ValueError(f"tool_format must be one of {TOOL_FORMATS}, got {tool_format!r}")
        if tool_format == "native" and not tools:
            raise ValueError("tool_format: native needs the tools to declare")
        self.tool_format = tool_format
        self.tools = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("parameters", {})}
                      for t in (tools or [])]

    # -----
    # Setup
    # -----
    def set_sampling_client(self, sampling_client: tinker.SamplingClient) -> None:
        """
        Sample from new weights (e.g., the trainer's LoRA after an update).
        """
        self.sampling_client = sampling_client

    # ---------
    # Rendering
    # ---------
    def encode(self, text: str) -> list[int]:
        """
        Return a text's tokens (no special tokens).
        """
        return list(self.tokenizer.encode(text))

    def decode(self, tokens: list[int]) -> str:
        """
        Return the text of tokens.
        """
        return self.tokenizer.decode(list(tokens))

    def render_prompt(self, messages: list[dict[str, Any]], prefill: str | None = None) -> list[int]:
        """
        Render a chat as a generation prompt.

        Args:
            messages (list[dict[str, Any]]): The chat (`role`, `content`), without the turn to generate.
            prefill (str | None): Text the assistant turn starts with. None leaves the turn to the
                model (it may think first); "" opens a text turn with nothing in it.

        Returns:
            list[int]: The prompt's tokens.
        """
        if self.tool_format == "native":
            return self._render_native_prompt(messages, prefill)
        chat = [Message(role=m["role"], content=m["content"]) for m in messages]
        if self.effort is not None:
            model_input = self.renderer.build_generation_prompt(chat, effort=self.effort)
        else:
            model_input = self.renderer.build_generation_prompt(chat)
        tokens = list(model_input.to_ints())
        if prefill is not None:
            tokens += self.assistant_header + self.encode(prefill)
        return tokens

    def render_completion(self, messages: list[dict[str, Any]], *parts: str) -> tuple[list[int], list[int]]:
        """
        Render a chat plus a finished assistant turn made of text parts.

        Each part is encoded on its own, so each part's tokens sit at known positions (e.g., the
        action's tokens, to score p(action | state, thought)).

        Args:
            messages (list[dict[str, Any]]): The chat before the assistant turn.
            *parts (str): The assistant turn's text, in parts.

        Returns:
            tuple[list[int], list[int]]: The full tokens, and each part's token count (the last
            part's count includes the tokens that end the turn).
        """
        if self.tool_format == "native":
            return self._render_native_completion(messages, parts)
        tokens = self.render_prompt(messages, prefill="")
        counts = []
        for part in parts:
            part_tokens = self.encode(part)
            tokens += part_tokens
            counts.append(len(part_tokens))
        tokens += self.assistant_end
        counts[-1] += len(self.assistant_end)
        return tokens, counts

    # ------------------------------
    # Native tool calls ("native")
    # ------------------------------
    def to_native_messages(self, messages: list[dict[str, Any]]) -> list[Message]:
        """
        Return a text-form chat as cookbook messages with native tool calls: the tool declaration
        after the system prompt (or first), each assistant turn's tool call as a `ToolCall`, and each
        tool result named after the call before it.
        """
        chat: list[Message] = []
        declare = self.renderer.create_conversation_prefix_with_tools(self.tools)[0]
        if not messages or messages[0]["role"] != "system":
            chat.append(declare)
        last_name, n_calls = "tool", 0
        for message in messages:
            role, content = message["role"], message["content"]
            if role == "assistant":
                text, call = split_tool_call(content)
                if call is None:
                    chat.append(Message(role="assistant", content=content))
                    continue
                last_name = call["name"]
                tool_call = ToolCall(function=ToolCall.FunctionBody(name=last_name, arguments=json.dumps(call["arguments"])),
                                     id=f"call_{n_calls}")
                n_calls += 1
                chat.append(Message(role="assistant", content=text, tool_calls=[tool_call]))
            elif role == "tool":
                chat.append(Message(role="tool", content=content, name=last_name, tool_call_id=f"call_{max(n_calls - 1, 0)}"))
            else:
                chat.append(Message(role=role, content=content))
            if role == "system" and len(chat) == 1:
                chat.append(declare)
        return chat

    def _render_native_prompt(self, messages: list[dict[str, Any]], prefill: str | None) -> list[int]:
        """
        Render a chat as a generation prompt with native tool calls. A nonempty `prefill` opens a
        text message with it; "" or None leaves the turn to the model (text, a tool call, or both).
        """
        chat = self.to_native_messages(messages)
        if self.effort is not None:
            model_input = self.renderer.build_generation_prompt(chat, effort=self.effort)
        else:
            model_input = self.renderer.build_generation_prompt(chat)
        tokens = list(model_input.to_ints())
        if prefill:
            tokens += self.assistant_header + self.encode(prefill)
        return tokens

    def encode_native_tool_call(self, name: str, arguments: dict[str, Any]) -> list[int]:
        """
        Return a tool-call message's tokens, closing the turn, as the renderer writes them
        ("name" then "args", the arguments with sorted keys, compact separators).
        """
        dump = lambda value, **kw: json.dumps(value, separators=(",", ":"), ensure_ascii=False, **kw)
        body = f'{{"name":{dump(name)},"args":{dump(arguments, sort_keys=True)}}}'
        return [self.assistant_header[0]] + self.encode(name) + [self.tool_call_header] + self.encode(body) + self.assistant_end

    def _render_native_completion(self, messages: list[dict[str, Any]], parts: tuple[str, ...]) -> tuple[list[int], list[int]]:
        """
        Render a chat plus a finished assistant turn with native tool calls (see `render_completion`).
        The text parts before the last make one text message; the last part is the action, a tool
        call (its text form) or, if it has none, text. The first part's count includes the text
        message's opening tokens, the text's last part's count its closing token.
        """
        tokens = self._render_native_prompt(messages, prefill=None)
        *text_parts, action = parts
        counts = []
        if any(text_parts):
            text_parts[-1] = text_parts[-1].rstrip()  # The text message ends where the tool call starts
            for i, part in enumerate(text_parts):
                part_tokens = (self.assistant_header if i == 0 else []) + self.encode(part)
                if i == len(text_parts) - 1:
                    part_tokens += [self.end_message]
                tokens += part_tokens
                counts.append(len(part_tokens))
        else:
            counts += [0] * len(text_parts)
        text, call = split_tool_call(action)
        if call is None:
            action_tokens = self.assistant_header + self.encode(action) + self.assistant_end
        else:
            prefix = (self.assistant_header + self.encode(text) + [self.end_message]) if text else []
            action_tokens = prefix + self.encode_native_tool_call(call["name"], call["arguments"])
        tokens += action_tokens
        counts.append(len(action_tokens))
        return tokens, counts

    def parse_turn(self, tokens: list[int]) -> str:
        """
        Return a sampled native turn in the text form: its text, then its first tool call as
        `<tool_call>` text. A turn the renderer cannot parse comes back as its decoded text.
        """
        message, _ = self.renderer.parse_response(list(tokens))
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text")
        text = str(content or "").strip()
        calls = message.get("tool_calls") or []
        if not calls:
            return text
        try:
            arguments = json.loads(calls[0].function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {}
        call_text = get_tool_call_text(calls[0].function.name, arguments if isinstance(arguments, dict) else {})
        return f"{text}\n\n{call_text}" if text else call_text

    # --------
    # Sampling
    # --------
    def _check_length(self, length: int, max_new_tokens: int = 0) -> None:
        """
        Raise `ValueError` if a prompt (plus its generation) does not fit the context window.
        """
        if self.max_context_length is not None and length + max_new_tokens > self.max_context_length:
            raise ValueError(f"The prompt ({length} tokens) + {max_new_tokens} new tokens exceed the "
                             f"{self.max_context_length}-token context")

    def sample(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 1024,
        num_return_sequences: int = 1,
        **generation_kwargs: Any,
    ) -> list[str]:
        """
        Sample replies to a chat, as text (the `LLM` interface; tools are not rendered).
        """
        chat = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + list(messages or [])
        samples = self.sample_tokens(self.render_prompt(chat), num_return_sequences, max_new_tokens,
                                     generation_kwargs.get("temperature", 1.0))
        return [self.renderer.parse_response(tokens)[0]["content"] for tokens, _ in samples]

    def sample_tokens(
        self,
        prompt_tokens: list[int],
        num_samples: int = 1,
        max_tokens: int = 256,
        temperature: float = 1.0,
        stop: list[str] | list[int] | None = None,
    ) -> list[tuple[list[int], list[float]]]:
        """
        Sample completions of a prompt.

        Args:
            prompt_tokens (list[int]): The prompt.
            num_samples (int): Completions to sample.
            max_tokens (int): Most tokens per completion.
            temperature (float): Sampling temperature.
            stop (list[str] | list[int] | None): Stop strings or stop token ids. None stops where the
                renderer ends a turn.

        Returns:
            list[tuple[list[int], list[float]]]: Each completion's tokens and their logprobs.
        """
        if self.sampling_client is None:
            raise RuntimeError("No sampling client: call set_sampling_client first")
        self._check_length(len(prompt_tokens), max_tokens)
        params = tinker.SamplingParams(
            max_tokens=max_tokens, temperature=temperature,
            stop=stop if stop is not None else self.renderer.get_stop_sequences(),
        )
        response = self.sampling_client.sample(
            tinker.ModelInput.from_ints(prompt_tokens), num_samples=num_samples, sampling_params=params,
        ).result(timeout=self.request_timeout)
        samples = [(list(s.tokens), [float(lp) for lp in (s.logprobs or [])]) for s in response.sequences]
        self._increment_token_count(len(prompt_tokens) * num_samples, sum(len(t) for t, _ in samples))
        return samples

    def compute_logprobs_many(self, sequences: list[list[int]], use_base: bool = False) -> list[list[float | None]]:
        """
        Return each sequence's per-token logprobs (see `compute_logprobs`), sending every request
        before waiting on any, so they run in parallel.
        """
        client = self.base_sampling_client if use_base else self.sampling_client
        if client is None:
            raise RuntimeError(f"No {'base ' if use_base else ''}sampling client")
        for tokens in sequences:
            self._check_length(len(tokens))
        futures = [client.compute_logprobs(tinker.ModelInput.from_ints(tokens)) for tokens in sequences]
        results = [list(future.result(timeout=self.request_timeout)) for future in futures]
        self._increment_token_count(sum(len(t) for t in sequences), 0)
        return results

    def compute_logprobs(self, tokens: list[int], use_base: bool = False) -> list[float | None]:
        """
        Return each token's logprob given the tokens before it (None for the first token).

        Args:
            tokens (list[int]): The sequence.
            use_base (bool): Score with the frozen base model instead of the policy.
        """
        client = self.base_sampling_client if use_base else self.sampling_client
        if client is None:
            raise RuntimeError(f"No {'base ' if use_base else ''}sampling client")
        self._check_length(len(tokens))
        logprobs = client.compute_logprobs(tinker.ModelInput.from_ints(tokens)).result(timeout=self.request_timeout)
        self._increment_token_count(len(tokens), 0)
        return list(logprobs)
