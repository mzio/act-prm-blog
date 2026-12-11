"""
Inkling-2-Mini on Tinker with images and native tool calls, for Act-PRM on ARC-AGI-3

A prompt with images is a `tinker.ModelInput` of text and image chunks, not a list of token ids, so
we keep prompts as `ModelInput`s and append the assistant turn's tokens as a text chunk. An Inkling
turn is a run of model messages: optional thinking, optional text, then the tool call. A thought
takes one of three forms (`thought_style`):
- "tagged": a text message, `<|message_model|><|content_text|><thought>\\n{z}\\n</thought><|end_message|>`
- "commentary": a text message with no tags, `<|message_model|><|content_text|>{z}<|end_message|>`
  (narration before the tool call)
- "thinking": the native chain of thought, `<|message_model|><|content_thinking|>{z}<|end_message|>`
  (the renderer keeps past turns' thinking in the prompt when the messages carry it)
An action: `<|message_model|>game_action<|content_invoke_tool_json|>{"name":"game_action","args":{...}}`
  `<|end_message|><|content_model_end_sampling|>` (Inkling's native tool call)

`check_turn_tokens` compares these with the renderer's own SFT rendering of the same turn.

Example:
    >>> policy = ArcPolicy()
    >>> policy.set_sampling_client(service_client.create_sampling_client(base_model=policy.model_name))
    >>> prompt = policy.render_state(trace.system_prompt, trace.tools, get_state_messages(trace, 3))
    >>> full = policy.append(prompt, policy.thought_tokens("I'll click the red cell.") + policy.action_tokens(trace.actions[3]))
"""

import json
from typing import Any

import numpy as np
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.renderers import Message
from tinker_cookbook.supervised.common import create_rightshifted_model_input_and_leftshifted_targets

from ..llm_handlers.tinker import TinkerLLM
from .human_traces import V10_EFFORT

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


def get_tool_specs(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Return environment tool descriptions as cookbook tool specs (no "type").
    """
    return [{"name": t["name"], "description": t.get("description", ""), "parameters": t["parameters"]} for t in tools]


def get_text_tokens(model_input: tinker.ModelInput) -> list[int | None]:
    """
    Return a prompt's token ids, with None at image positions.
    """
    out: list[int | None] = []
    for chunk in model_input.chunks:
        if isinstance(chunk, tinker.types.EncodedTextChunk):
            out += list(chunk.tokens)
        else:
            out += [None] * chunk.length
    return out


class ArcPolicy:
    """
    The policy's token-level calls, with images.

    Attributes:
        model_name (str): The Tinker base model.
        llm (TinkerLLM): The text handler (tokenizer, renderer, special tokens, native tool calls).
        effort (float): The thinking effort in the prompt (v10: 0.3).
        thought_style (str): How a thought appears in the turn: "tagged", "commentary" or "thinking".
        thought_lead (str): The words that open every sampled thought (`THINKING_LEAD` for "thinking",
            none otherwise); they are part of the thought.
        sampling_client (tinker.SamplingClient | None): The policy's current weights.
    """

    def __init__(self, model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
                 effort: float = V10_EFFORT, request_timeout: float = 1800.0, thought_style: str = "tagged") -> None:
        if thought_style not in THOUGHT_STYLES:
            raise ValueError(f"thought_style must be one of {THOUGHT_STYLES}, got {thought_style!r}")
        self.model_name = model_name
        self.thought_style = thought_style
        self.thought_lead = THINKING_LEAD if thought_style == "thinking" else ""
        self.llm = TinkerLLM(model=model_name, effort=effort, request_timeout=request_timeout,
                             tool_format="native", tools=[{"name": "game_action", "parameters": {}}])
        self.renderer = self.llm.renderer
        self.tokenizer = self.llm.tokenizer
        self.effort = effort
        self.request_timeout = request_timeout
        self.sampling_client: tinker.SamplingClient | None = None

    def set_sampling_client(self, sampling_client: tinker.SamplingClient) -> None:
        self.sampling_client = sampling_client

    # ---------
    # Rendering
    # ---------
    def get_messages(self, system_prompt: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> list[Message]:
        """
        Return the conversation with the system prompt and the tool declaration in front.
        """
        prefix = self.renderer.create_conversation_prefix_with_tools(get_tool_specs(tools), system_prompt=system_prompt)
        return [*prefix, *messages]

    def render_state(self, system_prompt: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> tinker.ModelInput:
        """
        Render a state as a generation prompt (text and image chunks), as the v10 policy sees it.
        """
        return self.renderer.build_generation_prompt(self.get_messages(system_prompt, tools, messages), effort=self.effort)

    @staticmethod
    def append(model_input: tinker.ModelInput, tokens: list[int]) -> tinker.ModelInput:
        """
        Return a prompt with text tokens appended.
        """
        return tinker.ModelInput(chunks=[*model_input.chunks, tinker.types.EncodedTextChunk(tokens=list(tokens))])

    def thought_header(self) -> list[int]:
        """
        Return the header of a thought's message: a text message, or a thinking one.
        """
        if self.thought_style == "thinking":
            return [self.llm.assistant_header[0], int(self.tokenizer.tml_tokenizer.encode_special("content_thinking"))]
        return list(self.llm.assistant_header)

    def thought_tokens(self, thought: str) -> list[int]:
        """
        Return a thought as its message (the start of the assistant turn), in the thought style.
        """
        text = f"{THOUGHT_BOS}\n{thought}\n{THOUGHT_EOS}" if self.thought_style == "tagged" else thought
        return self.thought_header() + self.llm.encode(text) + [self.llm.end_message]

    def thought_prefill(self) -> list[int]:
        """
        Return the tokens that open a thought: its message header, then "<thought>\\n" when tagged, or
        the thought's lead.
        """
        opening = f"{THOUGHT_BOS}\n" if self.thought_style == "tagged" else self.thought_lead
        return self.thought_header() + (self.llm.encode(opening) if opening else [])

    def action_tokens(self, args: dict[str, Any]) -> list[int]:
        """
        Return a `game_action` call as a native tool-call message that ends the turn.
        """
        return self.llm.encode_native_tool_call("game_action", args)

    def arg_span(self, action: list[int]) -> tuple[int, int]:
        """
        Return the [start, end) positions of an action's arguments within its tokens: the JSON object
        after `"args":`, without the call's header, name, and closing tokens (which carry the format,
        not the choice of action).
        """
        start = next(k for k in range(len(action) + 1) if self.decode(action[:k]).endswith('"args":'))
        end = len(action) - len(self.llm.assistant_end) - 1  # Drop the closing "}" and the turn's end
        return start, end

    def decode(self, tokens: list[int]) -> str:
        return self.llm.decode(tokens)

    def decode_prompt(self, model_input: tinker.ModelInput) -> str:
        """
        Decode a prompt, with `<image: N tokens>` for each image chunk.
        """
        pieces = []
        for chunk in model_input.chunks:
            if isinstance(chunk, tinker.types.EncodedTextChunk):
                pieces.append(self.llm.decode(list(chunk.tokens)))
            else:
                pieces.append(f"<image: {chunk.length} tokens>")
        return "".join(pieces)

    def check_turn_tokens(self, system_prompt: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]],
                          args: dict[str, Any], thought: str | None) -> bool:
        """
        Return whether the state's prompt plus our turn tokens equal the renderer's SFT rendering of
        the same conversation with that assistant turn.
        """
        from .human_traces import get_tool_call

        prompt = self.render_state(system_prompt, tools, messages)
        turn = (self.thought_tokens(thought) if thought is not None else []) + self.action_tokens(args)
        ours = get_text_tokens(self.append(prompt, turn))
        reply = {"role": "assistant", "content": get_thought_parts(thought, self.thought_style) if thought is not None else "",
                 "tool_calls": [get_tool_call(args, 999)]}
        model_input, _ = self.renderer.build_supervised_example(self.get_messages(system_prompt, tools, messages) + [reply],
                                                                effort=self.effort)
        return ours == get_text_tokens(model_input)

    # --------
    # Sampling
    # --------
    def _client(self) -> tinker.SamplingClient:
        if self.sampling_client is None:
            raise RuntimeError("No sampling client: call set_sampling_client first")
        return self.sampling_client

    def sample(self, model_input: tinker.ModelInput, num_samples: int = 1, max_tokens: int = 96,
               temperature: float = 1.0, stop: list[str] | list[int] | None = None) -> list[tuple[list[int], list[float]]]:
        """
        Sample completions; return each one's tokens and logprobs.
        """
        params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature,
                                       stop=stop if stop is not None else self.renderer.get_stop_sequences())
        response = self._client().sample(model_input, num_samples=num_samples, sampling_params=params).result(timeout=self.request_timeout)
        return [(list(s.tokens), [float(x) for x in (s.logprobs or [])]) for s in response.sequences]

    def sample_thoughts(self, model_input: tinker.ModelInput, num_samples: int, max_tokens: int = 96,
                        temperature: float = 1.0) -> list[tuple[str, list[int], list[float]]]:
        """
        Sample thoughts after a prompt that ends with `thought_prefill()`; return each thought's
        text, and the sampled tokens and logprobs (through "</thought>" when tagged, or the
        message's end, when it stopped there).
        """
        if self.thought_style == "tagged":
            stop: list[str] | list[int] = [THOUGHT_EOS]
        else:
            stop = [self.llm.end_message]
        out = []
        for tokens, logprobs in self.sample(model_input, num_samples, max_tokens, temperature, stop=stop):
            body = [t for t in tokens if t != self.llm.end_message]
            text = (self.thought_lead + self.decode(body).split(THOUGHT_EOS)[0]).strip()
            out.append((text or "(no thought)", tokens, logprobs))
        return out

    def compute_logprobs(self, model_inputs: list[tinker.ModelInput]) -> list[list[float | None]]:
        """
        Return each prompt's per-position logprobs (None for the first position), in parallel.
        """
        futures = [self._client().compute_logprobs(m) for m in model_inputs]
        return [list(f.result(timeout=self.request_timeout)) for f in futures]

    def score_targets(self, model_inputs: list[tinker.ModelInput], num_targets: list[int]) -> list[dict[str, Any]]:
        """
        Teacher-force each sequence and score its last `n` tokens: each token's logprob and whether it
        is the model's top-1 prediction.

        Returns:
            list[dict[str, Any]]: Per sequence: `logprobs`, `top1` (bool per token), `predicted` and
            `targets` (token ids), `nll` (mean
            negative logprob), `token_acc`, `exact` (every target token top-1).
        """
        params = tinker.SamplingParams(max_tokens=1, temperature=1.0)
        futures = [self._client().sample(m, num_samples=1, sampling_params=params, include_prompt_logprobs=True,
                                         topk_prompt_logprobs=1, prompt_logprobs_last_n=n)
                   for m, n in zip(model_inputs, num_targets)]
        out = []
        for model_input, n, future in zip(model_inputs, num_targets, futures):
            response = future.result(timeout=self.request_timeout)
            targets = get_text_tokens(model_input)[-n:]
            logprobs = [float(x) for x in response.prompt_logprobs[-n:]]
            predicted = [int(k[0][0]) if k else -1 for k in response.topk_prompt_logprobs[-n:]]
            top1 = [p == t for p, t in zip(predicted, targets)]
            out.append({"logprobs": logprobs, "top1": top1, "predicted": predicted, "targets": targets,
                        "nll": float(-np.mean(logprobs)),
                        "token_acc": float(np.mean(top1)), "exact": bool(all(top1))})
        return out

    def parse_parts(self, tokens: list[int]) -> list[dict[str, Any]]:
        """
        Return a sampled turn's content parts (thinking and text).
        """
        message, _ = self.renderer.parse_response(list(tokens))
        content = message.get("content", "")
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        return [p for p in content if isinstance(p, dict) and p.get("type") in ("thinking", "text")]

    def parse_turn(self, tokens: list[int]) -> tuple[str, dict[str, Any] | None]:
        """
        Return a sampled turn's text (thinking dropped) and its first `game_action` call's arguments.
        """
        message, _ = self.renderer.parse_response(list(tokens))
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        calls = message.get("tool_calls") or []
        args = None
        if calls:
            try:
                args = json.loads(calls[0].function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
        return str(content or "").strip(), args


def get_datum(model_input: tinker.ModelInput, num_trained: int, old_logprobs: list[float], advantage: float) -> tinker.Datum:
    """
    Return an importance-sampling datum that trains the last `num_trained` tokens with one advantage.

    Inputs are right-shifted and targets left-shifted (image positions get target 0); the trained
    tokens are the targets of the last `num_trained` positions.

    Args:
        model_input (tinker.ModelInput): The full sequence (prompt and the trained tokens).
        num_trained (int): Trained tokens at the end of the sequence.
        old_logprobs (list[float]): The sampler's logprobs of the trained tokens.
        advantage (float): The advantage (EM weight) of every trained token.
    """
    inputs, targets = create_rightshifted_model_input_and_leftshifted_targets(list(model_input.chunks))
    n = len(targets)
    logprobs = np.zeros(n, dtype=np.float32)
    advantages = np.zeros(n, dtype=np.float32)
    logprobs[n - num_trained:] = np.array(old_logprobs[-num_trained:], dtype=np.float32)
    advantages[n - num_trained:] = advantage
    return tinker.Datum(model_input=inputs, loss_fn_inputs={
        "target_tokens": tinker.TensorData(data=list(map(int, targets)), dtype="int64", shape=[n]),
        "logprobs": tinker.TensorData(data=logprobs.tolist(), dtype="float32", shape=[n]),
        "advantages": tinker.TensorData(data=advantages.tolist(), dtype="float32", shape=[n]),
    })
