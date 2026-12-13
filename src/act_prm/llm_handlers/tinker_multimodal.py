"""
Tinker LLM with prompts that hold images

`TinkerLLM` renders prompts as token lists. A prompt with images is a `tinker.ModelInput` of text and
image chunks instead (Inkling turns each image into a chunk of image tokens: 169 for a 512x512
frame), so this handler renders, samples, and scores `ModelInput`s:
- `render_input`: the system prompt, the declared tools, and the messages (whose content parts may
  hold images, as `{"type": "image", "image": "data:image/png;base64,..."}`), as a generation prompt
- `append`: a prompt with text tokens added at the end (e.g., an assistant turn to score or train)
- `sample_input`, `compute_input_logprobs`, `score_targets`: Tinker calls on `ModelInput`s
- `get_datum`: an importance-sampling datum that trains a sequence's last tokens

Example:
    >>> llm = TinkerMultimodalLLM(effort=0.3, tool_format="native", tools=tools)
    >>> llm.set_sampling_client(service_client.create_sampling_client(base_model=llm.model_name))
    >>> prompt = llm.render_input(system_prompt, tools, messages)
    >>> [(tokens, logprobs)] = llm.sample_input(prompt, num_samples=1, max_tokens=512)
"""

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import tinker
from tinker_cookbook.renderers import Message
from tinker_cookbook.supervised.common import create_rightshifted_model_input_and_leftshifted_targets

from .tinker import TinkerLLM

logger = logging.getLogger(__name__)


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


def get_datum(model_input: tinker.ModelInput, num_trained: int, old_logprobs: list[float], advantage: float) -> tinker.Datum:
    """
    Return an importance-sampling datum that trains the last `num_trained` tokens with one advantage.

    Inputs are right-shifted and targets left-shifted (image positions get target 0); the trained
    tokens are the targets of the last `num_trained` positions.

    Args:
        model_input (tinker.ModelInput): The full sequence (prompt and the trained tokens).
        num_trained (int): Trained tokens at the end of the sequence.
        old_logprobs (list[float]): The sampler's logprobs of the trained tokens.
        advantage (float): The advantage (e.g., an EM weight) of every trained token.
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


class TinkerMultimodalLLM(TinkerLLM):
    """
    A `TinkerLLM` whose prompts may hold images (`tinker.ModelInput`s).

    It keeps `TinkerLLM`'s tokenizer, renderer, special tokens and native tool-call encoding, and adds
    methods on `ModelInput`s. They have their own names (`sample_input`, not `sample`), as
    `TinkerLLM`'s methods take token lists.

    Each Tinker request is polled every `request_timeout` seconds and waited on for up to `max_wait`
    seconds; it is resubmitted up to `max_retries` times when it fails or exceeds `max_wait` (Tinker
    sampling can stall for long stretches, e.g., while a new sampler loads).
    """

    max_retries: int = 3
    max_wait: float = 1800.0

    # ---------
    # Rendering
    # ---------
    def get_messages(self, system_prompt: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> list[Message]:
        """
        Return the conversation with the system prompt and the tool declaration in front.
        """
        prefix = self.renderer.create_conversation_prefix_with_tools(get_tool_specs(tools), system_prompt=system_prompt)
        return [*prefix, *messages]

    def render_input(self, system_prompt: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> tinker.ModelInput:
        """
        Render a conversation as a generation prompt (text and image chunks), at the handler's effort.
        """
        return self.renderer.build_generation_prompt(self.get_messages(system_prompt, tools, messages), effort=self.effort)

    @staticmethod
    def append(model_input: tinker.ModelInput, tokens: list[int]) -> tinker.ModelInput:
        """
        Return a prompt with text tokens appended.
        """
        return tinker.ModelInput(chunks=[*model_input.chunks, tinker.types.EncodedTextChunk(tokens=list(tokens))])

    def decode_input(self, model_input: tinker.ModelInput) -> str:
        """
        Decode a prompt, with `<image: N tokens>` for each image chunk.
        """
        pieces = []
        for chunk in model_input.chunks:
            if isinstance(chunk, tinker.types.EncodedTextChunk):
                pieces.append(self.decode(list(chunk.tokens)))
            else:
                pieces.append(f"<image: {chunk.length} tokens>")
        return "".join(pieces)

    # --------------
    # Tinker calls
    # --------------
    def _client(self) -> tinker.SamplingClient:
        if self.sampling_client is None:
            raise RuntimeError("No sampling client: call set_sampling_client first")
        return self.sampling_client

    def _wait(self, future: Any) -> Any:
        """
        Wait for a request's result, up to `max_wait` seconds in `request_timeout` chunks. A slow
        request stays queued rather than being resubmitted (a fresh sampler can take many minutes to
        load), and a timeout is raised only after `max_wait`.
        """
        start = time.time()
        while True:
            try:
                return future.result(timeout=self.request_timeout)
            except TimeoutError:
                waited = time.time() - start
                if waited >= self.max_wait:
                    raise
                logger.warning("Tinker request still pending after %.0f s; waiting", waited)

    def _with_retries(self, submit: Callable[[], Any]) -> Any:
        """
        Submit a Tinker request and wait for its result (`_wait`); on a failure, resubmit it, up to
        `max_retries` times, then raise the last error.
        """
        for attempt in range(self.max_retries + 1):
            try:
                return self._wait(submit())
            except Exception as error:  # Timeouts after max_wait, dropped connections, server errors
                if attempt == self.max_retries:
                    raise
                logger.warning("Tinker request failed (%r); retry %d of %d", error, attempt + 1, self.max_retries)
                time.sleep(min(60, 5 * 2 ** attempt))

    def warm_up(self) -> float:
        """
        Send one tiny sampling request and wait for it (with retries), so a freshly saved sampler is
        loaded before the real requests arrive. Return the seconds it took.
        """
        start = time.time()
        params = tinker.SamplingParams(max_tokens=1, temperature=1.0)
        prompt = tinker.ModelInput.from_ints(self.encode("Hello"))
        self._with_retries(lambda: self._client().sample(prompt, num_samples=1, sampling_params=params))
        return time.time() - start

    def sample_input(self, model_input: tinker.ModelInput, num_samples: int = 1, max_tokens: int = 96,
                     temperature: float = 1.0, stop: list[str] | list[int] | None = None) -> list[tuple[list[int], list[float]]]:
        """
        Sample completions of a prompt; return each one's tokens and logprobs. By default, sampling
        stops at the end of the turn (the renderer's stop sequences).
        """
        params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature,
                                       stop=stop if stop is not None else self.renderer.get_stop_sequences())
        response = self._with_retries(lambda: self._client().sample(model_input, num_samples=num_samples, sampling_params=params))
        return [(list(s.tokens), [float(x) for x in (s.logprobs or [])]) for s in response.sequences]

    def compute_input_logprobs(self, model_inputs: list[tinker.ModelInput]) -> list[list[float | None]]:
        """
        Return each sequence's per-position logprobs (None for the first position), in parallel.
        """
        futures = [self._client().compute_logprobs(m) for m in model_inputs]
        out = []
        for model_input, future in zip(model_inputs, futures):
            try:
                out.append(list(self._wait(future)))
            except Exception:  # Resubmit this one request, with retries
                out.append(list(self._with_retries(lambda m=model_input: self._client().compute_logprobs(m))))
        return out

    def score_targets(self, model_inputs: list[tinker.ModelInput], num_targets: list[int]) -> list[dict[str, Any]]:
        """
        Teacher-force each sequence and score its last `n` tokens: each token's logprob and whether it
        is the model's top-1 prediction.

        Returns:
            list[dict[str, Any]]: Per sequence: `logprobs`, `top1` (bool per token), `predicted` and
            `targets` (token ids), `nll` (mean negative logprob), `token_acc`, `exact` (every target
            token top-1).
        """
        params = tinker.SamplingParams(max_tokens=1, temperature=1.0)
        futures = [self._client().sample(m, num_samples=1, sampling_params=params, include_prompt_logprobs=True,
                                         topk_prompt_logprobs=1, prompt_logprobs_last_n=n)
                   for m, n in zip(model_inputs, num_targets)]
        out = []
        for model_input, n, future in zip(model_inputs, num_targets, futures):
            try:
                response = self._wait(future)
            except Exception:  # Resubmit this one request, with retries
                response = self._with_retries(lambda m=model_input, k=n: self._client().sample(
                    m, num_samples=1, sampling_params=params, include_prompt_logprobs=True, topk_prompt_logprobs=1,
                    prompt_logprobs_last_n=k))
            targets = get_text_tokens(model_input)[-n:]
            logprobs = [float(x) for x in response.prompt_logprobs[-n:]]
            predicted = [int(k[0][0]) if k else -1 for k in response.topk_prompt_logprobs[-n:]]
            top1 = [p == t for p, t in zip(predicted, targets)]
            out.append({"logprobs": logprobs, "top1": top1, "predicted": predicted, "targets": targets,
                        "nll": float(-np.mean(logprobs)), "token_acc": float(np.mean(top1)), "exact": bool(all(top1))})
        return out

    # -------
    # Parsing
    # -------
    def parse_parts(self, tokens: list[int]) -> list[dict[str, Any]]:
        """
        Return a sampled turn's content parts (thinking and text).
        """
        message, _ = self.renderer.parse_response(list(tokens))
        content = message.get("content", "")
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        return [p for p in content if isinstance(p, dict) and p.get("type") in ("thinking", "text")]

    def parse_tool_call(self, tokens: list[int]) -> tuple[str, dict[str, Any] | None]:
        """
        Return a sampled turn's text (thinking dropped) and its first tool call's arguments (None if
        it made no call, or the arguments are not JSON).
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
