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

Example:
    >>> llm = TinkerLLM("thinkingmachines/Inkling-2-Mini:peft:65536:free")
    >>> llm.set_sampling_client(service_client.create_sampling_client(base_model=llm.model_name))
    >>> prompt = llm.render_prompt(messages, prefill="ACTION\\n\\n<thought>\\n")
    >>> samples = llm.sample_tokens(prompt, num_samples=4, max_tokens=96, stop=["</thought>"])
"""

from typing import Any

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.model_info import get_recommended_renderer_name
from tinker_cookbook.renderers import Message
from tinker_cookbook.tokenizer_utils import get_tokenizer

from .base import LLM

# The special tokens that open and close an assistant turn in Inkling's `tml_v0` renderer
ASSISTANT_HEADER = ("message_model", "content_text")
THINKING_HEADER = ("message_model", "content_thinking")
ASSISTANT_END = ("end_message", "content_model_end_sampling")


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
    """

    def __init__(
        self,
        model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        renderer_name: str | None = None,
        effort: float | None = None,
        max_context_length: int | None = None,
        request_timeout: float = 1800.0,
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
            **kwargs: Arguments for `LLM`.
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
        tokens = self.render_prompt(messages, prefill="")
        counts = []
        for part in parts:
            part_tokens = self.encode(part)
            tokens += part_tokens
            counts.append(len(part_tokens))
        tokens += self.assistant_end
        counts[-1] += len(self.assistant_end)
        return tokens, counts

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
