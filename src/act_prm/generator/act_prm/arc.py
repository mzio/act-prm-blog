"""
Act-PRM on human ARC-AGI-3 traces with Inkling on Tinker

The human playthroughs are action-only logs (`environments/arc_agi3/human_traces.py` replays them
into level traces). This module infers the thoughts behind their actions and trains on them:
- `ArcActPrmLLM`: the model's turn formats on top of `TinkerMultimodalLLM` (prompts with images)
- the E-step and its training datums (`e_step_trace`), and the behavioral-cloning datums
  (`sft_trace`)
- the teacher-forced eval (`eval_trace`)
- rollouts that play the games (`play_level`, `play_game`)

**Turn formats.** An Inkling turn is a run of model messages: optional thinking, optional text, then
the tool call. A thought takes one of three forms (`thought_style`):
- "tagged": `<|message_model|><|content_text|><thought>\\n{z}\\n</thought><|end_message|>`
- "commentary": `<|message_model|><|content_text|>{z}<|end_message|>` (narration before the call)
- "thinking": `<|message_model|><|content_thinking|>{z}<|end_message|>` (the native chain of thought;
  the renderer keeps past turns' thinking in the prompt when the messages carry it)
An action is Inkling's native tool call, which ends the turn (`action_format`):
- "tools" (`ArcAgi3SimpleEnv`): each game action is its own tool, e.g.,
  `<|message_model|>ACTION6<|content_invoke_tool_json|>{"name":"ACTION6","args":{"x":31,"y":60}}<|end_message|><|content_model_end_sampling|>`
- "game_action" (the stored traces of `ArcAgi3Env`): one tool for every action,
  `<|message_model|>game_action<|content_invoke_tool_json|>{"name":"game_action","args":{"action":"ACTION6","x":31,"y":60}}...`
We keep an action as {"action": "ACTION6", "x": 31, "y": 60} in both, and convert at the edges.
`check_turn_tokens` compares our turns with the renderer's own SFT rendering.

**The E-step.** For each human action `a_t`, with state `s_t` (the v10 context before it):
1. Thoughts: sample `group_size` thoughts from the action-first ("reflect") prompt: the state, then a
   user turn that names the human's next action and asks for the thought behind it, with the
   assistant turn opened at the thought's message (`thought_prefill`)
2. Reward: r(z) = p(a_t | s_t, z) - 0.15 * min(1, |z| / max_thought_tokens), with p the mean
   action-token probability (length-normalized)
3. EM weights: max(r, 0), normalized over the group; the best thought is committed: later states show
   it before its action (`thoughts_in_context`)
4. Datums (`train_targets: both`): A = (thought + action | s_t), B = (thought | action-first prompt),
   both with the thought's EM weight as the advantage (importance sampling, ratio 1 at the start)
The behavioral-cloning baseline (F) trains (a_t | s_t) with advantage 1: next-action SFT.

**The eval** teacher-forces held-out human traces and scores the action tokens, in two contexts:
- `no_thought`: (a_t | s_t)
- `thought_ctx`: (a_t | s_t, z_t), with z_t sampled by the checkpoint from s_t, and past turns
  showing the checkpoint's own earlier thoughts; the thoughts are not trained on
For each, the mean negative logprob per action token (`nll`), the share of action tokens that are
the top-1 prediction (`token_acc`), and the share of actions predicted exactly (`exact`); and the same
over the tokens that choose the action only (`arg_nll`, `arg_acc`, `arg_exact`, `choice_positions`: the
tool's name in the call's header, with "tools", and the JSON after `"args":`). The full call
also scores the format: with no thought, the base model expects to think before acting (effort 0.3),
so a tool call right after `<|message_model|>` costs it ~19 nats on one token. The argument metrics
compare the choice of action alone.

**Rollouts** play each level once in the v10 env and context, levels in order until one fails.

Example:
    >>> llm = ArcActPrmLLM(thought_style="commentary")
    >>> llm.set_sampling_client(service_client.create_sampling_client(base_model=llm.model_name))
    >>> records = e_step_trace(llm, trace, group_size=4)
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import tinker

from ...environments.arc_agi3.env_simple import ArcAgi3SimpleEnv
from ...environments.arc_agi3.prompts import ACTION_NOTE, ACTION_NOTE_TOOLS
from ...environments.act_prm.env_base_env import THINKING_LEAD, THOUGHT_BOS, THOUGHT_EOS, THOUGHT_STYLES, get_thought_parts
from ...environments.arc_agi3.human_traces import V10_EFFORT, V10_KEEP_IMAGES, HumanTrace, get_state_messages
from ...environments.arc_agi3.tools import ACTION_TOOL_DESCRIPTIONS, from_tool_call, to_tool_call
from ...llm_handlers.tinker_multimodal import TinkerMultimodalLLM, get_datum, get_text_tokens
from ...llm_handlers.types import ActionFromLLM


# ----------------------------------
# The policy's context from a state
# ----------------------------------
# As in act-prm-tinker's and critic-actor-rl's generators (`_get_messages_from_state`): a state holds
# the episode so far in the env's message format (`prior_messages` + `model_response` +
# `new_messages`; an observation carries its frames as "images", base64 PNGs), and we turn it into
# chat messages for the renderer. Old observations keep their text; only the newest `keep_images`
# keep their images, and replies drop their thinking unless `keep_thinking`.
# Keep this in history in place of a reply cut off at the token limit: thousands of tokens of
# half-thoughts would otherwise stay in every later prompt
TRUNCATED_REPLY = "[My reply hit the token limit before I chose an action. I should think more briefly.]"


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
                "tool_call_id": str(message["call_id"]), "name": message.get("name") or tool_name}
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
        tool_name (str): The tool name for results that do not name theirs.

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


class ArcActPrmLLM(TinkerMultimodalLLM):
    """
    Inkling with the v10 framing (effort 0.3, actions as native tool calls), and the turn formats of
    Act-PRM on ARC: a thought message, then the action's tool call.

    Attributes:
        thought_style (str): How a thought appears in the turn: "tagged", "commentary" or "thinking".
        thought_lead (str): The words that open every sampled thought (`THINKING_LEAD` for "thinking",
            none otherwise); they are part of the thought.
        action_note (bool): Whether every prompt's system prompt ends with the action note (first-person
            commentary that says what the next action does and why, without tool names:
            `ACTION_NOTE_TOOLS` with "tools", `ACTION_NOTE` with "game_action"), and the reflect
            request asks for the same.
        action_format (str): "tools" (each game action is its own tool) or "game_action" (one tool
            for every action, as in the stored traces).
    """

    def __init__(self, model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free", effort: float = V10_EFFORT,
                 request_timeout: float = 600.0, thought_style: str = "tagged", action_note: bool = False,
                 action_format: str = "tools") -> None:
        if thought_style not in THOUGHT_STYLES:
            raise ValueError(f"thought_style must be one of {THOUGHT_STYLES}, got {thought_style!r}")
        if action_format not in ("tools", "game_action"):
            raise ValueError(f"action_format must be 'tools' or 'game_action', got {action_format!r}")
        super().__init__(model=model, effort=effort, request_timeout=request_timeout, tool_format="native",
                         tools=[{"name": name, "parameters": {}} for name in [*ACTION_TOOL_DESCRIPTIONS, "game_action"]])
        self.action_format = action_format
        self.thought_style = thought_style
        self.thought_lead = THINKING_LEAD if thought_style == "thinking" else ""
        self.action_note = action_note

    def get_messages(self, system_prompt: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> list[Any]:
        """
        Return the conversation with the system prompt (plus the action note, when on: the one for
        our action format) and the tool declaration in front.
        """
        note = (ACTION_NOTE_TOOLS if self.action_format == "tools" else ACTION_NOTE) if self.action_note else ""
        return super().get_messages(system_prompt + note, tools, messages)

    # ------------
    # Turn formats
    # ------------
    def thought_header(self) -> list[int]:
        """
        Return the header of a thought's message: a thinking message, or a text one.
        """
        return list(self.thinking_header if self.thought_style == "thinking" else self.assistant_header)

    def thought_tokens(self, thought: str) -> list[int]:
        """
        Return a thought as its message (the start of the assistant turn), in the thought style.
        """
        text = f"{THOUGHT_BOS}\n{thought}\n{THOUGHT_EOS}" if self.thought_style == "tagged" else thought
        return self.thought_header() + self.encode(text) + [self.end_message]

    def thought_prefill(self) -> list[int]:
        """
        Return the tokens that open a thought: its message header, then "<thought>\\n" when tagged, or
        the thought's lead.
        """
        opening = f"{THOUGHT_BOS}\n" if self.thought_style == "tagged" else self.thought_lead
        return self.thought_header() + (self.encode(opening) if opening else [])

    def to_call(self, action: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """
        Return an action ({"action": "ACTION6", "x": 31, "y": 60}) as a tool call (name, arguments), in
        the action format.
        """
        return to_tool_call(action) if self.action_format == "tools" else ("game_action", dict(action))

    def tool_call(self, action: dict[str, Any], call_id: str) -> Any:
        """
        Return an action as an assistant message's tool call (the renderer's `ToolCall`).
        """
        from tinker_cookbook.renderers import ToolCall

        name, arguments = self.to_call(action)
        return ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)), id=call_id)

    def action_tokens(self, action: dict[str, Any]) -> list[int]:
        """
        Return an action as a native tool-call message that ends the turn.
        """
        return self.encode_native_tool_call(*self.to_call(action))

    def choice_positions(self, action: list[int]) -> list[int]:
        """
        Return the positions, within an action's tokens, of the tokens that choose the action: the
        tool's name in the call's header (with "tools"), and the arguments (the JSON object after
        `"args":`). We leave out the format: the header's opening, the JSON's fixed keys, the name's
        copy inside the JSON (set by the header), and the closing tokens.
        """
        start = next(k for k in range(len(action) + 1) if self.decode(action[:k]).endswith('"args":'))
        end = len(action) - len(self.assistant_end) - 1  # Drop the closing "}" and the turn's end
        name = list(range(1, action.index(self.tool_call_header))) if self.action_format == "tools" else []
        return name + list(range(start, end))

    def parse_action(self, tokens: list[int]) -> tuple[str, dict[str, Any] | None]:
        """
        Return a sampled turn's text (thinking dropped) and its first tool call as an action (None if
        it made no call, or the arguments are not JSON).
        """
        message, _ = self.renderer.parse_response(list(tokens))
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        calls, action = message.get("tool_calls") or [], None
        if calls:
            try:
                arguments = json.loads(calls[0].function.arguments or "{}")
                action = from_tool_call(calls[0].function.name, arguments) if self.action_format == "tools" else arguments
            except json.JSONDecodeError:
                action = None
        return str(content or "").strip(), action

    def check_turn_tokens(self, system_prompt: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]],
                          args: dict[str, Any], thought: str | None) -> bool:
        """
        Return whether the state's prompt plus our turn tokens equal the renderer's SFT rendering of
        the same conversation with that assistant turn.
        """
        prompt = self.render_input(system_prompt, tools, messages)
        turn = (self.thought_tokens(thought) if thought is not None else []) + self.action_tokens(args)
        ours = get_text_tokens(self.append(prompt, turn))
        reply = {"role": "assistant", "content": get_thought_parts(thought, self.thought_style) if thought is not None else "",
                 "tool_calls": [self.tool_call(args, "call_999")]}
        model_input, _ = self.renderer.build_supervised_example(self.get_messages(system_prompt, tools, messages) + [reply],
                                                                effort=self.effort)
        return ours == get_text_tokens(model_input)

    def sample_thoughts(self, model_input: tinker.ModelInput, num_samples: int, max_tokens: int = 96,
                        temperature: float = 1.0) -> list[tuple[str, list[int], list[float]]]:
        """
        Sample thoughts after a prompt that ends with `thought_prefill()`; return each thought's
        text, and the sampled tokens and logprobs (through "</thought>" when tagged, or the
        message's end, when it stopped there).
        """
        stop: list[str] | list[int] = [THOUGHT_EOS] if self.thought_style == "tagged" else [self.end_message]
        out = []
        for tokens, logprobs in self.sample_input(model_input, num_samples, max_tokens, temperature, stop=stop):
            body = [t for t in tokens if t != self.end_message]
            text = (self.thought_lead + self.decode(body).split(THOUGHT_EOS)[0]).strip()
            out.append((text or "(no thought)", tokens, logprobs))
        return out


# ------
# E-step
# ------
MAX_THOUGHT_TOKENS = 96
LENGTH_PENALTY = 0.15

# The action-first ("reflect") request, after the state. Older frames are hidden (only the two
# newest observations keep images), so a thought is the record of what the frames showed
REFLECT_REQUEST = (
    "The player's next action was:\n{action}\n\n"
    "Write the thought that led to this action, as the player would think it before acting. Older "
    "frames are hidden from the player, so thoughts are their only record of them. In one to three "
    "short sentences: first note what the latest frame showed that matters (what changed after the "
    "last action, or that nothing did), then why this action is the next step. Refer to cells by "
    "(x, y) and colors by what you see."
)
# The reflect request with `action_note`: first-person commentary, written before the action, that
# says in plain words what the action does and why, without its tool name (a thought that only echoes
# "I'll call ACTION4" carries no reasoning)
REFLECT_REQUEST_NOTE = (
    "The action you are about to take next is:\n{action}\n\n"
    "It has not happened yet. Write the commentary you write right before taking it, in the first "
    "person (\"I\"). Older frames are hidden from you, so your commentary is your only record of them. "
    "In one to three short sentences: first note what the latest frame shows that matters (what your "
    "previous action changed, or that nothing changed), then what you want to achieve next and why. "
    "Say what you will do in plain words (e.g., move the marker down, or try the gray cell), not by "
    "tool names (e.g., ACTION1, ACTION6)."
)


def format_action(args: dict[str, Any], action_format: str = "tools") -> str:
    """
    Return an action as a call, for the reflect request: "ACTION6(x=31, y=60)" or "ACTION1()" with
    "tools", 'game_action({"action": "ACTION6", ...})' with "game_action".
    """
    if action_format == "game_action":
        return f"game_action({json.dumps(args)})"
    name, arguments = to_tool_call(args)
    return f"{name}({', '.join(f'{k}={v}' for k, v in arguments.items())})"


# The directions of the arrow-key actions (ACTION1-4), as words a thought would use
DIRECTION_WORDS = {"ACTION1": r"up|upward|upwards", "ACTION2": r"down|downward|downwards",
                   "ACTION3": r"left|leftward|leftwards", "ACTION4": r"right|rightward|rightwards"}


def names_action(thought: str, args: dict[str, Any]) -> bool:
    """
    Return whether a thought names an action: its (x, y) for a click; its name, or its direction for
    an arrow key, otherwise.
    """
    if "x" in args and "y" in args:
        return bool(re.search(rf"\b{args['x']}\s*,\s*{args['y']}\b", thought))
    name = args.get("action", "")
    words = DIRECTION_WORDS.get(name)
    return name in thought or bool(words and re.search(rf"\b({words})\b", thought, re.IGNORECASE))


def uses_schema_names(thought: str) -> bool:
    """
    Return whether a thought names an action by its schema name (e.g., ACTION1, RESET).
    """
    return bool(re.search(r"\b(ACTION[1-7]|RESET)\b", thought))


def em_weights(rewards: list[float]) -> np.ndarray:
    """
    Return the EM weights: rewards clamped at 0 and normalized over the group (uniform if all are 0).
    """
    clamped = np.maximum(np.array(rewards, dtype=np.float64), 0.0)
    return clamped / clamped.sum() if clamped.sum() > 0 else np.full(len(rewards), 1.0 / len(rewards))


# How the E-step weighs a group's thoughts (`e_step_action(weighting=...)`):
# - "penalty": the per-token mean action probability, minus the length penalty, clamped and normalized
#   (`em_weights`). The mean over the action's ~20-30 tokens, most of them the tool call's fixed format,
#   is about p(choice)^(1/n), so it sits near 1 and the weights near uniform
# - "joint": p(a | s, z), the product over the action's tokens, normalized
# - "importance": the posterior p(z | s, a) ∝ p(z | s) p(a | s, z), sampled from the reflect prompt
#   q(z | s, a), so w ∝ p(z | s) p(a | s, z) / q(z | s, a), normalized (self-normalized importance
#   sampling). p(z | s) is the policy's logprob of the thought given the state (datum A's thought
#   tokens); q is the sampling logprob. `iw_temperature` divides log w (1: the exact weights)
WEIGHTINGS = ("penalty", "joint", "importance")


def normalize_log_weights(log_weights: list[float]) -> np.ndarray:
    """
    Return softmax(log_weights): weights in log space, normalized over the group.
    """
    log_w = np.array(log_weights, dtype=np.float64)
    w = np.exp(log_w - log_w.max())
    return w / w.sum()


@dataclass
class StepRecord:
    """
    One human action's E-step: its thoughts, rewards, weights, and datums.
    """

    t: int
    action: dict[str, Any]
    thoughts: list[str]
    likelihoods: list[float]
    rewards: list[float]
    weights: list[float]
    best: int
    no_thought_likelihood: float | None = None
    level: int | None = None  # the level (0-indexed), for a demonstration that spans several
    log_p_action: list[float] = field(default_factory=list)  # log p(a | s, z): the action's summed logprobs
    log_p_thought: list[float] = field(default_factory=list)  # log p(z | s): the thought's, under the policy
    log_q_thought: list[float] = field(default_factory=list)  # log q(z | s, a): the thought's sampling logprobs
    datums: list[tinker.Datum] = field(default_factory=list, repr=False)
    datum_kinds: list[str] = field(default_factory=list)


def get_reflect_prompt(llm: ArcActPrmLLM, trace: HumanTrace, t: int, committed: list[str]) -> tinker.ModelInput:
    """
    Return the action-first prompt for action t: the state (with committed thoughts), the reflect
    request, and an open thought.
    """
    messages = get_state_messages(trace, t, thoughts=committed, thought_style=llm.thought_style)
    return get_reflect_prompt_from_messages(llm, trace.system_prompt, trace.tools, messages, trace.actions[t])


def get_reflect_prompt_from_messages(llm: ArcActPrmLLM, system_prompt: str, tools: list[dict[str, Any]],
                                     messages: list[dict[str, Any]], args: dict[str, Any]) -> tinker.ModelInput:
    """
    Return the action-first prompt for an action after a state's messages: the reflect request, then
    an open thought.
    """
    request = REFLECT_REQUEST_NOTE if llm.action_note else REFLECT_REQUEST
    messages = [*messages, {"role": "user", "content": request.format(action=format_action(args, llm.action_format))}]
    prompt = llm.render_input(system_prompt, tools, messages)
    return llm.append(prompt, llm.thought_prefill())


def score_actions(llm: ArcActPrmLLM, prompt: tinker.ModelInput, turns: list[list[int]],
                  num_action_tokens: int) -> tuple[list[float], list[list[float]]]:
    """
    Score each turn after a prompt: the mean action-token probability, and the logprobs of the whole
    turn (the old logprobs for training).
    """
    sequences = [llm.append(prompt, turn) for turn in turns]
    logprobs = llm.compute_input_logprobs(sequences)
    likelihoods, turn_logprobs = [], []
    for lps, turn in zip(logprobs, turns):
        tail = [float(x) for x in lps[-len(turn):]]
        turn_logprobs.append(tail)
        likelihoods.append(float(np.exp(np.mean(tail[-num_action_tokens:]))))
    return likelihoods, turn_logprobs


def e_step_action(llm: ArcActPrmLLM, system_prompt: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]],
                  args: dict[str, Any], t: int, group_size: int = 4, train_targets: str = "both",
                  temperature: float = 1.0, max_thought_tokens: int = MAX_THOUGHT_TOKENS,
                  weighting: str = "penalty", iw_temperature: float = 1.0) -> StepRecord:
    """
    Run the E-step for one demonstrated action after a state's messages: sample thoughts from the
    action-first prompt, score p(action | state, thought), and build the datums, weighted per
    `weighting` (see `WEIGHTINGS`).
    """
    reflect = get_reflect_prompt_from_messages(llm, system_prompt, tools, messages, args)
    samples = llm.sample_thoughts(reflect, group_size, max_thought_tokens, temperature)
    thoughts = [text for text, _, _ in samples]
    state = llm.render_input(system_prompt, tools, messages)
    action = llm.action_tokens(args)
    turns = [llm.thought_tokens(z) + action for z in thoughts]
    likelihoods, turn_logprobs = score_actions(llm, state, turns, len(action))
    lengths = [len(tokens) for _, tokens, _ in samples]
    num_header = len(llm.thought_header())
    log_p_action = [float(np.sum(lps[-len(action):])) for lps in turn_logprobs]
    log_p_thought = [float(np.sum(lps[num_header:-len(action)])) for lps in turn_logprobs]  # Past the shared header
    log_q_thought = [float(np.sum(lps)) for _, _, lps in samples]
    if weighting == "penalty":
        rewards = [lik - LENGTH_PENALTY * min(1.0, n / max_thought_tokens) for lik, n in zip(likelihoods, lengths)]
        weights = em_weights(rewards)
    elif weighting == "joint":
        rewards = log_p_action
        weights = normalize_log_weights(rewards)
    elif weighting == "importance":
        rewards = [p_z + p_a - q_z for p_z, p_a, q_z in zip(log_p_thought, log_p_action, log_q_thought)]
        weights = normalize_log_weights([r / iw_temperature for r in rewards])
    else:
        raise ValueError(f"Unknown weighting {weighting!r}: expected one of {WEIGHTINGS}")
    record = StepRecord(t=t, action=args, thoughts=thoughts, likelihoods=likelihoods, rewards=rewards,
                        weights=weights.tolist(), best=int(np.argmax(weights)), log_p_action=log_p_action,
                        log_p_thought=log_p_thought, log_q_thought=log_q_thought)
    for z_turn, lps, w in zip(turns, turn_logprobs, weights):
        record.datums.append(get_datum(llm.append(state, z_turn), len(z_turn), lps, float(w)))
        record.datum_kinds.append("A: thought + action | state")
    if train_targets == "both":
        for (_, tokens, lps), w in zip(samples, weights):
            record.datums.append(get_datum(llm.append(reflect, tokens), len(tokens), lps, float(w)))
            record.datum_kinds.append("B: thought | action-first prompt")
    return record


def e_step_trace(llm: ArcActPrmLLM, trace: HumanTrace, group_size: int = 4, thoughts_in_context: bool = True,
                 train_targets: str = "both", temperature: float = 1.0,
                 max_thought_tokens: int = MAX_THOUGHT_TOKENS) -> list[StepRecord]:
    """
    Run the E-step over a stored trace, action by action (each state shows the thoughts committed so
    far: each action's best thought).
    """
    records, committed = [], []
    for t, args in enumerate(trace.actions):
        messages = get_state_messages(trace, t, thoughts=committed if thoughts_in_context else None,
                                      thought_style=llm.thought_style)
        record = e_step_action(llm, trace.system_prompt, trace.tools, messages, args, t, group_size, train_targets,
                               temperature, max_thought_tokens)
        committed.append(record.thoughts[record.best])
        records.append(record)
    return records


def e_step_env(llm: ArcActPrmLLM, env: Any, sample_id: int, group_size: int = 4, train_targets: str = "both",
               temperature: float = 1.0, max_thought_tokens: int = MAX_THOUGHT_TOKENS, weighting: str = "penalty",
               iw_temperature: float = 1.0) -> list[StepRecord]:
    """
    Run the E-step over a demonstration in an Act-PRM environment (`AsyncActPrmEnvWithBaseEnv`), e.g.,
    a human playthrough, level by level: play each demonstrated action with its best thought before
    it, so the level's later states show it. Each level starts with a fresh context.
    """
    state, records = env.reset(sample_id=sample_id), []
    while state.action_target is not None:
        messages = get_messages_from_state(state, keep_images=env.keep_images, keep_thinking=env.thought_style == "thinking")
        record = e_step_action(llm, state.system_prompt, state.tools, messages, state.action_target,
                               state.action_step_id, group_size, train_targets, temperature, max_thought_tokens,
                               weighting, iw_temperature)
        record.level = state.episode_index
        records.append(record)
        result = env.step(current_state=state, thought=record.thoughts[record.best],
                          reward=record.likelihoods[record.best])
        state = result.state
        if result.done:
            break
    return records


def sft_trace(llm: ArcActPrmLLM, trace: HumanTrace) -> list[StepRecord]:
    """
    The actions-only baseline: one (action | state) datum per human action, advantage 1.
    """
    states = [llm.render_input(trace.system_prompt, trace.tools, get_state_messages(trace, t)) for t in range(len(trace.actions))]
    actions = [llm.action_tokens(args) for args in trace.actions]
    logprobs = llm.compute_input_logprobs([llm.append(s, a) for s, a in zip(states, actions)])
    records = []
    for t, (state, action, lps) in enumerate(zip(states, actions, logprobs)):
        tail = [float(x) for x in lps[-len(action):]]
        record = StepRecord(t=t, action=trace.actions[t], thoughts=[], likelihoods=[], rewards=[], weights=[], best=-1,
                            no_thought_likelihood=float(np.exp(np.mean(tail))))
        record.datums.append(get_datum(llm.append(state, action), len(action), tail, 1.0))
        record.datum_kinds.append("F: action | state")
        records.append(record)
    return records


def sft_env(llm: ArcActPrmLLM, env: Any, sample_id: int) -> list[StepRecord]:
    """
    The actions-only baseline over a demonstration in an Act-PRM environment: one (action | state)
    datum per demonstrated action, advantage 1, with no thoughts in context.
    """
    state, steps = env.reset(sample_id=sample_id), []
    while state.action_target is not None:
        messages = get_messages_from_state(state, keep_images=env.keep_images)
        steps.append((state.action_step_id, state.episode_index, state.action_target,
                      llm.render_input(state.system_prompt, state.tools, messages)))
        result = env.step(current_state=state, thought="")
        state = result.state
        if result.done:
            break
    actions = [llm.action_tokens(action) for _, _, action, _ in steps]
    logprobs = llm.compute_input_logprobs([llm.append(prompt, a) for (_, _, _, prompt), a in zip(steps, actions)])
    records = []
    for (t, level, action, prompt), tokens, lps in zip(steps, actions, logprobs):
        tail = [float(x) for x in lps[-len(tokens):]]
        record = StepRecord(t=t, action=action, thoughts=[], likelihoods=[], rewards=[], weights=[], best=-1,
                            no_thought_likelihood=float(np.exp(np.mean(tail))), level=level)
        record.datums.append(get_datum(llm.append(prompt, tokens), len(tokens), tail, 1.0))
        record.datum_kinds.append("F: action | state")
        records.append(record)
    return records


# -------------------
# Teacher-forced eval
# -------------------
def eval_trace(llm: ArcActPrmLLM, trace: HumanTrace, max_steps: int | None = None, temperature: float = 1.0,
               thoughts_in_context: bool = True, max_thought_tokens: int = MAX_THOUGHT_TOKENS) -> list[dict[str, Any]]:
    """
    Score each human action of a trace with no thought, and after a thought the checkpoint samples
    from the state (not trained on).

    Returns:
        list[dict[str, Any]]: Per action: `no_thought` and `thought` scores (`nll`, `token_acc`,
        `exact`), and the sampled thought.
    """
    rows, own = [], []
    steps = range(len(trace.actions) if max_steps is None else min(max_steps, len(trace.actions)))
    for t in steps:
        action = llm.action_tokens(trace.actions[t])
        bare = llm.render_input(trace.system_prompt, trace.tools, get_state_messages(trace, t))
        with_own = llm.render_input(trace.system_prompt, trace.tools,
                                       get_state_messages(trace, t, thoughts=own if thoughts_in_context else None, thought_style=llm.thought_style))
        thought = llm.sample_thoughts(llm.append(with_own, llm.thought_prefill()), 1, max_thought_tokens, temperature)[0][0]
        own.append(thought)
        no_thought, with_thought = llm.score_targets(
            [llm.append(bare, action), llm.append(with_own, llm.thought_tokens(thought) + action)],
            [len(action), len(action)])
        positions = llm.choice_positions(action)
        rows.append({"t": t, "action": trace.actions[t], "thought": thought,
                     "no_thought": get_scores(no_thought, positions),
                     "thought_ctx": get_scores(with_thought, positions)})
    return rows


def strip_thoughts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Return a context with every assistant turn's thought removed (each keeps only its tool call).
    """
    return [{**m, "content": []} if m["role"] == "assistant" else m for m in messages]


EVAL_TURN_TOKENS = 2048  # A free turn's budget: thinking, commentary, and the tool call (as in rollouts)


def split_free_turn(llm: ArcActPrmLLM, tokens: list[int]) -> tuple[list[int], str]:
    """
    Split a turn sampled from the standard generation prompt into what came before its tool call (its
    thinking and commentary messages, as sampled) and its pattern: which of thinking, commentary, and a
    tool call it holds, e.g. "think+comment+call", or "no_call" (it ended, or was cut off, first).
    """
    _, action = llm.parse_action(tokens)
    # Read the messages' kinds from their headers: the parser returns a cut-off turn as raw text
    pairs = set(zip(tokens, tokens[1:]))
    kinds = [name for name, header in (("think", llm.thinking_header), ("comment", llm.assistant_header)) if tuple(header) in pairs]
    if action is not None and llm.tool_call_header in tokens:  # The call's message opens at its header's `<|message_model|>`
        head = max((k for k in range(tokens.index(llm.tool_call_header)) if tokens[k] == llm.assistant_header[0]), default=0)
        return list(tokens[:head]), "+".join([*kinds, "call"])
    body = list(tokens[:-1] if tokens and tokens[-1] == llm.assistant_end[-1] else tokens)  # No call: drop the turn's end
    if body and body[-1] != llm.end_message:  # Cut off mid-message: close it, so the action can follow
        body.append(llm.end_message)
    return body, "+".join([*kinds, "no_call"])


def eval_env(llm: ArcActPrmLLM, env: Any, sample_id: int, max_actions: int | None = None, temperature: float = 1.0,
             max_tokens: int = EVAL_TURN_TOKENS) -> list[dict[str, Any]]:
    """
    Score each demonstrated action of a demonstration in an Act-PRM environment with no thought, and
    after the turn the checkpoint writes freely (not trained on): we sample a turn from the standard
    generation prompt, keep what it wrote before its tool call (thinking and commentary, if any), and
    score the human's action after that. A turn that goes straight to a call scores the action after
    nothing. We walk the demonstration once with the checkpoint's own commentary in context (thinking
    too, for the "thinking" style); the no-thought context is the same history with it removed.

    Returns:
        list[dict[str, Any]]: Per action (up to `max_actions`): its level, `no_thought` and `free_ctx`
        scores, the turn's pattern ("think+comment+call", ...), its commentary and thinking, and the
        action it called (`own_action`, `own_exact`: whether it equals the human's).
    """
    state, rows = env.reset(sample_id=sample_id), []
    keep_thinking = env.thought_style == "thinking"
    while state.action_target is not None and (max_actions is None or len(rows) < max_actions):
        messages = get_messages_from_state(state, keep_images=env.keep_images, keep_thinking=keep_thinking)
        action = llm.action_tokens(state.action_target)
        bare = llm.render_input(state.system_prompt, state.tools, strip_thoughts(messages))
        with_own = llm.render_input(state.system_prompt, state.tools, messages)
        tokens, _ = llm.sample_input(with_own, 1, max_tokens, temperature)[0]
        before, pattern = split_free_turn(llm, tokens)
        commentary, own_action = llm.parse_action(tokens)
        thinking = "".join(str(p.get("thinking", "")) for p in llm.parse_parts(tokens) if p["type"] == "thinking").strip()
        no_thought, free = llm.score_targets([llm.append(bare, action), llm.append(with_own, before + action)],
                                             [len(action), len(action)])
        positions = llm.choice_positions(action)
        rows.append({"level": state.episode_index, "t": state.action_step_id, "action": state.action_target,
                     "pattern": pattern, "thought": commentary, "thinking": thinking[:600], "own_action": own_action,
                     "own_exact": own_action == state.action_target, "num_tokens": len(tokens),
                     "no_thought": get_scores(no_thought, positions), "free_ctx": get_scores(free, positions)})
        own = thinking if keep_thinking else commentary
        result = env.step(current_state=state, thought=own if len(tokens) < max_tokens else "")  # Not a cut-off turn's raw text
        state = result.state
        if result.done:
            break
    return rows


def get_scores(scored: dict[str, Any], positions: list[int]) -> dict[str, Any]:
    """
    Return an action's scores over all its tokens, and over the tokens that choose it (`positions`,
    from `ArcActPrmLLM.choice_positions`).
    """
    logprobs, top1 = [scored["logprobs"][k] for k in positions], [scored["top1"][k] for k in positions]
    return {"nll": scored["nll"], "token_acc": scored["token_acc"], "exact": scored["exact"],
            "arg_nll": float(-np.mean(logprobs)), "arg_acc": float(np.mean(top1)), "arg_exact": bool(all(top1))}


def summarize_eval(rows: list[dict[str, Any]]) -> dict[str, float]:
    """
    Average the eval over actions, for each context the rows score; with free turns (`eval_env`), also
    the share of each turn pattern, and how often the turn's own call equals the human's action.
    """
    out = {}
    contexts = [ctx for ctx in ("no_thought", "thought_ctx", "free_ctx") if rows and ctx in rows[0]]
    for ctx in contexts:
        for key in ("nll", "token_acc", "exact", "arg_nll", "arg_acc", "arg_exact"):
            out[f"{ctx}/{key}"] = float(np.mean([float(r[ctx][key]) for r in rows]))
    if rows and "pattern" in rows[0]:
        for pattern in ("think+comment+call", "think+call", "comment+call", "call"):
            out[f"pattern/{pattern}"] = float(np.mean([r["pattern"] == pattern for r in rows]))
        out["pattern/no_call"] = float(np.mean([r["pattern"].endswith("no_call") for r in rows]))
        out["pattern/comments"] = float(np.mean(["comment" in r["pattern"] for r in rows]))
        out["own_exact"] = float(np.mean([r["own_exact"] for r in rows]))
    out["num_actions"] = len(rows)
    return out


def run_parallel(fn: Any, items: list[Any], workers: int = 4) -> list[Any]:
    """
    Map `fn` over items in threads (Tinker calls wait on the network).
    """
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


# --------
# Rollouts
# --------

def play_level(llm: ArcActPrmLLM, env: ArcAgi3SimpleEnv, sample_id: int, session_id: str = "0", max_tokens: int = 2048,
               temperature: float = 1.0, max_turns: int | None = None) -> dict[str, Any]:
    """
    Play one try at a level: the episode of sample `sample_id` in the game's session `session_id`
    (whose earlier levels are solved).

    Returns:
        dict[str, Any]: The outcome (`solved`, `actions`, `reward`, `next_sample_id`), and each turn's
        text, action and the environment's reply.
    """
    state = env.reset(sample_id=sample_id, generation_id=0, session_id=session_id)
    level, keep_thinking = state.level, llm.thought_style == "thinking"
    turns, reward, done, start = [], 0.0, False, time.time()
    for index in range(max_turns or state.turn_limit):
        messages = get_messages_from_state(state, keep_images=V10_KEEP_IMAGES, keep_thinking=keep_thinking)
        prompt = llm.render_input(state.system_prompt, state.tools, messages)
        try:
            tokens, _ = llm.sample_input(prompt, 1, max_tokens, temperature)[0]
        except ValueError:  # The context is full
            break
        text, args = llm.parse_action(tokens)
        parts = llm.parse_parts(tokens)
        thinking = "".join(p.get("thinking", "") for p in parts if p["type"] == "thinking")
        reply: dict[str, Any] = {"role": "assistant", "content": parts}
        if args is not None:
            name, arguments = llm.to_call(args)
            reply["tool_calls"] = [llm.tool_call(args, f"call_{index}")]
            call = [ActionFromLLM(role="assistant", type="function_call", name=name, arguments=arguments, call_id=f"call_{index}")]
        else:
            if len(tokens) >= max_tokens:  # Cut off before an action: keep a note, not the half-thought
                reply["content"] = [{"type": "text", "text": TRUNCATED_REPLY}]
            call = [ActionFromLLM(role="assistant", type="message", text=text)]
        model_response = state.model_response or []
        current_messages = [*(state.prior_messages or []), *model_response, *state.new_messages]
        result = env.step(parsed_actions=call, current_state=state, model_response=[reply], current_messages=current_messages)
        state, reward, done = result.state, float(result.reward), bool(result.done)
        last = state.new_messages[-1] if state.new_messages else {}
        reply_text = str(last.get("output") or last.get("content") or "")
        turns.append({"text": text[:600], "thinking": thinking[:600], "action": args, "num_tokens": len(tokens),
                      "env": reply_text[:200]})
        if done:
            break
    final = turns[-1]["env"] if turns else ""
    return {
        "level": level, "solved": final.startswith(f"# LEVEL {level + 1} COMPLETE"), "reward": reward, "done": done,
        "next_sample_id": state.next_sample_id if done else None,
        "num_turns": len(turns), "actions": sum(t["action"] is not None for t in turns),
        "text_turns": sum(bool(t["text"].strip()) for t in turns),
        "thinking_turns": sum(bool(t["thinking"].strip()) for t in turns),
        "no_action_turns": sum(t["action"] is None for t in turns),
        "final": final[:200], "seconds": round(time.time() - start, 1), "turns": turns,
    }


def play_game(llm: ArcActPrmLLM, game: str, max_levels: int | None = None, max_tokens: int = 2048,
              temperature: float = 1.0, env_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Play a game's levels in order, one try each (the v10 rules: `ArcAgi3SimpleEnv`'s defaults), until a
    level fails (or `max_levels` are solved). Each level is its own episode, chained in one session.

    Returns:
        dict[str, Any]: `levels_solved`, the summed reward, and each level's outcome (`play_level`).
    """
    env = ArcAgi3SimpleEnv(train_games=[game], test_games=[], **(env_overrides or {}))
    sample_id, num_levels = env.get_start_samples()[game], len(env.datasets["train"])
    levels = []
    for _ in range(min(num_levels, max_levels or num_levels)):
        levels.append(play_level(llm, env, sample_id, max_tokens=max_tokens, temperature=temperature))
        if not levels[-1]["solved"] or levels[-1]["next_sample_id"] is None:
            break
        sample_id = levels[-1]["next_sample_id"]
    return {"game": game, "num_levels": num_levels, "levels_solved": sum(r["solved"] for r in levels),
            "reward": sum(r["reward"] for r in levels), "levels": levels}


def play_level1(llm: ArcActPrmLLM, game: str, max_tokens: int = 2048, temperature: float = 1.0,
                env_overrides: dict[str, Any] | None = None, max_turns: int | None = None) -> dict[str, Any]:
    """
    Play one try at a game's level 1.
    """
    env = ArcAgi3SimpleEnv(train_games=[game], test_games=[], **(env_overrides or {}))
    return {"game": game, **play_level(llm, env, env.get_start_samples()[game], max_tokens=max_tokens,
                                       temperature=temperature, max_turns=max_turns)}
