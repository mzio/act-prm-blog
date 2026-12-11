"""
Act-PRM on human ARC-AGI-3 traces: the E-step, the training datums, the teacher-forced eval, and
rollouts

Rollouts (`play_level`, `play_game`) play the games with a policy, one try per level, in the v10
env and context.

For each human action `a_t` (a `game_action` call), with state `s_t` (the v10 context before it):
1. Thoughts: sample `group_size` thoughts from the action-first ("reflect") prompt: the state, then a
   user turn that names the human's next action and asks for the thought behind it, with the
   assistant turn opened at "<thought>\\n"
2. Reward: r(z) = p(a_t | s_t, z) - 0.15 * min(1, |z| / 96), with p the mean action-token probability
   (length-normalized) under the policy, and the action as Inkling's native tool call
3. EM weights: max(r, 0), normalized over the group; the best thought is committed: later states show
   it before its action (`thoughts_in_context`)
4. Datums (`train_targets: both`): A = (thought + action | s_t), B = (thought | reversal prompt),
   both with the thought's EM weight as the advantage (importance sampling, ratio 1 at the start)

The actions-only baseline (F) trains (a_t | s_t) with advantage 1: next-action SFT.

The eval teacher-forces held-out human traces and scores the action tokens, in two contexts:
- `no_thought`: (a_t | s_t)
- `thought`: (a_t | s_t, z_t), with z_t sampled by the checkpoint from s_t ("<thought>\\n" prefill),
  and past turns showing the checkpoint's own earlier thoughts; the thoughts are not trained on
For each, the mean negative logprob per action token (`nll`), the share of action tokens that are
the top-1 prediction (`token_acc`), and the share of actions predicted exactly (`exact`); and the same
over the arguments only (`arg_nll`, `arg_acc`, `arg_exact`: the JSON after `"args":`). The full call
also scores the format: with no thought, the base model expects to think before acting (effort 0.3),
so a tool call right after `<|message_model|>` costs it ~19 nats on one token. The argument metrics
compare the choice of action alone.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import tinker

from ...environments.arc_agi3 import ArcAgi3Env
from ...environments.arc_agi3.context import ChatContext
from ...environments.arc_agi3.human_traces import V10_ENV, V10_KEEP_IMAGES, HumanTrace, get_state_messages
from ...llm_handlers.types import ActionFromLLM
from .arc_policy import ArcPolicy, get_datum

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


def format_action(args: dict[str, Any]) -> str:
    """
    Return a `game_action` call as text, for the reflect request.
    """
    return f"game_action({json.dumps(args)})"


def em_weights(rewards: list[float]) -> np.ndarray:
    """
    Return the EM weights: rewards clamped at 0 and normalized over the group (uniform if all are 0).
    """
    clamped = np.maximum(np.array(rewards, dtype=np.float64), 0.0)
    return clamped / clamped.sum() if clamped.sum() > 0 else np.full(len(rewards), 1.0 / len(rewards))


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
    datums: list[tinker.Datum] = field(default_factory=list, repr=False)
    datum_kinds: list[str] = field(default_factory=list)


def get_reflect_prompt(policy: ArcPolicy, trace: HumanTrace, t: int, committed: list[str]) -> tinker.ModelInput:
    """
    Return the action-first prompt for action t: the state (with committed thoughts), the reflect
    request, and an open thought.
    """
    messages = get_state_messages(trace, t, thoughts=committed, thought_style=policy.thought_style)
    messages.append({"role": "user", "content": REFLECT_REQUEST.format(action=format_action(trace.actions[t]))})
    prompt = policy.render_state(trace.system_prompt, trace.tools, messages)
    return policy.append(prompt, policy.thought_prefill())


def score_actions(policy: ArcPolicy, prompt: tinker.ModelInput, turns: list[list[int]],
                  num_action_tokens: int) -> tuple[list[float], list[list[float]]]:
    """
    Score each turn after a prompt: the mean action-token probability, and the logprobs of the whole
    turn (the old logprobs for training).
    """
    sequences = [policy.append(prompt, turn) for turn in turns]
    logprobs = policy.compute_logprobs(sequences)
    likelihoods, turn_logprobs = [], []
    for lps, turn in zip(logprobs, turns):
        tail = [float(x) for x in lps[-len(turn):]]
        turn_logprobs.append(tail)
        likelihoods.append(float(np.exp(np.mean(tail[-num_action_tokens:]))))
    return likelihoods, turn_logprobs


def e_step_trace(policy: ArcPolicy, trace: HumanTrace, group_size: int = 4, thoughts_in_context: bool = True,
                 train_targets: str = "both", temperature: float = 1.0,
                 max_thought_tokens: int = MAX_THOUGHT_TOKENS) -> list[StepRecord]:
    """
    Run the E-step over a trace, action by action (each state shows the thoughts committed so far).
    """
    records, committed = [], []
    for t, args in enumerate(trace.actions):
        reflect = get_reflect_prompt(policy, trace, t, committed if thoughts_in_context else [])
        samples = policy.sample_thoughts(reflect, group_size, max_thought_tokens, temperature)
        thoughts = [text for text, _, _ in samples]
        state = policy.render_state(trace.system_prompt, trace.tools,
                                    get_state_messages(trace, t, thoughts=committed if thoughts_in_context else None, thought_style=policy.thought_style))
        action = policy.action_tokens(args)
        turns = [policy.thought_tokens(z) + action for z in thoughts]
        likelihoods, turn_logprobs = score_actions(policy, state, turns, len(action))
        lengths = [len(tokens) for _, tokens, _ in samples]
        rewards = [lik - LENGTH_PENALTY * min(1.0, n / max_thought_tokens) for lik, n in zip(likelihoods, lengths)]
        weights = em_weights(rewards)
        best = int(np.argmax(rewards))
        record = StepRecord(t=t, action=args, thoughts=thoughts, likelihoods=likelihoods, rewards=rewards,
                            weights=weights.tolist(), best=best)
        for z_turn, lps, w in zip(turns, turn_logprobs, weights):
            record.datums.append(get_datum(policy.append(state, z_turn), len(z_turn), lps, float(w)))
            record.datum_kinds.append("A: thought + action | state")
        if train_targets == "both":
            for (_, tokens, lps), w in zip(samples, weights):
                record.datums.append(get_datum(policy.append(reflect, tokens), len(tokens), lps, float(w)))
                record.datum_kinds.append("B: thought | action-first prompt")
        committed.append(thoughts[best])
        records.append(record)
    return records


def sft_trace(policy: ArcPolicy, trace: HumanTrace) -> list[StepRecord]:
    """
    The actions-only baseline: one (action | state) datum per human action, advantage 1.
    """
    states = [policy.render_state(trace.system_prompt, trace.tools, get_state_messages(trace, t)) for t in range(len(trace.actions))]
    actions = [policy.action_tokens(args) for args in trace.actions]
    logprobs = policy.compute_logprobs([policy.append(s, a) for s, a in zip(states, actions)])
    records = []
    for t, (state, action, lps) in enumerate(zip(states, actions, logprobs)):
        tail = [float(x) for x in lps[-len(action):]]
        record = StepRecord(t=t, action=trace.actions[t], thoughts=[], likelihoods=[], rewards=[], weights=[], best=-1,
                            no_thought_likelihood=float(np.exp(np.mean(tail))))
        record.datums.append(get_datum(policy.append(state, action), len(action), tail, 1.0))
        record.datum_kinds.append("F: action | state")
        records.append(record)
    return records


# ----------------------
# Teacher-forced eval
# ----------------------
def eval_trace(policy: ArcPolicy, trace: HumanTrace, max_steps: int | None = None, temperature: float = 1.0,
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
        action = policy.action_tokens(trace.actions[t])
        bare = policy.render_state(trace.system_prompt, trace.tools, get_state_messages(trace, t))
        with_own = policy.render_state(trace.system_prompt, trace.tools,
                                       get_state_messages(trace, t, thoughts=own if thoughts_in_context else None, thought_style=policy.thought_style))
        thought = policy.sample_thoughts(policy.append(with_own, policy.thought_prefill()), 1, max_thought_tokens, temperature)[0][0]
        own.append(thought)
        no_thought, with_thought = policy.score_targets(
            [policy.append(bare, action), policy.append(with_own, policy.thought_tokens(thought) + action)],
            [len(action), len(action)])
        start, end = policy.arg_span(action)
        rows.append({"t": t, "action": trace.actions[t], "thought": thought,
                     "no_thought": get_scores(no_thought, start, end),
                     "thought_ctx": get_scores(with_thought, start, end)})
    return rows


def get_scores(scored: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    """
    Return an action's scores over all its tokens and over its arguments (positions [start, end)).
    """
    logprobs, top1 = scored["logprobs"][start:end], scored["top1"][start:end]
    return {"nll": scored["nll"], "token_acc": scored["token_acc"], "exact": scored["exact"],
            "arg_nll": float(-np.mean(logprobs)), "arg_acc": float(np.mean(top1)), "arg_exact": bool(all(top1))}


def summarize_eval(rows: list[dict[str, Any]]) -> dict[str, float]:
    """
    Average the eval over actions, for each context.
    """
    out = {}
    for ctx in ("no_thought", "thought_ctx"):
        for key in ("nll", "token_acc", "exact", "arg_nll", "arg_acc", "arg_exact"):
            out[f"{ctx}/{key}"] = float(np.mean([float(r[ctx][key]) for r in rows])) if rows else float("nan")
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
# Play ARC-AGI-3 games with a Tinker policy: one try per level, the v10 env and context
# 
# Each level is its own episode, as in show-dont-tell-arc's v10 rollouts: its context starts at the
# level's first frame (`ChatContext` with `keep_images: 2`, system prompt and the `game_action` tool
# declared). Each turn, the policy samples its turn freely: it may think (effort 0.3), write text
# (a "<thought>" or commentary), and call `game_action` natively. History keeps each turn's text and
# tool call, and its thinking only when the policy's thoughts are its thinking
# (`thought_style: thinking`), as in training. A level ends when it completes, the game ends, or its
# budget (2x the human baseline) runs out; the game ends at the first failed level.


def play_level(policy: ArcPolicy, env: ArcAgi3Env, level: int, max_tokens: int = 2048, temperature: float = 1.0,
               max_turns: int | None = None) -> dict[str, Any]:
    """
    Play one try at a level, in an environment whose session has solved the levels before it.

    Returns:
        dict[str, Any]: The outcome (`solved`, `actions`, `reward`), and each turn's text, action and
        the environment's reply.
    """
    state = env.reset(sample_id=level, generation_id=0)
    context = ChatContext(keep_images=V10_KEEP_IMAGES, keep_thinking=policy.thought_style == "thinking")
    context.start(state)
    turns, reward, done, start = [], 0.0, False, time.time()
    limit = max_turns or int(getattr(state, "turn_limit", 0) or 200)
    for index in range(limit):
        prompt = policy.render_state(context.system_prompt, context.tools, context.messages)
        try:
            tokens, _ = policy.sample(prompt, 1, max_tokens, temperature)[0]
        except ValueError:  # The context is full
            break
        text, args = policy.parse_turn(tokens)
        parts = policy.parse_parts(tokens)
        thinking = "".join(p.get("thinking", "") for p in parts if p["type"] == "thinking")
        reply: dict[str, Any] = {"role": "assistant", "content": parts}
        if args is not None:
            from tinker_cookbook.renderers import ToolCall

            reply["tool_calls"] = [ToolCall(function=ToolCall.FunctionBody(name="game_action", arguments=json.dumps(args)),
                                            id=f"call_{index}")]
            call = [ActionFromLLM(role="assistant", type="function_call", name="game_action", arguments=args, call_id=f"call_{index}")]
        else:
            call = [ActionFromLLM(role="assistant", type="message", text=text)]
        context.add_reply(reply, truncated=args is None and len(tokens) >= max_tokens)
        result = env.step(parsed_actions=call, model_response=None, current_state=state)
        state, reward, done = result.state, float(result.reward), bool(result.done)
        context.observe(state)
        reply_text = str((state.new_messages[-1].get("output") or state.new_messages[-1].get("content")) if state.new_messages else "")
        turns.append({"text": text[:600], "thinking": thinking[:600], "action": args, "num_tokens": len(tokens),
                      "env": reply_text[:200]})
        if done:
            break
    final = turns[-1]["env"] if turns else ""
    return {
        "level": level, "solved": final.startswith(f"# LEVEL {level + 1} COMPLETE"), "reward": reward, "done": done,
        "num_turns": len(turns), "actions": sum(t["action"] is not None for t in turns),
        "text_turns": sum(bool(t["text"].strip()) for t in turns),
        "thinking_turns": sum(bool(t["thinking"].strip()) for t in turns),
        "no_action_turns": sum(t["action"] is None for t in turns),
        "final": final[:200], "seconds": round(time.time() - start, 1), "turns": turns,
    }


def play_game(policy: ArcPolicy, game: str, max_levels: int | None = None, max_tokens: int = 2048,
              temperature: float = 1.0, env_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Play a game's levels in order, one try each, until a level fails (or `max_levels` are solved).

    Returns:
        dict[str, Any]: `levels_solved`, the summed reward, and each level's outcome (`play_level`).
    """
    env = ArcAgi3Env(train_games=[game], **{**V10_ENV, **(env_overrides or {})})
    num_levels = len(env._game_infos[env.datasets["train"][0][0]].baseline_actions)
    levels = []
    for level in range(min(num_levels, max_levels or num_levels)):
        levels.append(play_level(policy, env, level, max_tokens=max_tokens, temperature=temperature))
        if not levels[-1]["solved"]:
            break
    return {"game": game, "num_levels": num_levels, "levels_solved": sum(r["solved"] for r in levels),
            "reward": sum(r["reward"] for r in levels), "levels": levels}


def play_level1(policy: ArcPolicy, game: str, max_tokens: int = 2048, temperature: float = 1.0,
                env_overrides: dict[str, Any] | None = None, max_turns: int | None = None) -> dict[str, Any]:
    """
    Play one try at a game's level 1.
    """
    env = ArcAgi3Env(train_games=[game], **{**V10_ENV, **(env_overrides or {})})
    return {"game": game, **play_level(policy, env, 0, max_tokens=max_tokens, temperature=temperature, max_turns=max_turns)}
