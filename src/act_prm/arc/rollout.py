"""
Play ARC-AGI-3 games with a Tinker policy: one try per level, the v10 env and context

Each level is its own episode, as in show-dont-tell-arc's v10 rollouts: its context starts at the
level's first frame (`ChatContext` with `keep_images: 2`, system prompt and the `game_action` tool
declared). Each turn, the policy samples its turn freely: it may think (effort 0.3), write text
(a "<thought>" or commentary), and call `game_action` natively. History keeps each turn's text and
tool call, and its thinking only when the policy's thoughts are its thinking
(`thought_style: thinking`), as in training. A level ends when it completes, the game ends, or its budget (2x the human
baseline) runs out; the game ends at the first failed level.
"""

import json
import time
from typing import Any

from .chat_context import ChatContext
from ..environments.arc_agi3 import ArcAgi3Env
from .human_traces import V10_ENV, V10_KEEP_IMAGES
from ..llm_handlers.types import ActionFromLLM
from .policy import ArcPolicy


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
