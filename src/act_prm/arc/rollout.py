"""
Play ARC-AGI-3 level 1 with a Tinker policy: one try, the v10 env and context

Each turn, the policy sees the v10 context (`ChatContext` with `keep_images: 2`, system prompt and
the `game_action` tool declared) and samples its turn freely: it may think (effort 0.3), write a
"<thought>" text, and call `game_action` natively. History keeps each turn's text and tool call,
not its thinking. The try ends when the level completes, the game ends, or the budget (2x the human
baseline) runs out.
"""

import json
import time
from typing import Any

from .chat_context import ChatContext
from .arc_env.arc_agi3 import ArcAgi3Env
from .human_traces import V10_ENV, V10_KEEP_IMAGES
from .llm_types import ActionFromLLM
from .policy import ArcPolicy


def play_level1(policy: ArcPolicy, game: str, max_tokens: int = 2048, temperature: float = 1.0,
                env_overrides: dict[str, Any] | None = None, max_turns: int | None = None) -> dict[str, Any]:
    """
    Play one try at a game's level 1.

    Returns:
        dict[str, Any]: The outcome (`solved`, `actions`, `budget`, `reward`), and each turn's
        text, action and the environment's reply.
    """
    env = ArcAgi3Env(train_games=[game], **{**V10_ENV, **(env_overrides or {})})
    state = env.reset(sample_id=0, generation_id=0)
    context = ChatContext(keep_images=V10_KEEP_IMAGES)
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
        reply: dict[str, Any] = {"role": "assistant", "content": [{"type": "text", "text": text}] if text else []}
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
        turns.append({"text": text[:600], "action": args, "num_tokens": len(tokens), "env": reply_text[:200]})
        if done:
            break
    final = turns[-1]["env"] if turns else ""
    return {
        "game": game, "solved": final.startswith("# LEVEL 1 COMPLETE"), "reward": reward, "done": done,
        "num_turns": len(turns), "actions": sum(t["action"] is not None for t in turns),
        "thought_turns": sum(t["text"].lstrip().startswith("<thought>") for t in turns),
        "no_action_turns": sum(t["action"] is None for t in turns),
        "final": final[:200], "seconds": round(time.time() - start, 1), "turns": turns,
    }
