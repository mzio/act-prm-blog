"""
Check that the Act-PRM env over `ArcAgi3SimpleEnv` reproduces the stored human traces: walk sampled
playthroughs level by level (each level a chained episode of the base env's game session), and compare
every observation's image and text with the trace's (which `ArcAgi3Env` with the v10 settings produced).

The simple env declares each action as its own tool, so we compare texts without what that changed:
the traces' "Available actions: ..." lines, and their task prompt's "## Actions" section (we compare a
level's first message from "## Current observation" on). We also check that each state declares
exactly the tools of the actions the trace listed as available.

Usage:
    python scripts/check_arc_env_simple.py --num_per_split 30
"""

import argparse
import json
import random
import re
import time

from omegaconf import OmegaConf

from act_prm.environments import load_env


def get_text(message: dict) -> str:
    return str(message.get("output") if message.get("role") == "tool" else message.get("content"))


def split_available(text: str) -> tuple[str, list[str] | None]:
    """
    Return a trace text without its "Available actions: ..." line, and the actions it listed.
    """
    match = re.search(r"\n\nAvailable actions: ([^\n]*)", text)
    if match is None:
        return text, None
    return text[:match.start()] + text[match.end():], [a.strip() for a in match.group(1).split(",") if a.strip()]


def from_observation(text: str) -> str:
    return text[text.index("## Current observation"):] if "## Current observation" in text else text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/environments/act_prm/arc_agi3_simple.yaml")
    parser.add_argument("--num_per_split", type=int, default=30)
    parser.add_argument("--max_actions", type=int, default=None, help="Override the playthrough cut (None: whole playthroughs)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.demonstrations.max_actions = args.max_actions
    env = load_env(**cfg)
    with open(cfg.demonstrations.path) as file:  # The stored observations, by (recording, level)
        stored = {}
        for line in file:
            trace = json.loads(line)
            stored[(trace["guid"], trace["level"])] = [(o["text"], o["image"]) for o in trace["observations"]]

    rng, start = random.Random(args.seed), time.time()
    checked_levels, checked_steps, failures = 0, 0, []
    for split in ("train", "test"):
        env.split = split
        for demo_id in rng.sample(range(len(env.datasets[split])), min(args.num_per_split, len(env.datasets[split]))):
            demo = env.datasets[split][demo_id]
            state, observed, declared, done = env.reset(sample_id=demo_id), {}, {}, False
            while not done:
                level = state.episode_index
                if state.action_step_id == 0:  # The level's first observation (its task prompt)
                    observed[level] = [(from_observation(get_text(state.new_messages[-1])), state.new_messages[-1]["images"][-1])]
                    declared[level] = [[t["name"] for t in state.tools]]
                result = env.step(current_state=state, thought="")
                base_state = result.base_result.state  # The base env's reply to this action (a level's outcome included)
                observed[level].append((get_text(base_state.new_messages[-1]), (base_state.new_messages[-1].get("images") or [None])[-1]))
                declared[level].append([t["name"] for t in base_state.tools])
                state, done = result.state, result.done
                checked_steps += 1
            for level, obs in observed.items():
                bad = []
                for i, ((text, image), (trace_text, trace_image), tools) in enumerate(zip(obs, stored[(demo["guid"], level)], declared[level])):
                    trace_text, available = split_available(from_observation(trace_text) if i == 0 else trace_text)
                    if text != trace_text or image != trace_image or (available is not None and tools != available):
                        bad.append(i)
                if len(obs) != len(stored[(demo["guid"], level)]):
                    bad.append(f"length {len(obs)} vs {len(stored[(demo['guid'], level)])}")
                checked_levels += 1
                if bad:
                    failures.append({"game": demo["game"], "level": level + 1, "guid": demo["guid"][:8], "bad": bad[:5]})
    print(f"checked {checked_levels} levels ({checked_steps} actions) of {2 * args.num_per_split} playthroughs "
          f"in {time.time() - start:.0f} s; {len(failures)} levels differ")
    for failure in failures[:5]:
        print(json.dumps(failure))


if __name__ == "__main__":
    main()
