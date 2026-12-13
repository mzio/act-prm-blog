"""
Check that `ArcAgi3SimpleEnv` reproduces the stored human traces: replay each sampled level segment
through the simple env and compare every observation's text and image with the trace's (which
`ArcAgi3Env` with the v10 settings produced).

Usage:
    python scripts/check_arc_env_simple.py --num_per_split 20
"""

import argparse
import json
import random
import time

from act_prm.environments.arc_agi3.env_simple import ArcAgi3SimpleEnv
from act_prm.llm_handlers.types import ActionFromLLM


def get_text(message: dict) -> str:
    return str(message.get("output") if message.get("role") == "tool" else message.get("content"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", default="data/arc_human_traces/levels.jsonl")
    parser.add_argument("--num_per_split", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = ArcAgi3SimpleEnv(traces_path=args.traces)
    wanted: dict[tuple[str, int], tuple[str, int]] = {}
    rng = random.Random(args.seed)
    for split in ("train", "test"):
        for index in rng.sample(range(len(env.datasets[split])), min(args.num_per_split, len(env.datasets[split]))):
            sample = env.datasets[split][index]
            wanted[(sample["guid"], sample["level"])] = (split, index)

    checked, failures, start = 0, [], time.time()
    with open(args.traces) as file:
        for line in file:
            trace = json.loads(line)
            key = (trace["guid"], trace["level"])
            if key not in wanted:
                continue
            env.split, index = wanted[key]
            state = env.reset(sample_id=index)
            observations = [(get_text(state.new_messages[-1]), state.observation_images[-1])]
            for t, action in enumerate(trace["actions"]):
                call = ActionFromLLM(role="assistant", type="function_call", name="game_action", arguments=action, call_id=f"call_{t}")
                result = env.step(parsed_actions=[call], current_state=state)
                state = result.state
                observations.append((get_text(state.new_messages[-1]), (state.observation_images or [None])[-1]))
            expected = [(o["text"], o["image"]) for o in trace["observations"]]
            bad = [i for i, (a, b) in enumerate(zip(observations, expected)) if a != b]
            if len(observations) != len(expected):
                bad.append(f"length {len(observations)} vs {len(expected)}")
            if not (result.done and result.reward > 0):
                bad.append("not solved")
            checked += 1
            if bad:
                i = next((b for b in bad if isinstance(b, int)), None)
                failures.append({"game": trace["game"], "level": trace["level"], "guid": trace["guid"][:8], "bad": bad[:5],
                                 "ours": observations[i][0][:300] if i is not None else None,
                                 "trace": expected[i][0][:300] if i is not None else None})
    print(f"checked {checked} segments in {time.time() - start:.0f} s; {len(failures)} differ")
    for failure in failures[:5]:
        print(json.dumps(failure, indent=1))


if __name__ == "__main__":
    main()
