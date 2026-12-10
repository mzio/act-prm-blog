"""
Rollout eval of a Tinker policy on the Snorkel insurance gym: does the policy solve the task?

The policy plays each held-out underwriting question end to end: it writes an assistant turn
(a "<thought>" then one "<tool_call>", or only the tool call), the gym runs the tool, and when the
policy calls `respond_user`, a Claude judge grades the answer. Each turn's context is rendered the
way the Tinker Act-PRM runs render training states:
1. The traces' system prompt (the gym's differs only in the turn count it states)
2. The chat so far (with `--hide_thoughts`, past turns keep only their tool call, as in the
   training states) through `compact_observations`: tool results capped at `obs_max_chars`, and with
   `--hide_observations`, every tool result but the latest replaced by "..." (the first user
   message, the question, always stays)
3. An open assistant text turn (`render_prompt(prefill="")`), as in the training datums

So a thought-trained policy and an action-only policy are evaluated the same way: each writes
whatever its training taught it to write in that turn. The traces' system prompt never states the
tool-call format (trained policies learn it from their targets), so to evaluate an untrained model,
pass `--format_hint`: it appends the tools and the `<tool_call>` format to the system prompt.

Example:
```bash
.venv-tinker/bin/python scripts/tinker_rollout_eval.py --label base --sampler_path base \
    --hide_observations --rollouts 3
.venv-tinker/bin/python scripts/tinker_rollout_eval.py --label joint_hobs \
    --checkpoint_dir checkpoints/<run>/step_best --hide_observations --rollouts 3
```
Results append to `runs/tinker_rollouts/<label>.jsonl` (one line per rollout; reruns skip what is
there), then a summary prints: success rate, pass@k, turns, and how often turns carry a thought.
"""

import argparse
import json
import logging
import os
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import comb
from typing import Any

import tinker
from dotenv import load_dotenv
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from act_prm.environments import load_env
from act_prm.environments.act_prm_traces.data import compact_observations
from act_prm.generator.utils import get_response_content
from act_prm.llm_handlers.action_utils import get_actions
from act_prm.llm_handlers.tinker import TinkerLLM

logger = logging.getLogger(__name__)
TOOL_CALL_EOS = "</tool_call>"


def get_args() -> argparse.Namespace:
    """
    Parse the command line.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--label", required=True, help="Name of this policy (the output file's name)")
    parser.add_argument("--sampler_path", default=None, help='A tinker:// sampler path, or "base" for the base model')
    parser.add_argument("--checkpoint_dir", default=None, help="A local checkpoint directory with tinker_checkpoint.json")
    parser.add_argument("--model_config", default="tinker_inkling2mini_free")
    parser.add_argument("--env_config", default="act_prm/snorkel_insurance_gym")
    parser.add_argument("--task_set", choices=["rollout", "eval"], default="rollout",
                        help="rollout: the 41 questions no training stage saw; eval: the 40 held-out eval questions")
    parser.add_argument("--rollouts", type=int, default=3, help="Rollouts per question")
    parser.add_argument("--hide_observations", action="store_true", help="Show only the latest tool result (match training)")
    parser.add_argument("--hide_thoughts", action="store_true",
                        help="Drop each past turn's <thought> from the context (as the Act-PRM training states do)")
    parser.add_argument("--obs_max_chars", type=int, default=4000, help="Cap on each tool result, as in training")
    parser.add_argument("--tool_format", choices=["text", "native"], default=None,
                        help="Tool calls as <tool_call> text, or native tool calls with the tools declared (default: the model config's)")
    parser.add_argument("--format_hint", action="store_true",
                        help="Append the tools and the <tool_call> format to the system prompt (for untrained models)")
    parser.add_argument("--judge_model", default="claude-sonnet-5-5",
                        help="The Claude judge (the gym config's claude-sonnet-4-5 is no longer served)")
    parser.add_argument("--max_turns", type=int, default=28)
    parser.add_argument("--max_tokens", type=int, default=1024, help="Most tokens per assistant turn")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions")
    parser.add_argument("--out_dir", default="runs/tinker_rollouts")
    return parser.parse_args()


def get_sampler_path(args: argparse.Namespace) -> str:
    """
    Return the sampler path to evaluate ("base" for the base model).
    """
    if args.checkpoint_dir:
        with open(os.path.join(args.checkpoint_dir, "tinker_checkpoint.json")) as file:
            return json.load(file)["sampler_path"]
    if not args.sampler_path:
        raise ValueError("Pass --sampler_path or --checkpoint_dir")
    return args.sampler_path


def get_format_hint(tools: list[dict[str, Any]]) -> str:
    """
    Return the system-prompt addition that states the tools and the tool-call format.
    """
    lines = [f"- {t['name']}: {t['description']} Arguments: {json.dumps(t['parameters'].get('properties', {}))}" for t in tools]
    return ("\n\nTools:\n" + "\n".join(lines) + "\n\nEach turn, call exactly one tool by writing:\n<tool_call>\n"
            '{"name": "<tool name>", "arguments": {<arguments as JSON>}}\n</tool_call>\n'
            "Give your final answer with the respond_user tool.")


def get_stop_tokens(llm: TinkerLLM) -> list[int]:
    """
    Return the token ids that end a turn: the renderer's, the end of a message, and the start of a
    new one (a model may open a native tool-call message instead of closing its text).
    """
    if llm.tool_format == "native":  # A turn spans a text message and a tool-call message
        return llm.renderer.get_stop_sequences()
    return [*llm.renderer.get_stop_sequences(), llm.end_message, llm.assistant_header[0]]


def get_turn_text(llm: TinkerLLM, tokens: list[int]) -> str:
    """
    Return a sampled turn's text: without the turn's end tokens, and cut after the first tool call
    (the training targets hold one tool call per turn).
    """
    if llm.tool_format == "native":
        text = llm.parse_turn(tokens)
    else:
        text = llm.decode([t for t in tokens if t not in get_stop_tokens(llm)])
    if TOOL_CALL_EOS in text:
        text = text.split(TOOL_CALL_EOS)[0] + TOOL_CALL_EOS
    return text.strip()


def run_rollout(get_env: Any, llm: TinkerLLM, system_prompt: str, sample_id: int, rollout_id: int,
                args: argparse.Namespace) -> dict[str, Any]:
    """
    Play one question to the end, and return the record of the rollout. `get_env` returns this
    thread's environment (its SQLite connection works only in the thread that made it).
    """
    env = get_env()
    state = env.reset(sample_id=sample_id, generation_id=rollout_id)
    messages = [{"role": m["role"], "content": get_response_content(m)} for m in state.new_messages]
    turns, reward, done, truncated, stop = [], 0.0, False, False, "max_turns"
    for _ in range(args.max_turns):
        context = compact_observations(messages, args.obs_max_chars, first_to_show=1, last_to_show=1,
                                       hide_middle=args.hide_observations)
        prompt = llm.render_prompt([{"role": "system", "content": system_prompt}] + context, prefill="")
        try:
            tokens, _ = llm.sample_tokens(prompt, num_samples=1, max_tokens=args.max_tokens,
                                          temperature=args.temperature, stop=get_stop_tokens(llm))[0]
        except ValueError:  # The context is full
            stop = "context_full"
            break
        text = get_turn_text(llm, tokens)
        actions = get_actions([{"role": "assistant", "content": text}])
        result = env.step(parsed_actions=actions, model_response=[{"role": "assistant", "content": text}],
                          current_state=state, current_messages=[])
        state, reward, done, truncated = result.state, float(result.reward), bool(result.done), bool(result.truncated)
        observations = [{"role": m["role"], "content": str(get_response_content(m))} for m in state.new_messages]
        turns.append({"text": text, "prompt_tokens": len(prompt), "observations": [o["content"][:500] for o in observations]})
        messages.append({"role": "assistant", "content": get_context_text(text, args.hide_thoughts)})
        messages += [o for o in observations if not o["content"].startswith("# RESULT")]
        if done:
            stop = "truncated" if truncated else "answered"
            break
    return {
        "label": args.label, "sample_id": sample_id, "rollout_id": rollout_id,
        "question": str(state.question)[:300], "correct": float(state.metadata.get("correct", 0.0)),
        "reward": reward, "stop": stop, "num_turns": len(turns),
        "thought_turns": sum(t["text"].lstrip().startswith("<thought>") for t in turns),
        "turns": turns,
    }


def check_judge(env: Any) -> None:
    """
    Raise if the judge does not grade a question's own reference answer as correct (a judge that
    fails, e.g. on a model it cannot reach, grades every answer wrong).
    """
    state = env.reset(sample_id=0)
    correct, text = env.grader_model(question=state.question, correct_answer=state.answer, response=state.answer,
                                     sample_id=0, generation_id=0, split="eval")
    if not correct:
        raise RuntimeError(f"The judge failed on a reference answer: {str(text)[:300]}")
    print("Judge check passed: it grades a reference answer as correct")


def get_context_text(text: str, hide_thoughts: bool) -> str:
    """
    Return a past turn as later turns see it: with `hide_thoughts`, only its tool call.
    """
    if not hide_thoughts:
        return text
    return re.sub(r"<thought>.*?</thought>\s*", "", text, flags=re.DOTALL).strip()


def get_pass_at_k(n: int, c: int, k: int) -> float:
    """
    Return the unbiased pass@k estimate from n rollouts with c correct.
    """
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def print_summary(records: list[dict[str, Any]], label: str) -> None:
    """
    Print the success rate, pass@k, and turn statistics.
    """
    by_task = defaultdict(list)
    for record in records:
        by_task[record["sample_id"]].append(record["correct"])
    n_min = min(len(v) for v in by_task.values())
    passes = {k: sum(get_pass_at_k(len(v), int(sum(v)), k) for v in by_task.values()) / len(by_task)
              for k in (1, 2, 3) if k <= n_min}
    stops = defaultdict(int)
    for record in records:
        stops[record["stop"]] += 1
    turns = sum(r["num_turns"] for r in records)
    print(f"== {label}: {len(by_task)} questions, {len(records)} rollouts")
    print("   " + ", ".join(f"pass@{k} {v:.3f}" for k, v in passes.items()))
    print(f"   mean turns {turns / len(records):.1f}; turns with a thought {sum(r['thought_turns'] for r in records) / max(turns, 1):.0%}; "
          f"ends: {dict(stops)}")


def main() -> None:
    """
    Evaluate one policy on the insurance gym.
    """
    args = get_args()
    load_dotenv()
    logging.basicConfig(level=logging.WARNING, force=True)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.label}.jsonl")

    # The questions: the gym's tasks for the chosen split's task ids
    with open("data/splits/snorkel_insurance_uid_to_task.json") as file:
        task_ids = json.load(file)[f"{args.task_set}_task_ids"]
    env_cfg = OmegaConf.load(f"configs/environments/{args.env_config}.yaml")
    env_cfg.eval_task_ids = task_ids
    env_cfg.train_task_ids = []
    env_cfg.max_turns = args.max_turns
    env_cfg.grader_model_config.model_config.model = args.judge_model
    local = threading.local()

    def get_env() -> Any:
        """Return this thread's environment, made on first use."""
        if not hasattr(local, "env"):
            local.env = load_env(**env_cfg)
            local.env.split = "eval"
        return local.env

    env = get_env()
    check_judge(env)
    with open("data/snorkel_insurance_split/train.json") as file:
        system_prompt = json.load(file)[0]["system_prompt"]
    if args.format_hint:
        system_prompt += get_format_hint(env.tool_descriptions)

    # The policy
    model_cfg = OmegaConf.load(f"configs/model/{args.model_config}.yaml")
    sampler_path = get_sampler_path(args)
    tool_format = args.tool_format or model_cfg.get("tool_format", "text")
    llm = TinkerLLM(model=model_cfg.model_name, renderer_name=model_cfg.get("renderer_name"), effort=model_cfg.get("effort"),
                    max_context_length=model_cfg.get("max_context_length"), request_timeout=float(model_cfg.get("request_timeout", 1800)),
                    tool_format=tool_format, tools=env.tool_descriptions if tool_format == "native" else None)
    service_client = tinker.ServiceClient()
    if sampler_path == "base":
        llm.set_sampling_client(service_client.create_sampling_client(base_model=model_cfg.model_name))
    else:
        llm.set_sampling_client(service_client.create_sampling_client(model_path=sampler_path))
    for name in ("pyqwest", "tinker", "httpx", "act_prm"):
        logging.getLogger(name).setLevel(logging.WARNING)
    print(f"[{args.label}] {sampler_path}: {len(env.datasets['eval'])} questions x {args.rollouts} rollouts, "
          f"hide_observations={args.hide_observations}, tool_format={tool_format}")

    # Rollouts not already in the output file
    records = []
    if os.path.exists(out_path):
        with open(out_path) as file:
            records = [json.loads(line) for line in file]
    done = {(r["sample_id"], r["rollout_id"]) for r in records}
    num_questions = min(len(env.datasets["eval"]), args.limit or 10**9)
    todo = [(i, j) for i in range(num_questions) for j in range(args.rollouts) if (i, j) not in done]
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(run_rollout, get_env, llm, system_prompt, i, j, args): (i, j) for i, j in todo}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                record = future.result()
            except Exception as error:  # noqa: BLE001 -- one failed rollout must not stop the eval
                print(f"rollout {futures[future]} failed: {type(error).__name__}: {error}")
                continue
            record["sampler_path"] = sampler_path
            record["hide_observations"] = args.hide_observations
            record["hide_thoughts"] = args.hide_thoughts
            record["format_hint"] = args.format_hint
            record["judge_model"] = args.judge_model
            with lock, open(out_path, "a") as file:
                file.write(json.dumps(record) + "\n")
            records.append(record)
            print(f"  {n}/{len(todo)}: question {record['sample_id']} rollout {record['rollout_id']}: "
                  f"correct {record['correct']:.0f}, {record['num_turns']} turns, {record['stop']}")
    print_summary([r for r in records if r["sample_id"] < num_questions], args.label)


if __name__ == "__main__":
    main()
