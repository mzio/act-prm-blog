"""
Train Inkling-2-Mini (Tinker, free tier) on human ARC-AGI-3 level traces: Act-PRM (G) or behavioral cloning (F)

- G: Act-PRM with reflect thoughts kept in context, trained jointly (`train_targets: both`): per
  human action, 4 thoughts from the action-first prompt, EM weights from p(action | state, thought),
  datums A (thought + action | state) and B (thought | action-first prompt)
- F: behavioral cloning (next-action SFT), (action | state) with advantage 1
The data: every level the humans completed, of the train games; each level is its own episode
(context from the level's first frame). The 8 test games (all their levels) are held out.
Both use the v10 context (current + previous frame images, no text grid, effort 0.3), native tool
calls, and importance-sampling loss (ratio 1 at the start: the old logprobs come from the same weights).

Every `--eval_every` steps (and at step 0), we teacher-force held-out human playthroughs of the test
games (the median-length one of each, first `--eval_max_actions` actions) and score the action
tokens with no thought, and after the turn the checkpoint writes freely from the standard generation
prompt: its thinking and commentary, if any, before its own call (`arc.eval_env`; with
`--state_source traces`, after a forced thought: `arc.eval_trace`). We also log how often each turn
thinks, comments, and calls (`pattern/*`). Every `--rollout_every` steps, a
background thread plays `--rollout_games` (default: the test games), one try per level, levels in
order until one fails.

Outputs in `--log_dir/<name>/`: metrics.jsonl (per step), eval.jsonl, rollouts.jsonl,
generations.jsonl (G's thoughts and weights), checkpoints.jsonl (sampler paths).

Usage:
    .venv-tinker/bin/python scripts/arc_act_prm_train.py --mode G --name G_arc --num_batches 100
"""

import argparse
import json
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import tinker
from dotenv import load_dotenv

from act_prm.environments.arc_agi3.human_traces import TEST_GAMES, get_splits, load_traces
from act_prm.generator.act_prm.arc import (ArcActPrmLLM, e_step_env, e_step_trace, eval_env, eval_trace, sft_env, names_action, play_game, sft_trace, summarize_eval,
                                       uses_schema_names, WEIGHTINGS)
from act_prm.trainer.trainers.tinker import get_client

logger = logging.getLogger("arc_act_prm")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--mode", choices=["G", "F"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--traces", default="data/arc_human_traces/levels.jsonl")
    parser.add_argument("--max_train_actions", type=int, default=100, help="Longest train segment (actions)")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_batches", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4, help="Human traces per step")
    parser.add_argument("--group_size", type=int, default=4, help="Thoughts per human action (G)")
    parser.add_argument("--thought_style", choices=["tagged", "commentary", "thinking"], default="commentary",
                        help="A thought as a <thought> text, untagged commentary, or the native thinking")
    parser.add_argument("--max_thought_tokens", type=int, default=96)
    parser.add_argument("--weighting", choices=list(WEIGHTINGS), default="penalty",
                        help="How the E-step weighs a group's thoughts: the per-token mean p(a | s, z) minus a length "
                             "penalty (penalty), the joint p(a | s, z) (joint), or importance weights for the posterior "
                             "p(z | s, a): p(z | s) p(a | s, z) / q(z | s, a) (importance). With --state_source env")
    parser.add_argument("--iw_temperature", type=float, default=1.0,
                        help="With --weighting importance: divide the log weights by this (1: the exact weights)")
    parser.add_argument("--state_source", choices=["traces", "env"], default="env",
                        help="Samples: whole human playthroughs walked level by level through the simple ARC env, with "
                             "each action its own tool (env: AsyncActPrmEnvWithBaseEnv over ArcAgi3SimpleEnv), or level "
                             "segments from the stored traces, with the older game_action tool (traces)")
    parser.add_argument("--eval_max_actions", type=int, default=75,
                        help="With --state_source env: most actions scored per eval playthrough (one per test game)")
    parser.add_argument("--env_config", default="configs/environments/act_prm/arc_agi3_simple.yaml")
    parser.add_argument("--max_demo_levels", type=int, default=None,
                        help="With --state_source env: keep at most each playthrough's first this many levels (1: level 1 only)")
    parser.add_argument("--max_demo_actions", type=int, default=None,
                        help="With --state_source env: cut each playthrough at a level boundary to at most this many "
                             "actions (default: no cut, every level the human completed)")
    parser.add_argument("--action_note", action=argparse.BooleanOptionalAction, default=True,
                        help="Ask for first-person commentary that says what the next action does and why, without tool names (--no-action_note: off)")
    parser.add_argument("--datums_per_call", type=int, default=64)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--eval_max_steps", type=int, default=30, help="Most actions scored per eval trace")
    parser.add_argument("--rollout_every", type=int, default=25)
    parser.add_argument("--rollout_games", nargs="*", default=None, help="Default: the 8 test games")
    parser.add_argument("--rollout_max_levels", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_dir", default="runs/arc_act_prm")
    return parser.parse_args()


def append_jsonl(path: str, record: dict[str, Any]) -> None:
    with open(path, "a") as file:
        file.write(json.dumps(record) + "\n")


def skip_on_error(fn: Any, what: str) -> Any:
    """
    Wrap `fn(trace)` so a failure (e.g., Tinker requests that time out after their retries) skips
    the trace and logs it, instead of ending the run.
    """
    def wrapped(trace: Any) -> Any:
        try:
            return fn(trace)
        except Exception as error:
            logger.warning("Skipping %s of %s/L%d/%s: %r", what, trace.game, trace.level + 1, trace.guid[:8], error)
            return []
    return wrapped


def run_eval_env(llm: ArcActPrmLLM, eval_env_: Any, eval_ids: list[int], step: int, args: argparse.Namespace,
                 out_dir: str) -> dict[str, float]:
    """
    Teacher-force the eval playthroughs (one per test game) in the Act-PRM env with the current
    weights; log the means, overall and per level.
    """
    start = time.time()
    demos = [eval_env_.datasets["test"][i] for i in eval_ids]

    def score(i: int) -> list[dict[str, Any]]:
        try:
            return eval_env(llm, eval_env_, i, max_actions=args.eval_max_actions)
        except Exception as error:
            logger.warning("Skipping the eval of %s: %r", eval_env_.datasets["test"][i]["game"], error)
            return []

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(score, eval_ids))
    rows = [r for rs in results for r in rs]
    metrics: dict[str, float] = {f"test/{k}": v for k, v in summarize_eval(rows).items()}
    for level in sorted({r["level"] for r in rows}):
        metrics.update({f"test_L{level + 1}/{k}": v for k, v in summarize_eval([r for r in rows if r["level"] == level]).items()})
    for demo, demo_rows in zip(demos, results):
        append_jsonl(os.path.join(out_dir, "eval_rows.jsonl"), {"step": step, "game": demo["game"], "guid": demo["guid"],
                                                                "rows": demo_rows})
    metrics["eval/seconds"] = round(time.time() - start, 1)
    append_jsonl(os.path.join(out_dir, "eval.jsonl"), {"step": step, **metrics})
    logger.info("Step %d eval: %s", step, {k: round(v, 3) for k, v in metrics.items()})
    return metrics


def run_eval(llm: ArcActPrmLLM, splits: dict[str, list], step: int, args: argparse.Namespace, out_dir: str) -> dict[str, float]:
    """
    Teacher-force the held-out test-game segments with the current weights; log the means, overall
    and per level.
    """
    start = time.time()
    traces = splits["eval"]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(skip_on_error(lambda t: eval_trace(llm, t, max_steps=args.eval_max_steps,
                                                                   max_thought_tokens=args.max_thought_tokens), "the eval"), traces))
    metrics: dict[str, float] = {f"test/{k}": v for k, v in summarize_eval([r for rs in results for r in rs]).items()}
    for level in sorted({t.level for t in traces}):
        rows = [r for t, rs in zip(traces, results) if t.level == level for r in rs]
        metrics.update({f"test_L{level + 1}/{k}": v for k, v in summarize_eval(rows).items()})
    for trace, rows in zip(traces, results):
        append_jsonl(os.path.join(out_dir, "eval_rows.jsonl"), {"step": step, "game": trace.game, "level": trace.level,
                                                                "guid": trace.guid, "rows": rows})
    metrics["eval/seconds"] = round(time.time() - start, 1)
    append_jsonl(os.path.join(out_dir, "eval.jsonl"), {"step": step, **metrics})
    logger.info("Step %d eval: %s", step, {k: round(v, 3) for k, v in metrics.items()})
    return metrics


def run_rollouts(sampler_path: str, step: int, games: list[str], args: argparse.Namespace, out_dir: str) -> None:
    """
    Play each game with a saved checkpoint, one try per level (run in a background thread).
    """
    llm = ArcActPrmLLM(args.model, thought_style=args.thought_style, action_note=args.action_note, action_format="tools")
    llm.set_sampling_client(tinker.ServiceClient().create_sampling_client(model_path=sampler_path))
    llm.warm_up()

    def play(game: str) -> dict[str, Any]:
        try:
            return play_game(llm, game, max_levels=args.rollout_max_levels)
        except Exception as error:  # A failed rollout must not stop training
            return {"game": game, "error": repr(error)[:300]}

    with ThreadPoolExecutor(len(games)) as pool:
        results = list(pool.map(play, games))
    for result in results:
        append_jsonl(os.path.join(out_dir, "rollouts.jsonl"), {"step": step, "sampler_path": sampler_path,
                                                               "split": "test" if result["game"] in TEST_GAMES else "train", **result})
    logger.info("Step %d rollouts: levels solved %s", step, {r["game"]: r.get("levels_solved", r.get("error")) for r in results})


def main() -> None:
    args = get_args()
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for name in ("httpx", "tinker", "arc_agi", "act_prm.environments.arc_agi3", "pyqwest", "PIL"):
        logging.getLogger(name).setLevel(logging.WARNING)
    random.seed(args.seed)
    out_dir = os.path.join(args.log_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.json"), "w") as file:
        json.dump(vars(args), file, indent=2)

    splits = get_splits(load_traces(args.traces), seed=args.seed, max_train_actions=args.max_train_actions)
    train = splits["train"]
    games = args.rollout_games or TEST_GAMES
    act_prm_env = None
    if args.state_source == "env":  # Samples are whole human playthroughs, walked level by level
        from types import SimpleNamespace

        from omegaconf import OmegaConf

        from act_prm.environments import load_env

        env_cfg = OmegaConf.load(args.env_config)
        env_cfg.thought_style = args.thought_style
        env_cfg.demonstrations.max_actions = args.max_demo_actions
        env_cfg.demonstrations.max_levels = args.max_demo_levels
        act_prm_env = load_env(**env_cfg)
        train = [SimpleNamespace(game=d["game"], guid=d["guid"], level=0, index=i, actions=[a for e in d["episodes"] for a in e])
                 for i, d in enumerate(act_prm_env.datasets["train"])]
        env_cfg.split = "test"  # The eval walks test-game playthroughs in its own Act-PRM env
        act_prm_eval_env = load_env(**env_cfg)
        eval_ids = []  # One playthrough per test game: the one of median length
        for game in sorted({d["game"] for d in act_prm_eval_env.datasets["test"]}):
            ids = sorted((sum(map(len, d["episodes"])), i) for i, d in enumerate(act_prm_eval_env.datasets["test"]) if d["game"] == game)
            eval_ids.append(ids[len(ids) // 2][1])
    logger.info("%d train samples (%d actions, %d games); %d test segments, %d in the eval; rollout games %s",
                len(train), sum(len(t.actions) for t in train), len({t.game for t in train}), len(splits["test"]),
                len(splits["eval"]), games)

    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(base_model=args.model, rank=args.lora_rank)
    llm = ArcActPrmLLM(args.model, thought_style=args.thought_style, action_note=args.action_note,
                       action_format="tools" if act_prm_env is not None else "game_action")
    llm.set_sampling_client(get_client(training_client.save_weights_and_get_sampling_client()))
    logger.info("Sampler ready after %.0f s", llm.warm_up())
    threads: list[threading.Thread] = []

    order: list[int] = []
    for step in range(args.num_batches + 1):
        if step % args.eval_every == 0:
            if act_prm_env is not None:
                run_eval_env(llm, act_prm_eval_env, eval_ids, step, args, out_dir)
            else:
                run_eval(llm, splits, step, args, out_dir)
        if step % args.save_every == 0 or step == args.num_batches:
            path = training_client.save_weights_for_sampler(name=f"{args.name}_step_{step:04d}").result().path
            append_jsonl(os.path.join(out_dir, "checkpoints.jsonl"), {"step": step, "sampler_path": path})
            if args.rollout_every and step % args.rollout_every == 0:
                thread = threading.Thread(target=run_rollouts, args=(path, step, games, args, out_dir), daemon=False)
                thread.start()
                threads.append(thread)
        if step == args.num_batches:
            break

        # E-step (G) or SFT targets (F) for this step's traces
        start = time.time()
        if len(order) < args.batch_size:
            order += random.sample(range(len(train)), len(train))
        batch = [train[i] for i in order[:args.batch_size]]
        order = order[args.batch_size:]
        if args.mode == "F" and act_prm_env is not None:
            fn = lambda t: sft_env(llm, act_prm_env, t.index)  # noqa: E731
        elif args.mode == "F":
            fn = lambda t: sft_trace(llm, t)  # noqa: E731
        elif act_prm_env is not None:  # Walk the simple env along a human playthrough
            fn = lambda t: e_step_env(llm, act_prm_env, t.index, group_size=args.group_size,  # noqa: E731
                                      max_thought_tokens=args.max_thought_tokens, weighting=args.weighting,
                                      iw_temperature=args.iw_temperature)
        else:
            fn = lambda t: e_step_trace(llm, t, group_size=args.group_size, max_thought_tokens=args.max_thought_tokens)  # noqa: E731
        with ThreadPoolExecutor(args.workers) as pool:
            records = list(pool.map(skip_on_error(fn, "the E-step" if args.mode == "G" else "the SFT datums"), batch))
        e_seconds = time.time() - start
        datums = [d for recs in records for r in recs for d in r.datums]
        if not datums:
            logger.warning("Step %d: every trace failed; skipping the update", step + 1)
            continue

        # M-step: one optimizer step over every datum
        start = time.time()
        losses = []
        for i in range(0, len(datums), args.datums_per_call):
            output = training_client.forward_backward(datums[i:i + args.datums_per_call], loss_fn="importance_sampling").result()
            losses.append(float((getattr(output, "metrics", None) or {}).get("loss:sum", 0.0)))
        training_client.optim_step(tinker.AdamParams(learning_rate=args.learning_rate)).result()
        llm.set_sampling_client(get_client(training_client.save_weights_and_get_sampling_client()))
        warm_seconds = llm.warm_up()  # Load the new sampler before the next E-step

        steps = [r for recs in records for r in recs]
        metrics: dict[str, Any] = {"step": step + 1, "traces": [f"{t.game}/L{t.level + 1}/{t.guid[:8]}" for t in batch],
                                   "actions": len(steps), "datums": len(datums), "loss_sum": float(np.sum(losses)),
                                   "e_seconds": round(e_seconds, 1), "m_seconds": round(time.time() - start - warm_seconds, 1),
                                   "warm_seconds": round(warm_seconds, 1)}
        if args.mode == "G":
            metrics.update({
                "likelihood_mean": float(np.mean([np.mean(r.likelihoods) for r in steps])),
                "likelihood_best": float(np.mean([max(r.likelihoods) for r in steps])),
                "weight_max": float(np.mean([max(r.weights) for r in steps])),
                "weight_ess": float(np.mean([1.0 / np.sum(np.square(r.weights)) for r in steps])),
                "p_action_joint": float(np.mean([np.exp(x) for r in steps for x in r.log_p_action])),
                "p_action_joint_best": float(np.mean([np.exp(r.log_p_action[r.best]) for r in steps])),
                "names_action": float(np.mean([names_action(z, r.action) for r in steps for z in r.thoughts])),
                "best_names_action": float(np.mean([names_action(r.thoughts[r.best], r.action) for r in steps])),
                "schema_names": float(np.mean([uses_schema_names(z) for r in steps for z in r.thoughts])),
            })
            for trace, recs in zip(batch, records):
                for r in recs:
                    append_jsonl(os.path.join(out_dir, "generations.jsonl"), {
                        "step": step + 1, "game": trace.game, "level": trace.level if r.level is None else r.level,
                        "guid": trace.guid, "t": r.t, "action": r.action,
                        "thoughts": r.thoughts, "likelihoods": r.likelihoods, "rewards": r.rewards,
                        "weights": r.weights, "best": r.best, "log_p_action": r.log_p_action,
                        "log_p_thought": r.log_p_thought, "log_q_thought": r.log_q_thought})
        else:
            metrics["likelihood_mean"] = float(np.mean([r.no_thought_likelihood for r in steps]))
        append_jsonl(os.path.join(out_dir, "metrics.jsonl"), metrics)
        logger.info("Step %d: %s", step + 1, {k: v for k, v in metrics.items() if k != "traces"})

    for thread in threads:
        thread.join()
    logger.info("Done")


if __name__ == "__main__":
    main()
