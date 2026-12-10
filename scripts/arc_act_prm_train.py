"""
Train Inkling-2-Mini (Tinker, free tier) on human ARC-AGI-3 level-1 traces: Act-PRM (G) or actions-only SFT (F)

- G: Act-PRM with reflect thoughts kept in context, trained jointly (`train_targets: both`): per
  human action, 4 thoughts from the action-first prompt, EM weights from p(action | state, thought),
  datums A (thought + action | state) and B (thought | action-first prompt)
- F: next-action SFT, (action | state) with advantage 1
Both use the v10 context (current + previous frame images, no text grid, effort 0.3), native tool
calls, and importance-sampling loss (ratio 1 at the start: the old logprobs come from the same weights).

Every `--eval_every` steps (and at step 0), we teacher-force the held-out human traces and score the
action tokens with no thought and after the checkpoint's own thought (`act_prm_arc.eval_trace`).
Every `--rollout_every` steps, a background thread plays one try at level 1 of `--rollout_games`.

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

from act_prm.arc.act_prm_arc import e_step_trace, eval_trace, sft_trace, summarize_eval
from act_prm.arc.human_traces import TEST_GAMES, get_splits, load_traces
from act_prm.arc.policy import ArcPolicy
from act_prm.arc.rollout import play_level1
from act_prm.trainer.trainers.tinker import get_client

logger = logging.getLogger("arc_act_prm")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--mode", choices=["G", "F"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--traces", default="data/arc_human_traces/level1.jsonl")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_batches", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4, help="Human traces per step")
    parser.add_argument("--group_size", type=int, default=4, help="Thoughts per human action (G)")
    parser.add_argument("--datums_per_call", type=int, default=64)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--eval_max_steps", type=int, default=30, help="Most actions scored per eval trace")
    parser.add_argument("--rollout_every", type=int, default=25)
    parser.add_argument("--rollout_games", nargs="*", default=None, help="Default: the 8 test games and 8 train games")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_dir", default="runs/arc_act_prm")
    return parser.parse_args()


def append_jsonl(path: str, record: dict[str, Any]) -> None:
    with open(path, "a") as file:
        file.write(json.dumps(record) + "\n")


def run_eval(policy: ArcPolicy, splits: dict[str, list], step: int, args: argparse.Namespace, out_dir: str) -> dict[str, float]:
    """
    Teacher-force the held-out traces with the current weights; log per-split means.
    """
    start = time.time()
    traces = [(name, t) for name in ("eval_seen", "eval_unseen") for t in splits[name]]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda nt: eval_trace(policy, nt[1], max_steps=args.eval_max_steps,
                                                      thoughts_in_context=args.mode == "G"), traces))
    metrics: dict[str, float] = {}
    for name in ("eval_seen", "eval_unseen"):
        rows = [r for (n, _), rs in zip(traces, results) for r in rs if n == name]
        metrics.update({f"{name}/{k}": v for k, v in summarize_eval(rows).items()})
    for (name, trace), rows in zip(traces, results):
        append_jsonl(os.path.join(out_dir, "eval_rows.jsonl"), {"step": step, "split": name, "game": trace.game,
                                                                "guid": trace.guid, "rows": rows})
    metrics["eval/seconds"] = round(time.time() - start, 1)
    append_jsonl(os.path.join(out_dir, "eval.jsonl"), {"step": step, **metrics})
    logger.info("Step %d eval: %s", step, {k: round(v, 3) for k, v in metrics.items()})
    return metrics


def run_rollouts(sampler_path: str, step: int, games: list[str], args: argparse.Namespace, out_dir: str) -> None:
    """
    Play one try at level 1 of each game with a saved checkpoint (run in a background thread).
    """
    policy = ArcPolicy(args.model)
    policy.set_sampling_client(tinker.ServiceClient().create_sampling_client(model_path=sampler_path))

    def play(game: str) -> dict[str, Any]:
        try:
            return play_level1(policy, game)
        except Exception as error:  # A failed rollout must not stop training
            return {"game": game, "error": repr(error)[:300]}

    with ThreadPoolExecutor(len(games)) as pool:
        results = list(pool.map(play, games))
    for result in results:
        append_jsonl(os.path.join(out_dir, "rollouts.jsonl"), {"step": step, "sampler_path": sampler_path,
                                                               "split": "unseen" if result["game"] in TEST_GAMES else "seen", **result})
    solved = [r.get("solved", False) for r in results]
    logger.info("Step %d rollouts: %d / %d solved", step, sum(solved), len(solved))


def main() -> None:
    args = get_args()
    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for name in ("httpx", "tinker", "arc_agi", "act_prm.arc", "pyqwest"):
        logging.getLogger(name).setLevel(logging.WARNING)
    random.seed(args.seed)
    out_dir = os.path.join(args.log_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.json"), "w") as file:
        json.dump(vars(args), file, indent=2)

    splits = get_splits(load_traces(args.traces), seed=args.seed)
    train = splits["train"]
    games = args.rollout_games or (TEST_GAMES + sorted({t.game for t in splits["eval_seen"]})[:8])
    logger.info("%d train traces (%d actions); eval: %d seen-game, %d unseen-game traces; rollout games %s",
                len(train), sum(len(t.actions) for t in train), len(splits["eval_seen"]), len(splits["eval_unseen"]), games)

    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(base_model=args.model, rank=args.lora_rank)
    policy = ArcPolicy(args.model)
    policy.set_sampling_client(get_client(training_client.save_weights_and_get_sampling_client()))
    threads: list[threading.Thread] = []

    order: list[int] = []
    for step in range(args.num_batches + 1):
        if step % args.eval_every == 0:
            run_eval(policy, splits, step, args, out_dir)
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
        fn = (lambda t: e_step_trace(policy, t, group_size=args.group_size)) if args.mode == "G" else (lambda t: sft_trace(policy, t))
        with ThreadPoolExecutor(args.workers) as pool:
            records = list(pool.map(fn, batch))
        e_seconds = time.time() - start
        datums = [d for recs in records for r in recs for d in r.datums]

        # M-step: one optimizer step over every datum
        start = time.time()
        losses = []
        for i in range(0, len(datums), args.datums_per_call):
            output = training_client.forward_backward(datums[i:i + args.datums_per_call], loss_fn="importance_sampling").result()
            losses.append(float((getattr(output, "metrics", None) or {}).get("loss:sum", 0.0)))
        training_client.optim_step(tinker.AdamParams(learning_rate=args.learning_rate)).result()
        policy.set_sampling_client(get_client(training_client.save_weights_and_get_sampling_client()))

        steps = [r for recs in records for r in recs]
        metrics: dict[str, Any] = {"step": step + 1, "traces": [f"{t.game}/{t.guid[:8]}" for t in batch],
                                   "actions": len(steps), "datums": len(datums), "loss_sum": float(np.sum(losses)),
                                   "e_seconds": round(e_seconds, 1), "m_seconds": round(time.time() - start, 1)}
        if args.mode == "G":
            metrics.update({
                "likelihood_mean": float(np.mean([np.mean(r.likelihoods) for r in steps])),
                "likelihood_best": float(np.mean([max(r.likelihoods) for r in steps])),
                "weight_max": float(np.mean([max(r.weights) for r in steps])),
            })
            for trace, recs in zip(batch, records):
                for r in recs:
                    append_jsonl(os.path.join(out_dir, "generations.jsonl"), {
                        "step": step + 1, "game": trace.game, "guid": trace.guid, "t": r.t, "action": r.action,
                        "thoughts": r.thoughts, "likelihoods": r.likelihoods, "rewards": r.rewards,
                        "weights": r.weights, "best": r.best})
        else:
            metrics["likelihood_mean"] = float(np.mean([r.no_thought_likelihood for r in steps]))
        append_jsonl(os.path.join(out_dir, "metrics.jsonl"), metrics)
        logger.info("Step %d: %s", step + 1, {k: v for k, v in metrics.items() if k != "traces"})

    for thread in threads:
        thread.join()
    logger.info("Done")


if __name__ == "__main__":
    main()
