"""
Replay every human level-1 segment of the public games through ArcAgi3Env (v10 framing), and save them

Usage:
    .venv-tinker/bin/python scripts/arc_build_human_traces.py --out data/arc_human_traces/level1.jsonl
"""

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor

from act_prm.arc.human_traces import DATASET_DIR, build_traces, fits_single_try, is_valid, save_traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/arc_human_traces/level1.jsonl")
    parser.add_argument("--dataset_dir", default=DATASET_DIR)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    games = sorted(os.listdir(args.dataset_dir))
    with ProcessPoolExecutor(args.workers) as pool:
        traces = [t for chunk in pool.map(build_traces, [[g] for g in games], [args.dataset_dir] * len(games)) for t in chunk]
    save_traces(traces, args.out)
    print(f"{len(traces)} level-1 segments from {len(games)} games -> {args.out}")
    for game in games:
        mine = [t for t in traces if t.game == game]
        valid = [t for t in mine if is_valid(t)]
        single = [t for t in valid if fits_single_try(t)]
        print(f"{game}: {len(mine)} segments, {len(valid)} replay exactly, {len(single)} fit one try "
              f"(baseline {mine[0].baseline if mine else '-'}; lengths {sorted(len(t.actions) for t in single)})")


if __name__ == "__main__":
    main()
