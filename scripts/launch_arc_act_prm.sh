#!/bin/bash
# Usage: scripts/launch_arc_act_prm.sh <G|F> [name] [extra args...]
#
# Trains Act-PRM (G) or behavioral cloning (F) on the human ARC-AGI-3 level traces, on hazy1 from the
# act-prm-blog-tinker clone, for 100 steps. Logs to runs/arc_act_prm/<name>.log.
cd /scr/mzhang/projects/act-prm-blog-tinker || exit 1
MODE=$1
NAME=${2:-arc_levels_${MODE}_100}
shift $(( $# < 2 ? $# : 2 ))
mkdir -p runs/arc_act_prm
echo "$(date '+%F %T') starting $NAME"
WANDB_MODE=offline .venv-tinker/bin/python scripts/arc_act_prm_train.py --mode "$MODE" --name "$NAME" --num_batches 100 "$@" \
  > "runs/arc_act_prm/$NAME.log" 2>&1
echo "$NAME exited with code $?"
