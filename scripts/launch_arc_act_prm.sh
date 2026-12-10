#!/bin/bash
# Usage: scripts/launch_arc_act_prm.sh <G|F> [name]
#
# Trains Act-PRM (G) or actions-only SFT (F) on the human ARC-AGI-3 level-1 traces, on hazy1 from the
# act-prm-blog-tinker clone. The free tier serves about 2 training clients at once, so we wait until
# fewer than 2 training runs (insurance `main_tinker.py` or ARC `arc_act_prm_train.py`) are running on
# this node. F also waits for G to start first, so the first free slot goes to G.
cd /scr/mzhang/projects/act-prm-blog-tinker || exit 1
MODE=$1
NAME=${2:-arc_${MODE}_100}
mkdir -p runs/arc_act_prm
count_runs() { pgrep -fc "python (main_tinker.py|scripts/arc_act_prm_train.py)"; }
while true; do
  RUNNING=$(count_runs)
  if [ "$MODE" = F ] && ! pgrep -f "arc_act_prm_train.py --mode G" > /dev/null; then
    RUNNING=99  # Let G take the first free slot
  fi
  if [ "$RUNNING" -lt 2 ]; then break; fi
  echo "$(date '+%F %T') waiting for a free training slot ($RUNNING running)"
  sleep 300
done
echo "$(date '+%F %T') starting $NAME"
WANDB_MODE=offline .venv-tinker/bin/python scripts/arc_act_prm_train.py --mode "$MODE" --name "$NAME" --num_batches 100 \
  > "runs/arc_act_prm/$NAME.log" 2>&1
echo "$NAME exited with code $?"
