#!/bin/bash
# Full experiment run: E1, E2, E3 sequentially (25 epochs max, early stop patience 8).
# Checkpoints saved per epoch; re-running this script with --resume continues
# any unfinished experiment instead of restarting it.
cd "$(dirname "$0")/.." || exit 1
LOG=results/run.log
mkdir -p results weights
{
  echo "=== run started $(date -u +%FT%TZ) ==="
  for EXP in E1 E2 E3; do
    if [ -f "weights/${EXP}_best.pth" ] && [ -f "results/${EXP}/train_meta.json" ]; then
      echo "=== $EXP already complete, skipping ==="
      continue
    fi
    echo "=== training $EXP $(date -u +%FT%TZ) ==="
    ./venv/bin/python code/train.py --exp "$EXP" --epochs 25 --patience 8 --resume
    echo "=== $EXP exit code $? $(date -u +%FT%TZ) ==="
  done
  echo "=== all training done $(date -u +%FT%TZ) ==="
  ./venv/bin/python code/evaluate.py --exps E1 E2 E3
  echo "=== evaluation exit code $? ==="
} 2>&1 | tee "$LOG"
