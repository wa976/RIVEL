#!/usr/bin/env bash
# Train one run with the paper seeds and settings.
#   bash scripts/train.sh                 # RIVEL -> checkpoints/rivel/seed{123,456,789}
#   RIVEL_DECODER=linear bash scripts/train.sh linear_head
# RIVEL_* options set in the environment are saved with each checkpoint and
# restored by rivel/evaluate.py.
set -euo pipefail

name="${1:-rivel}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ckpt_root="${RIVEL_CKPT_ROOT:-$root/checkpoints}"

cd "$root/rivel"
for seed in ${SEEDS:-123 456 789}; do
  python train.py --seed "$seed" --snapshot_pref "$ckpt_root/$name/seed$seed"
done
