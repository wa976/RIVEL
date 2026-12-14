#!/usr/bin/env bash
# Retrain the model variants reported in the paper (three seeds each).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Table 3: cumulative component ablation (Stage 4 is the full model).
for stage in 1 2 3; do
  RIVEL_MAX_STAGE="$stage" bash train.sh "ladder/stage$stage"
done

# Section 5.3: segment-wise linear head and segment-wise nonlinear control.
RIVEL_DECODER=linear bash train.sh linear_head
RIVEL_DECODER=segment_mlp bash train.sh segment_mlp

# Appendix B: decoder input ablation.
for group in target_only rival_only context_only target_rival target_context rival_context; do
  RIVEL_DECODER_INPUT="$group" bash train.sh "decoder_input/$group"
done

# Appendix I: Stage 4 trained with non-oracle targets.
export RIVEL_SKIP_NONFINITE=1
RIVEL_TARGET_MODE=retrieved bash train.sh target_retrieved
RIVEL_TARGET_MODE=mixed:0.5 bash train.sh target_mixed
RIVEL_TARGET_MODE=sched:1.0 bash train.sh target_sched
RIVEL_TARGET_MODE=perturb:0.2 bash train.sh target_perturb
