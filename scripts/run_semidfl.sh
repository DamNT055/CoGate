#!/usr/bin/env bash
# One run of the SemiDFL baseline (the SemiDFL rows of the main grid and the topology table).
#
#   bash scripts/run_semidfl.sh TASK ALPHA RATIO SEED [VARIANT]
#
#   VARIANT  full (default) | topo3 | topo4 | topo5 | diag | cost
#
# Same partitions, seeds, budget, schedule and evaluator as CoGate. The baseline keeps its own
# aggregation rule, loss weights and pseudo-label schedule; the two training details shared by
# both methods (gradient-norm clipping at 1, loss divided by the base batch size) are in the code.
set -euo pipefail
cd "$(dirname "$0")/.."

TASK="${1:?task: mnist | fashion | cifar10}"
ALPHA="${2:?alpha: 100 | 0.1}"
RATIO="${3:?label ratio in percent}"
SEED="${4:?seed}"
VARIANT="${5:-full}"
PY="${PYTHON:-python}"
ROUNDS="${ROUNDS:-500}"

MODEL=cnn;  [ "$TASK" = cifar10 ] && MODEL=resnet18
ITER=50;    [ "$TASK" = mnist ] && ITER=25

case "$VARIANT" in
  full)  VFLAGS="" ;;
  topo3) VFLAGS="--topology 3" ;;
  topo4) VFLAGS="--topology 4" ;;
  topo5) VFLAGS="--topology 5" ;;
  diag)  VFLAGS="--diag_jsonl true" ;;
  cost)  VFLAGS="--cost_benchmark true"; ROUNDS=50 ;;
  *) echo "unknown variant: $VARIANT"; exit 2 ;;
esac

OUT="${OUT_ROOT:-runs}/semidfl_${TASK}_a${ALPHA}_r${RATIO}_s${SEED}_${VARIANT}"
mkdir -p "$OUT/logs"

ROOT="$(pwd -W 2>/dev/null || pwd)"                  # Windows form of the path under Git Bash
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SEMI_DFL_NUM_PROCESSES=1
export SEMI_DFL_DIAG_PATH="$OUT/diag.jsonl"

CKPT=(); TEE=()
if [ -n "${CKPT_EVERY:-}" ]; then
  CKPT=(--ckpt_dir "$OUT/ckpt" --ckpt_every "$CKPT_EVERY")
  ls "$OUT"/ckpt/round_*/COMPLETE.json > /dev/null 2>&1 && TEE=(-a)
fi

# shellcheck disable=SC2086
"$PY" main.py --method semidfl --task "$TASK" --model "$MODEL" \
  --label_ratio "$RATIO" --non_iid_alpha "$ALPHA" --seed "$SEED" \
  --epoch_iteration_num "$ITER" --round_num "$ROUNDS" \
  $VFLAGS ${CKPT[@]+"${CKPT[@]}"} ${EXTRA_FLAGS:-} \
  --log_dir "$OUT/logs" 2>&1 | tee ${TEE[@]+"${TEE[@]}"} "$OUT/stdout.log"

RC=${PIPESTATUS[0]}
[ "$RC" = 0 ] || exit "$RC"
"$PY" scripts/metric.py "$OUT/stdout.log" || true
