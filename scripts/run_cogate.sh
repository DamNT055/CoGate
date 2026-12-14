#!/usr/bin/env bash
# One CoGate run in the final configuration of the paper.
#
#   bash scripts/run_cogate.sh TASK ALPHA RATIO SEED [VARIANT]
#
#   TASK     mnist | fashion | cifar10
#   ALPHA    Dirichlet concentration: 100 (near IID) or 0.1 (skewed)
#   RATIO    labeled share in percent: 0.5 / 0.1 (MNIST, Fashion-MNIST), 5 / 1 (CIFAR-10)
#   SEED     42, 43 or 44 in the paper
#   VARIANT  full (default) | noteach | pooled | vote50 | nosgm | lamf0 | kd
#            | topo3 | topo4 | topo5 | diag | cost
#
# Example: bash scripts/run_cogate.sh fashion 0.1 0.1 42
# The log goes to $OUT_ROOT/cogate_<task>_a<alpha>_r<ratio>_s<seed>_<variant>/stdout.log
# (OUT_ROOT defaults to runs/), and the reported metric is printed at the end.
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
ITER=50;    [ "$TASK" = mnist ] && ITER=25          # local SGD steps K per round

# Variants: ablations, topologies, mechanism diagnostics and the cost run.
# Their flags come last, so they override the final configuration below.
case "$VARIANT" in
  full)    VFLAGS="" ;;
  noteach) VFLAGS="--teacher_gate false" ;;            # without the teacher vote
  pooled)  VFLAGS="--debias_marginal network" ;;       # pooled divisor instead of client-Bayes
  vote50)  VFLAGS="--teacher_vote_min 0.5" ;;          # half vote instead of unanimity
  nosgm)   VFLAGS="--sgm false" ;;                     # without SGM (SemiDFL's mixing)
  lamf0)   VFLAGS="--sgm_base_weight 0.0" ;;           # SGM without the FDLA base
  kd)      VFLAGS="--neighbor_kd true" ;;              # earlier configuration: neighbor KD
  topo3)   VFLAGS="--topology 3" ;;
  topo4)   VFLAGS="--topology 4 --marginal_relay true" ;;
  topo5)   VFLAGS="--topology 5 --marginal_relay true" ;;
  diag)    VFLAGS="--diag_jsonl true --kappa_probe true" ;;  # per-round mechanism records
  cost)    VFLAGS="--cost_benchmark true"; ROUNDS=50 ;;      # wall clock, 50 rounds
  *) echo "unknown variant: $VARIANT"; exit 2 ;;
esac

OUT="${OUT_ROOT:-runs}/cogate_${TASK}_a${ALPHA}_r${RATIO}_s${SEED}_${VARIANT}"
mkdir -p "$OUT/logs"

ROOT="$(pwd -W 2>/dev/null || pwd)"                  # Windows form of the path under Git Bash
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SEMI_DFL_NUM_PROCESSES=1                      # all clients in one process, as in the paper
export SEMI_DFL_DIAG_PATH="$OUT/diag.jsonl"          # written only by the diag variant

# EXTRA_FLAGS="..." appends options last (e.g. "--stable_run true" for a deterministic run).
# Optional checkpoints for schedulers with a time limit: CKPT_EVERY=10 saves every 10 rounds,
# and rerunning the same command resumes from the last complete checkpoint.
CKPT=(); TEE=()
if [ -n "${CKPT_EVERY:-}" ]; then
  CKPT=(--ckpt_dir "$OUT/ckpt" --ckpt_every "$CKPT_EVERY")
  ls "$OUT"/ckpt/round_*/COMPLETE.json > /dev/null 2>&1 && TEE=(-a)
fi

# Every other setting of the paper is the default in config.py (batch size 10, learning rate 0.05,
# client-Bayes target, SGM with rho = 0.3 and lambda_F = 0.5, ...).
# shellcheck disable=SC2086
"$PY" main.py --method cogate --task "$TASK" --model "$MODEL" \
  --label_ratio "$RATIO" --non_iid_alpha "$ALPHA" --seed "$SEED" \
  --epoch_iteration_num "$ITER" --round_num "$ROUNDS" \
  $VFLAGS ${CKPT[@]+"${CKPT[@]}"} ${EXTRA_FLAGS:-} \
  --log_dir "$OUT/logs" 2>&1 | tee ${TEE[@]+"${TEE[@]}"} "$OUT/stdout.log"

RC=${PIPESTATUS[0]}
[ "$RC" = 0 ] || exit "$RC"
"$PY" scripts/metric.py "$OUT/stdout.log" || true
