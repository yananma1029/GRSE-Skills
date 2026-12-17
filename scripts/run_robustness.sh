#!/usr/bin/env bash
# Robustness study (paper tables tab:robustness and tab:credit-planted; LoCoMo single-hop, Qwen3.8 actor).
# Both methods start from the same corrupt library (configs/grse/robustness/seeds/generic): one
# hand-written, task-generic helpful skill and four planted harmful or irrelevant skills (the
# kind of each is listed in its manifest.json). Three runs per method (--seeds, default 42 43 44).
#   eval_seeds  greedy test score of the corrupt start library and of its helpful skill alone
#   grse        GRSE (configs/grse/robustness/cat4_grse.json)
#   maskills    MASkills
#
#   bash scripts/run_robustness.sh --jobs "eval_seeds grse maskills"
#   python analysis/robustness.py                     # credit of the planted skills
#
# GRSE runs: experiments/grpo/runs/; MASkills runs: experiments/runs/; reference scores:
# experiments/eval/locomo_cat4_robust_temp0.json. Per-iteration skill utilities are stored in
# each run's checkpoints/iter_*/agent_*/skill_library.json.

source "$(dirname "$0")/common.sh"
JOBS="eval_seeds grse maskills"; SEEDS="42 43 44"; SMOKE=0
SEED_ROOT=configs/grse/robustness/seeds
while [ $# -gt 0 ]; do
  case $1 in
    --jobs) JOBS=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
check_server "$QWEN_URL"
QWEN=$(llm_config qwen)
SMK=$([ "$SMOKE" = 1 ] && echo _smoke)

case " $JOBS " in *" eval_seeds "*)
  run "robust_eval_seeds$SMK.out" \
    python -m GRSE.evaluate --config "$(run_config configs/grse/locomo/cat4_grse.json 42 qwen "$SMOKE")" \
      --temperature 0 --library "generic_start=$SEED_ROOT/generic/grpo" \
      --library "helpful_only=$SEED_ROOT/generic_helpful_only" \
      --out "experiments/eval/locomo_cat4_robust_temp0$SMK.json" ;;
esac

for seed in $SEEDS; do
  for job in $JOBS; do
    case $job in
      grse)
        run "robust_grse_s$seed$SMK.out" \
          python -m GRSE.train --config "$(run_config configs/grse/robustness/cat4_grse.json "$seed" qwen "$SMOKE")" \
            --init-skills "$SEED_ROOT/generic/grpo" ;;
      maskills)
        size=(--iters 5)
        [ "$SMOKE" = 1 ] && size=(--iters 1 --train-per-iter 2 --n-val 2 --n-test 3)
        run "robust_maskills_s$seed$SMK.out" \
          python scripts/train_locomo_format_repair.py --category 4 "${size[@]}" \
            --init-skills "$SEED_ROOT/generic/maskills" \
            --actor-model "$QWEN" --optimizer-model "$QWEN" --gate-tolerance 0.02 \
            --exp-tag "robust_r$((seed - 41))$SMK" ;;
      eval_seeds) ;;
      *) echo "unknown job $job" ;;
    esac
  done
done
echo "$(date '+%F %T') all done"
