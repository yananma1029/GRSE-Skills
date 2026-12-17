#!/usr/bin/env bash
# Ablations (Qwen3.8 actor). GRSE and MASkills rows come from scripts/run_main.sh.
#   percat    fig:ablation and tab:ablation, LoCoMo per category (cat 1-4), three runs (seeds 42 43 44):
#               wo_structure  GRSE w/o structured failure analysis (configs/grse/locomo/cat<c>_grse_wo_structure.json)
#               g1            one rollout per question (configs/grse/ablation/cat<c>_g1.json)
#               indep_credit  G=4 rollouts, each credited on its own (configs/grse/ablation/cat<c>_indep_credit.json)
#               dapo_filter   only groups with differing rewards go to the critic (cat<c>_dapo_filter.json)
#   hotpotqa  G=4 with independent credit on HotpotQA, three runs, scored on the 500 test questions
#   mix       tab:ablation-shared, one library shared by the four LoCoMo categories, one run (seed 42):
#               mix_grse mix_wo_structure mix_g1 mix_dapo_filter mix_with_label mix_maskills
#
#   bash scripts/run_ablation.sh --suites "percat hotpotqa mix"
#   bash scripts/run_ablation.sh --suites percat --variants "g1 indep_credit" --cats "1 2" --seeds 42
#   bash scripts/run_ablation.sh --smoke --suites mix --variants mix_g1
#
# LoCoMo runs test their final library on the test split themselves (per category: that
# category's test questions; mix: all 842). HotpotQA runs are scored into
# experiments/eval/hotpotqa_test500_indep_credit_qwen_s<seed>.json.

source "$(dirname "$0")/common.sh"
SUITES="percat hotpotqa mix"; VARIANTS=""; SEEDS=""; CATS="1 2 3 4"; SMOKE=0
while [ $# -gt 0 ]; do
  case $1 in
    --suites) SUITES=$2; shift 2 ;;
    --variants) VARIANTS=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --cats) CATS=$2; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
check_server "$QWEN_URL"
QWEN=$(llm_config qwen)
SMK=$([ "$SMOKE" = 1 ] && echo _smoke)

# grse_run <log name> <template> <seed>: train GRSE from an empty library
grse_run() {
  run "$1_s$3$SMK.out" python -m GRSE.train --config "$(run_config "$2" "$3" qwen "$SMOKE")" --init-skills empty
}

for suite in $SUITES; do
  case $suite in
    percat)
      for seed in ${SEEDS:-42 43 44}; do
        for v in ${VARIANTS:-wo_structure g1 indep_credit dapo_filter}; do
          for c in $CATS; do
            case $v in
              wo_structure) template=configs/grse/locomo/cat${c}_grse_wo_structure.json ;;
              *) template=configs/grse/ablation/cat${c}_$v.json ;;
            esac
            [ -f "$template" ] || { echo "unknown variant $v"; continue; }
            grse_run "ablation_cat${c}_$v" "$template" "$seed"
          done
        done
      done ;;
    hotpotqa)
      for seed in ${SEEDS:-42 43 44}; do
        grse_run ablation_hotpotqa_indep_credit configs/grse/ablation/hotpotqa_indep_credit.json "$seed" || continue
        [ -z "$RUN_ID" ] && { echo "no run id; skipping evaluation"; continue; }
        final=$(ls -d "experiments/grpo/runs/$RUN_ID"/checkpoints/iter_* | sort -V | tail -1)
        run "ablation_hotpotqa_indep_credit_s$seed${SMK}_eval.out" \
          python -m GRSE.evaluate --config "$(run_config configs/grse/hotpotqa/test500.json "$seed" qwen "$SMOKE")" \
            --temperature 0 --library "indep_credit=$final" \
            --out "experiments/eval/hotpotqa_test500_indep_credit_qwen_s$seed$SMK.json"
      done ;;
    mix)
      for seed in ${SEEDS:-42}; do
        for v in ${VARIANTS:-mix_grse mix_wo_structure mix_g1 mix_dapo_filter mix_with_label mix_maskills}; do
          case $v in
            mix_maskills)
              size=(); [ "$SMOKE" = 1 ] && size=(--iters 1 --train-per-iter 2 --n-val 2 --n-test 3)
              run "ablation_mix_maskills_r$((seed - 41))$SMK.out" \
                python scripts/train_locomo_all.py --format-repair --model "$QWEN" "${size[@]}" \
                  --tag "mix_maskills_r$((seed - 41))$SMK" ;;
            *)
              [ -f "configs/grse/ablation/$v.json" ] || { echo "unknown variant $v"; continue; }
              grse_run "ablation_$v" "configs/grse/ablation/$v.json" "$seed" ;;
          esac
        done
      done ;;
    *) echo "unknown suite $suite" ;;
  esac
done
echo "$(date '+%F %T') all done"
