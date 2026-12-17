#!/usr/bin/env bash
# Main results (paper tables tab:main-hotpotqa [HotpotQA, MuSiQue], tab:main-locomo, tab:main-phantomwiki):
# GRSE and MASkills on HotpotQA, MuSiQue, LoCoMo (each category) and PhantomWiki, three runs each.
# Switch the actor with --actor qwen|gemma|gemini and the runs with --seeds (default 42 43 44);
# Qwen3.8 is critic and optimizer for every actor.
#   bash scripts/run_main.sh --actor qwen  --bench "hotpotqa musique locomo phantomwiki" --methods "grse maskills"
#   bash scripts/run_main.sh --actor gemma --bench locomo --methods grse --seeds 42 --cats "1 4"
#   bash scripts/run_main.sh --smoke --bench hotpotqa --methods grse --seeds 42   # 1 iteration, a few questions
#
# Methods: grse, maskills, and grse_wo (GRSE w/o structured failure analysis; the "w/o structure"
# row of the ablation table, run by scripts/run_ablation.sh).
# GRSE runs: experiments/grpo/runs/<exp_name>_<time>/; MASkills runs: experiments/runs/.
# Final libraries are scored greedily on the test split:
#   HotpotQA / MuSiQue  500 test questions -> experiments/eval/<bench>_test500_<method>_<actor>_s<seed>.json
#                       (seed 42 also scores the empty library = iteration 0 of the GRSE run)
#   LoCoMo              each run tests its libraries on its category's test split itself
#   PhantomWiki         306 test questions; the final library three times and the empty library once
#                       -> experiments/eval/phantomwiki_test_<method>_<actor>_s<seed>.json
# MASkills has no seed option; --seeds only numbers its repeated runs (r1, r2, r3).
#
# --actor gemini (paid API; one run per method, no SD): training is unchanged (5 iterations to the
# final library); each library is tested once. No test pass after each iteration, the final
# PhantomWiki library is scored once instead of three times, and the empty library is scored only
# with GRSE (LoCoMo: GRSE iteration 0; the others: the evaluation of the GRSE run).
#   bash scripts/run_main.sh --actor gemini --seeds 42 --bench "hotpotqa locomo musique phantomwiki"

source "$(dirname "$0")/common.sh"
ACTOR=qwen; BENCH="hotpotqa musique locomo phantomwiki"; METHODS="grse maskills"; SEEDS="42 43 44"
CATS="1 2 3 4"; SMOKE=0
while [ $# -gt 0 ]; do
  case $1 in
    --actor) ACTOR=$2; shift 2 ;;
    --bench) BENCH=$2; shift 2 ;;
    --methods) METHODS=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --cats) CATS=$2; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
check_server "$QWEN_URL"; check_actor "$ACTOR"
ONCE=$([ "$ACTOR" = gemini ] && echo 1 || echo 0)   # test each library once (see above)
QWEN=$(llm_config qwen); ACTOR_LLM=$(llm_config "$ACTOR")
# The Qwen MASkills runs take the optimizer from --actor-model; other actors keep Qwen as optimizer.
OPTIMIZER_ARG=(); [ "$ACTOR" != qwen ] && OPTIMIZER_ARG=(--optimizer-model "$QWEN")
SMK=$([ "$SMOKE" = 1 ] && echo _smoke)

# te <first_last|final|none>: for --actor gemini, the test passes a training run makes (MASKILLS_TEST_EVAL)
te() { TE=(); [ "$ONCE" = 1 ] && TE=(env "MASKILLS_TEST_EVAL=$1"); }

# final_of <run dir>: last checkpoint of a run (iter_5, or iter_1 for --smoke)
final_of() { ls -d "$1"/checkpoints/iter_* | sort -V | tail -1; }

# eval_test500 <bench> <method> <runs root> <seed>: greedy test-set score of the run just trained
eval_test500() {
  local bench=$1 method=$2 root=$3 seed=$4
  [ -z "$RUN_ID" ] && { echo "no run id for $bench/$method; skipping evaluation"; return; }
  local libs=(--library "$method=$(final_of "$root/$RUN_ID")")
  [ "$seed" = 42 ] && [ "$method" = grse ] && libs=(--library "empty=$root/$RUN_ID/checkpoints/iter_0" "${libs[@]}")
  run "${bench}_${method}_${ACTOR}_s${seed}_eval$SMK.out" \
    python -m GRSE.evaluate --config "$(run_config "configs/grse/$bench/test500.json" "$seed" "$ACTOR" "$SMOKE")" \
      --temperature 0 "${libs[@]}" --out "experiments/eval/${bench}_test500_${method}_${ACTOR}_s$seed$SMK.json"
}

# eval_phantomwiki <method> <runs root> <seed> <config>: final library three times, empty library once
eval_phantomwiki() {
  local method=$1 root=$2 seed=$3 cfg=$4 name="$1_${ACTOR}_s$3$SMK"
  [ -z "$RUN_ID" ] && { echo "no run id for phantomwiki/$method; skipping evaluation"; return; }
  local last; last=$(final_of "$root/$RUN_ID")
  local libs=(--library "${name}_p1=$last" --library "empty_$name=$root/$RUN_ID/checkpoints/iter_0"
              --library "${name}_p2=$last" --library "${name}_p3=$last")
  if [ "$ONCE" = 1 ]; then
    libs=(--library "${name}_p1=$last")
    [ "$method" = grse ] && libs+=(--library "empty_$name=$root/$RUN_ID/checkpoints/iter_0")
  fi
  run "phantomwiki_${name}_eval.out" \
    python -m GRSE.evaluate --config "$cfg" --temperature 0 --workers 24 "${libs[@]}" \
      --out "experiments/eval/phantomwiki_test_$name.json"
}

for seed in $SEEDS; do
  r=$((seed - 41))   # MASkills repeat number
  for bench in $BENCH; do
    for method in $METHODS; do
      case $bench/$method in
        hotpotqa/grse|hotpotqa/grse_wo|musique/grse)
          template=configs/grse/$bench/$([ $method = grse ] && echo grse || echo grse_wo_structure).json
          te none
          run "${bench}_${method}_${ACTOR}_s$seed$SMK.out" \
            "${TE[@]}" python -m GRSE.train --config "$(run_config "$template" "$seed" "$ACTOR" "$SMOKE")" --init-skills empty \
          && eval_test500 "$bench" "$method" experiments/grpo/runs "$seed" ;;
        hotpotqa/maskills|musique/maskills)
          size=(--n-train 100 --n-val 50 --n-test 100 --iters 5)
          [ "$SMOKE" = 1 ] && size=(--n-train 2 --n-val 2 --n-test 3 --iters 1)
          data=(); [ $bench = musique ] && data=(--benchmark-path env/musique)
          te none
          run "${bench}_maskills_${ACTOR}_s$seed$SMK.out" \
            "${TE[@]}" python scripts/train_hotpotqa_format_repair.py "${data[@]}" "${size[@]}" \
              --actor-model "$ACTOR_LLM" "${OPTIMIZER_ARG[@]}" --tag "${bench}_${ACTOR}_fmt_r$r$SMK" \
          && eval_test500 "$bench" maskills experiments/runs "$seed" ;;
        locomo/grse|locomo/grse_wo)
          for c in $CATS; do
            template=configs/grse/locomo/cat${c}_$([ $method = grse ] && echo grse || echo grse_wo_structure).json
            te first_last
            run "locomo_cat${c}_${method}_${ACTOR}_s$seed$SMK.out" \
              "${TE[@]}" python -m GRSE.train --config "$(run_config "$template" "$seed" "$ACTOR" "$SMOKE")" --init-skills empty
          done ;;
        locomo/maskills)
          for c in $CATS; do
            size=(--iters 5)
            [ "$SMOKE" = 1 ] && size=(--iters 1 --train-per-iter 2 --n-val 2 --n-test 3)
            te final
            run "locomo_cat${c}_maskills_${ACTOR}_s$seed$SMK.out" \
              "${TE[@]}" python scripts/train_locomo_format_repair.py --category "$c" "${size[@]}" \
                --actor-model "$ACTOR_LLM" --optimizer-model "$QWEN" --gate-tolerance 0.02 \
                --exp-tag "${ACTOR}_r$r$SMK"
          done ;;
        phantomwiki/grse)
          cfg=$(run_config configs/grse/phantomwiki/grse.json "$seed" "$ACTOR" "$SMOKE")
          te none
          run "phantomwiki_grse_${ACTOR}_s$seed$SMK.out" "${TE[@]}" python -m GRSE.train --config "$cfg" --init-skills empty \
          && eval_phantomwiki grse experiments/grpo/runs "$seed" "$cfg" ;;
        phantomwiki/maskills)
          # MASkills is unseeded: every repeat uses the seed-42 config.
          cfg=$(run_config configs/grse/phantomwiki/grse.json 42 "$ACTOR" "$SMOKE")
          te none
          run "phantomwiki_maskills_${ACTOR}_s$seed$SMK.out" \
            "${TE[@]}" python scripts/train_phantomwiki_maskills.py --config "$cfg" --tag "${ACTOR}_r$r$SMK" \
          && eval_phantomwiki maskills experiments/runs "$seed" "$cfg" ;;
        *) echo "unknown benchmark/method $bench/$method" ;;
      esac
    done
  done
done
echo "$(date '+%F %T') all done"
