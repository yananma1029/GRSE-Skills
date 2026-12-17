#!/usr/bin/env bash
# Gemini 3.8 Flash as actor (paper tables tab:main-hotpotqa, tab:main-locomo, tab:main-phantomwiki):
# GRSE and MASkills with the same training as scripts/run_main.sh (5 iterations to the final
# library; Qwen3.8 stays critic and optimizer), but one run per method and every library tested
# once, because the API is paid per token. Needs GEMINI_API_KEY and the Qwen3.8 server (QWEN_URL).
#   bash scripts/run_gemini.sh                                    # all four benchmarks, in this order
#   bash scripts/run_gemini.sh --bench "hotpotqa locomo" --cats "1 4"
#   bash scripts/run_gemini.sh --smoke --bench hotpotqa           # 1 iteration, a few questions
# --seed sets the GRSE seed (default 42); --actor qwen runs the same steps with Qwen3.8 to check the
# script without API cost.
#
# Test passes, compared with scripts/run_main.sh:
#   HotpotQA / MuSiQue  no test pass during training; the 500 test questions are scored once for the
#                       empty library, the final GRSE and the final MASkills library
#                       -> experiments/eval/<bench>_test500_<method>_gemini_s<seed>.json
#   LoCoMo              GRSE tests the empty library (iteration 0) and its final library; MASkills
#                       tests only its final library; no test pass after the other iterations
#   PhantomWiki         306 test questions; the final library once (run_main.sh: three times),
#                       the empty library once with GRSE
#                       -> experiments/eval/phantomwiki_test_<method>_gemini_s<seed>.json

source "$(dirname "$0")/common.sh"
ACTOR=gemini; BENCH="hotpotqa locomo musique phantomwiki"; METHODS="grse maskills"; SEED=42
CATS="1 2 3 4"; SMOKE=0
while [ $# -gt 0 ]; do
  case $1 in
    --bench) BENCH=$2; shift 2 ;;
    --methods) METHODS=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    --cats) CATS=$2; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    --actor) ACTOR=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
case $ACTOR in gemini|qwen) ;; *) echo "--actor is gemini (or qwen for a check)"; exit 1 ;; esac
check_server "$QWEN_URL"; check_actor "$ACTOR"
export MASKILLS_LLM_MAX_RETRIES=${MASKILLS_LLM_MAX_RETRIES:-8}   # the API answers 503 at peak load
QWEN=$(llm_config qwen); ACTOR_LLM=$(llm_config "$ACTOR")
OPTIMIZER_ARG=(--optimizer-model "$QWEN")
SMK=$([ "$SMOKE" = 1 ] && echo _smoke)
seed=$SEED

# final_of <run dir>: last checkpoint of a run (iter_5, or iter_1 for --smoke)
final_of() { ls -d "$1"/checkpoints/iter_* | sort -V | tail -1; }

# test_eval <first_last|final|none>: test passes made during training (MASKILLS_TEST_EVAL)
test_eval() { echo env "MASKILLS_TEST_EVAL=$1"; }

# eval_test500 <bench> <method> <runs root>: 500 test questions, once; GRSE also scores iteration 0
eval_test500() {
  local bench=$1 method=$2 root=$3
  [ -z "$RUN_ID" ] && { echo "no run id for $bench/$method; skipping evaluation"; return; }
  local libs=(--library "$method=$(final_of "$root/$RUN_ID")")
  [ "$method" = grse ] && libs=(--library "empty=$root/$RUN_ID/checkpoints/iter_0" "${libs[@]}")
  run "${bench}_${method}_${ACTOR}_s${seed}_eval$SMK.out" \
    python -m GRSE.evaluate --config "$(run_config "configs/grse/$bench/test500.json" "$seed" "$ACTOR" "$SMOKE")" \
      --temperature 0 "${libs[@]}" --out "experiments/eval/${bench}_test500_${method}_${ACTOR}_s$seed$SMK.json"
}

# eval_phantomwiki <method> <runs root> <config>: 306 test questions, once; GRSE also scores iteration 0
eval_phantomwiki() {
  local method=$1 root=$2 cfg=$3 name="$1_${ACTOR}_s${seed}$SMK"
  [ -z "$RUN_ID" ] && { echo "no run id for phantomwiki/$method; skipping evaluation"; return; }
  local libs=(--library "${name}_p1=$(final_of "$root/$RUN_ID")")
  [ "$method" = grse ] && libs+=(--library "empty_$name=$root/$RUN_ID/checkpoints/iter_0")
  run "phantomwiki_${name}_eval.out" \
    python -m GRSE.evaluate --config "$cfg" --temperature 0 --workers 24 "${libs[@]}" \
      --out "experiments/eval/phantomwiki_test_$name.json"
}

for bench in $BENCH; do
  for method in $METHODS; do
    case $bench/$method in
      hotpotqa/grse|musique/grse)
        run "${bench}_grse_${ACTOR}_s$seed$SMK.out" \
          $(test_eval none) python -m GRSE.train \
            --config "$(run_config "configs/grse/$bench/grse.json" "$seed" "$ACTOR" "$SMOKE")" --init-skills empty \
        && eval_test500 "$bench" grse experiments/grpo/runs ;;
      hotpotqa/maskills|musique/maskills)
        size=(--n-train 100 --n-val 50 --n-test 100 --iters 5)
        [ "$SMOKE" = 1 ] && size=(--n-train 2 --n-val 2 --n-test 3 --iters 1)
        data=(); [ $bench = musique ] && data=(--benchmark-path env/musique)
        run "${bench}_maskills_${ACTOR}_s$seed$SMK.out" \
          $(test_eval none) python scripts/train_hotpotqa_format_repair.py "${data[@]}" "${size[@]}" \
            --actor-model "$ACTOR_LLM" "${OPTIMIZER_ARG[@]}" --tag "${bench}_${ACTOR}_fmt_r1$SMK" \
        && eval_test500 "$bench" maskills experiments/runs ;;
      locomo/grse)
        for c in $CATS; do
          run "locomo_cat${c}_grse_${ACTOR}_s$seed$SMK.out" \
            $(test_eval first_last) python -m GRSE.train \
              --config "$(run_config "configs/grse/locomo/cat${c}_grse.json" "$seed" "$ACTOR" "$SMOKE")" --init-skills empty
        done ;;
      locomo/maskills)
        for c in $CATS; do
          size=(--iters 5)
          [ "$SMOKE" = 1 ] && size=(--iters 1 --train-per-iter 2 --n-val 2 --n-test 3)
          run "locomo_cat${c}_maskills_${ACTOR}_s$seed$SMK.out" \
            $(test_eval final) python scripts/train_locomo_format_repair.py --category "$c" "${size[@]}" \
              --actor-model "$ACTOR_LLM" "${OPTIMIZER_ARG[@]}" --gate-tolerance 0.02 \
              --exp-tag "${ACTOR}_r1$SMK"
        done ;;
      phantomwiki/grse)
        cfg=$(run_config configs/grse/phantomwiki/grse.json "$seed" "$ACTOR" "$SMOKE")
        run "phantomwiki_grse_${ACTOR}_s$seed$SMK.out" \
          $(test_eval none) python -m GRSE.train --config "$cfg" --init-skills empty \
        && eval_phantomwiki grse experiments/grpo/runs "$cfg" ;;
      phantomwiki/maskills)
        cfg=$(run_config configs/grse/phantomwiki/grse.json 42 "$ACTOR" "$SMOKE")
        run "phantomwiki_maskills_${ACTOR}_s$seed$SMK.out" \
          $(test_eval none) python scripts/train_phantomwiki_maskills.py --config "$cfg" --tag "${ACTOR}_r1$SMK" \
        && eval_phantomwiki maskills experiments/runs "$cfg" ;;
      *) echo "unknown benchmark/method $bench/$method" ;;
    esac
  done
done
echo "$(date '+%F %T') all done"
