<div align="center">

# GRSE-Skills

**Which Agent's Skill Should Change? Group-Relative Credit Assignment for Evolving Multi-Agent Teams**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[**Quick Start**](#quick-start) · [**Key Components**](#key-components) · [**Experiments**](#experiments) · [**Configuration**](#configuration) · [**Project Structure**](#project-structure)

</div>

When a team of agents answers a question wrongly, the failure can start with any agent, and a
single trajectory rarely shows which agent's skill was at fault. GRSE executes each question
several times under the same skill libraries, compares the executions within the group, assigns
credit to individual agent–skill pairs with a structured failure analysis, and turns the
aggregated credit into validated skill updates. Language-model weights stay fixed.

---

## Overview

| MASkills | GRSE |
|---|---|
| One trajectory per question | A group of `G` trajectories per question under the same libraries |
| Each trajectory is credited on its own | Executions are compared within the group (group-relative advantage) |
| Free-form credit from the critic | Structured failure analysis: the failing step, the responsible agent and skill, checked against the trajectory |
| A skill present in every trajectory can collect credit for successes | Credit follows the behavior that separates better from worse executions |

Skill updates use the same four operators (induct, refine, consolidate, prune) and the same
validation gate as MASkills, so the comparison isolates how credit is assigned.

---

## Key Components

1. **Grouped rollouts** -- every training question is executed `G` times (default 4) by the whole
   team with the same skill libraries; each execution receives a group-relative advantage.
2. **Group-relative critic** -- the critic sees the whole group and attributes the outcome to
   individual agent–skill pairs (helped, harmful, neutral, redundant).
3. **Structured failure analysis** -- for each low-advantage execution, the critic names the
   failing step, the responsible agent and skill; references to steps, agents and skills are
   checked against the trajectory and repaired once if invalid.
4. **Credit aggregation and validated updates** -- credits are aggregated per skill across the
   iteration's groups into utilities and edit directions, the scheduled operators produce a
   candidate library, and a held-out validation gate commits it or rolls it back.

One iteration:

```
G rollouts per question under K_t -> group-relative advantages -> critic: credit per agent-skill pair
  -> aggregate per skill -> operators -> candidate K_t+1 -> validation gate -> commit or roll back
```

---

## Quick Start

### Installation

```bash
pip install -e ".[language,analysis]"     # Python 3.10+
```

### Models

The open models are served with vLLM (OpenAI-compatible API). Qwen3.8-27B is the critic and
optimizer in every run and the default actor; Gemma-4-31B is the second open actor.

```bash
vllm serve Qwen/Qwen3.8-27B --port 18001 --tensor-parallel-size 2 --max-model-len 65536 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
vllm serve google/gemma-4-31B-it --port 18002 --tensor-parallel-size 2 --max-model-len 65536 \
  --reasoning-parser gemma4 --default-chat-template-kwargs '{"enable_thinking": false}'
```

The PhantomWiki full-context baseline puts the whole test corpus (about 70K tokens) in one prompt:
serve the actor with `--max-model-len 98304` for that job only (`run_baselines.sh --jobs phantomwiki_fullcontext`).

| Variable | Default | Used for |
|---|---|---|
| `QWEN_URL` | `http://localhost:18001/v1` | Qwen3.8 server (every run) |
| `GEMMA_URL` | `http://localhost:18002/v1` | Gemma server (`--actor gemma`) |
| `GEMINI_API_KEY` | -- | Gemini 3.8 Flash actor (`scripts/run_gemini.sh`), see below |
| `MASKILLS_LLM_TIMEOUT` | `600` | seconds per model call |

**Gemini actor.** `scripts/run_gemini.sh` uses Gemini 3.8 Flash as the actor through Google's
OpenAI-compatible endpoint, with thinking turned off (`configs/llm/gemini-3.8-flash.json`,
`reasoning_effort: none`). Critic and optimizer remain Qwen3.8, so `QWEN_URL` is still needed.
Create a key in Google AI Studio (a paid tier is needed for the request rate of the scripts) and
`export GEMINI_API_KEY=...`. Never put the key in a config file.
Because the API is paid per token, the script makes one GRSE and one MASkills run per benchmark
and tests each library once. Training is the same as in `run_main.sh` (5 iterations), but there
is no test pass after each iteration and the final PhantomWiki library is scored once instead of
three times. Start with `bash scripts/run_gemini.sh --smoke`, then
`bash scripts/run_gemini.sh --bench "hotpotqa locomo musique phantomwiki"` (header of the script
for the details).

### Benchmark data

The data is not part of the repository. Download it once from the repository root:

```bash
python scripts/fetch_hotpotqa.py                                # HotpotQA (distractor dev set) -> env/lang_benchmark/HotPotQA/
git clone https://github.com/snap-research/locomo env/locomo    # LoCoMo -> env/locomo/
python scripts/prepare_musique.py                               # MuSiQue-Ans dev set -> env/musique/
python scripts/prepare_phantomwiki.py                           # PhantomWiki (size 500, seeds 1-3) -> env/phantomwiki/
```

`prepare_musique.py` and `prepare_phantomwiki.py` download from the Hugging Face Hub
(`bdsaglam/musique`, `kilian-group/phantom-wiki-v1`); set `HF_HOME` to choose the cache.
The splits are fixed in the configs: HotpotQA 100 train / 50 validation / 500 test questions,
MuSiQue the same (questions 0-99 / 100-149 / 150-649), LoCoMo by conversation (`split_seed`),
PhantomWiki by universe (seed 1 train, seed 2 validation, seed 3 test; questions with at most
10 reasoning steps).

### Train and evaluate one configuration

```bash
python -m GRSE.train --config configs/grse/hotpotqa/grse.json --init-skills empty
python -m GRSE.evaluate --config configs/grse/hotpotqa/test500.json --temperature 0 \
  --library grse=experiments/grpo/runs/<run>/checkpoints/iter_5 --out eval.json
```

### Quick check

Every `run_*.sh` script except `run_transfer.sh` takes `--smoke`: one iteration and two or three
questions per split, written to `*_smoke*` names so real runs are not touched.

```bash
bash scripts/run_main.sh --smoke --bench hotpotqa --methods "grse maskills" --seeds 42
```

---

## Experiments

All experiment scripts are in `scripts/` and share `scripts/common.sh`. Each one writes the
config of every run to `configs/runtime/` (template with seed, actor and server URLs filled in),
logs to `logs/`, runs to `experiments/`. These directories are created automatically and are
not tracked. `--actor qwen|gemma` switches the actor, `--seeds` the runs (GRSE: the
sampling seed; MASkills: only the repeat number r1-r3), `--smoke` runs the quick check.

| Paper | Command | Configs |
|---|---|---|
| `tab:main-hotpotqa` (HotpotQA, MuSiQue), GRSE / MASkills | `run_main.sh --bench "hotpotqa musique" --methods "grse maskills"` | `configs/grse/{hotpotqa,musique}/` |
| `tab:main-hotpotqa`, single-model baselines (IO, CoT, CoT-SC, Self-Refine) | `run_baselines.sh --jobs "hotpotqa_prompting musique_prompting"` | -- |
| `tab:main-locomo` (LoCoMo per category, PhantomWiki), GRSE / MASkills | `run_main.sh --bench "locomo phantomwiki" --methods "grse maskills"` | `configs/grse/locomo/cat<c>_grse.json`, `configs/grse/phantomwiki/grse.json` |
| `tab:main-locomo`, full-context baselines | `run_baselines.sh --jobs locomo_fullcontext` and `run_baselines.sh --jobs phantomwiki_fullcontext` (98,304-token server) | -- |
| `fig:ablation` / `tab:ablation` (LoCoMo per category) | `run_main.sh --bench locomo --methods grse_wo` and `run_ablation.sh --suites percat` | `configs/grse/locomo/cat<c>_grse_wo_structure.json`, `configs/grse/ablation/cat<c>_{g1,indep_credit,dapo_filter}.json` |
| HotpotQA, G=4 with independent credit | `run_ablation.sh --suites hotpotqa` | `configs/grse/ablation/hotpotqa_indep_credit.json` |
| `tab:ablation-shared` (one library for all LoCoMo categories) | `run_ablation.sh --suites mix` | `configs/grse/ablation/mix_*.json` |
| `tab:robustness`, `tab:credit-planted` | `run_robustness.sh`, then `python analysis/robustness.py` | `configs/grse/robustness/` |
| `tab:transfer` | `run_transfer.sh` (after the Qwen runs of `run_main.sh` on HotpotQA and LoCoMo), then `python analysis/transfer.py` | -- |
| `tab:runtime` | wall-clock minutes are in each `logs/*.out` (`done (exit 0, N min)`); actor tokens with `python analysis/token_totals.py <run dir> ...` | -- |
| `fig:transitions` (four benchmarks, mean of the three runs) | `python analysis/learned_skills.py transitions` | -- |
| `fig:skill-types` (first run, both actors, four benchmarks) | `python analysis/learned_skills.py skill-types` | -- |

Full reproduction, Qwen3.8 actor:

```bash
bash scripts/run_main.sh       --actor qwen --bench "hotpotqa musique locomo phantomwiki" --methods "grse maskills"
bash scripts/run_main.sh       --actor qwen --bench locomo --methods grse_wo     # ablation row "w/o structure"
bash scripts/run_baselines.sh  --actor qwen
bash scripts/run_baselines.sh  --actor qwen --jobs phantomwiki_fullcontext   # server with --max-model-len 98304
bash scripts/run_ablation.sh   --suites "percat hotpotqa mix"
bash scripts/run_robustness.sh && python analysis/robustness.py
bash scripts/run_transfer.sh   && python analysis/transfer.py
```

Second actor: the same `run_main.sh` and `run_baselines.sh` commands with `--actor gemma`;
Gemini 3.8 Flash: `scripts/run_gemini.sh` (see Models). Single settings, for example one category and one seed:

```bash
bash scripts/run_main.sh --actor gemma --bench locomo --methods grse --cats 3 --seeds 42
```

Results:

| Output | Where |
|---|---|
| GRSE runs (trajectories, critic outputs, checkpoints `iter_0` ... `iter_5`) | `experiments/grpo/runs/<exp_name>_<time>/` |
| MASkills runs | `experiments/runs/` |
| Test-set scores (HotpotQA, MuSiQue, PhantomWiki, baselines, robustness, transfer) | `experiments/eval/*.json` |
| LoCoMo test scores | in each run directory (the runs test their final library themselves) |
| Logs | `logs/<bench>_<method>_<actor>_s<seed>.out` |

The trajectories behind the case studies are in `case_studies/`.

---

## Configuration

A GRSE config is a MASkills config (`base`, `llm`, ...) plus a `grpo` block:

| Field | Default | Meaning |
|---|---|---|
| `rollouts_per_question` | `4` | Group size `G` |
| `questions_per_iteration` | -- | Training questions per iteration |
| `structured_failures` | `false` | Structured failure analysis (`true` in the GRSE configs; `false` in GRSE w/o structure) |
| `category_analysis` | `false` | Condition the critic on the question category (w/ label ablation) |
| `group_filter` | `none` | `zero_variance` drops groups whose rewards are all equal (DAPO filter ablation) |
| `single_rollout` | `false` | One rollout per question, no group contrast (G=1 ablation) |
| `independent_rollouts` | `false` | G rollouts per question, each sent to the critic as its own group (independent-credit ablation) |
| `validation_rollouts` | `1` | Executions per validation question in the gate |
| `seed` / `split_seed` | `42` | Question sampling / LoCoMo conversation split |

Skill-library settings come from MASkills (`base` block): `max_skills_per_agent`,
`skill_eval_delta` (gate tolerance) and `refine_every` / `induct_every` / `consolidate_every` /
`prune_every` (operator schedule).

---

## Project Structure

```
GRSE/                      GRSE implementation
├── train.py               entry point (python -m GRSE.train)
├── evaluate.py            greedy evaluation of saved libraries (python -m GRSE.evaluate)
├── trainer.py             training loop: grouped rollouts, credit, aggregation, updates, gate
├── group.py               rollout groups and group-relative advantages
├── critic.py              group-relative critic
├── failure_analysis.py    structured failure analysis and its checks
├── optimizer.py           skill-update operators
├── config.py              the grpo block
└── tests/                 unit tests of GRSE (pytest runs these and tests/)
maskills/                  multi-agent framework and environments (MASkills): HotpotQA, MuSiQue
                           (envs/language), LoCoMo, PhantomWiki
configs/grse/              experiment configs, one file per paper setting
├── hotpotqa/              grse, grse_wo_structure, test500 (evaluation)
├── musique/               grse, test500
├── locomo/                cat<c>_grse, cat<c>_grse_wo_structure (c = 1 multi-hop, 2 temporal,
│                          3 open-domain, 4 single-hop)
├── phantomwiki/           grse
├── ablation/              cat<c>_{g1,indep_credit,dapo_filter}, hotpotqa_indep_credit, mix_*
└── robustness/            cat4_grse and the corrupt start libraries (seeds/)
configs/llm/               model endpoints (Qwen3.8, Gemma-4, Gemini 3.8 Flash)
configs/locomo/, configs/language_task/   MASkills base configs
scripts/                   run_*.sh experiment scripts, data preparation, baselines,
                           MASkills runners (train_*.py)
analysis/                  analyses of finished runs
case_studies/              trajectories of the case studies
tests/                     unit tests of maskills/ and the scripts
# created by the scripts, not tracked:
env/                       benchmark data
configs/runtime/           per-run configs
experiments/ logs/         runs, scores, logs
```

---

## Acknowledgements

We acknowledge [MASkills](https://github.com/DaRL-GenAI/MASkills), on which this code builds:
`maskills/` provides the multi-agent framework, the HotpotQA and LoCoMo environments and the
MASkills baseline. Our main changes are the GRSE training method in `GRSE/` (grouped rollouts,
group-relative critic, structured failure analysis, credit aggregation and validated skill
updates) and the same skill-file format handling for both methods.

---

## License

Released under the [MIT License](LICENSE).
