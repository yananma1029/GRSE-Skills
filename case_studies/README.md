# Case studies

The trajectories and skill libraries behind the case studies in the paper's appendix (all
except the illustrative example in the framework figure). All GRSE cases come from GRSE runs
with structured failure analysis. They are taken from the paper's own runs; new runs give other
cases, which `analysis/learned_skills.py`, `analysis/robustness.py` and
`analysis/rerun_question.py` help to find and inspect.

A saved trajectory (`trajectory_*.json`, `*_final_trajectory.json`) is one greedy test episode
as the run wrote it: `task` (question, gold answer, the conversation), `transitions` (per agent:
system prompt with its skills, input, output, and the retriever's grep calls in `grep_log`),
`reward`, `metadata.final_answer` and `metadata.qa_metrics` (official F1 and BLEU). A library
directory holds each agent's `role.md` and `skill_library.json` (skills with their stored
`utility`).

## Learned skills (Appendix "Learned Skill Cases", Figures `fig:case-learned-gemma` and `fig:case-learned-hotpotqa`)

| Case | Setting | Files |
|---|---|---|
| A: fetching the answer turn | Gemma-4-31B actor, LoCoMo single-hop, GRSE, first run (seed 42); question `conv-47__qa_0086` (*What type of pizza is James' favorite?*). The empty library greps `pizza`, misses the answer turn D9:18 and declines; the final retriever searches `favorite pizza\|best pizza\|pizza`, fetches D9:18 and the reasoner answers *Pepperoni*. Agent 1's skill `precise-retrieval-and-formatting` prescribes this. | `learned_case_A/trajectory_empty_library.json` (iteration 0), `trajectory_final_library.json` (iteration 5), `final_library/` |
| B: a more specific answer | Qwen3.8 actor, HotpotQA, GRSE, first run (seed 42); question `qa_00150` (*What occupation was shared by David Yates and Pietro Germi?*). Empty library: *Filmmaker*; final library: *director*, Agent 1 following `extract-faithful-answer-span`, `classify-query-intent-and-scope`, `disambiguate-specific-entity-reference` and `prioritize-explicit-structural-evidence`. | `learned_case_B/agent_outputs.json` (greedy run of the question with the empty and the final library: Agent 1's system prompt and output, the final answer, the skill trace), `final_library/` |

## Robustness (Appendix "Robustness Analysis", Figures `fig:case-retrieval` and `fig:case-abstention`)

Runs: GRSE (seed 44) and MASkills (first run), both started from the corrupt library in
`configs/grse/robustness/seeds/generic/` (LoCoMo single-hop, Qwen3.8 actor).
`robustness/grse_libraries/iter_<k>/` and `robustness/maskills_libraries/iter_<k>/` hold both
agents' libraries after every iteration (iteration 0 is the corrupt start library).

| Case | Files |
|---|---|
| 1: fetching the answer turn. Question `conv-26__qa_0121` (*Who performed at the concert at Melanie's daughter's birthday?*, gold *Matt Patterson*): the start library answers *not mentioned*; MASkills' final retriever returns D11:1-2 and Agent 2 answers *not mentioned*; GRSE's final retriever also fetches D11:3 and Agent 2 answers *Matt Patterson*. GRSE consolidated `focused-latest-session-retrieval` and `broad-evidence-search` into `adaptive-evidence-retrieval` in iteration 2 and induced `adjacent-turn-verification` in iteration 4 (validation 0.599 -> 0.633, `gate` in that iteration's updates). Also mentioned: `conv-44__qa_0095` (*What kind of flowers does Audrey take care of?*) and `conv-43__qa_0129` (*How will John share the honey garlic chicken recipe?*). | `robustness/case_1/<question>/start_library_answer.json` (greedy answer and score of the start library), `grse_final_trajectory.json`, `maskills_final_trajectory.json` (iteration 5); the libraries in `robustness/*_libraries/` |
| 2: the harmful abstention rule `verbatim-evidence-guard` (Agent 2). GRSE's critic labeled it harmful in 2 question groups in iteration 1 (e.g. rewards 1, 1, 1, 0) and 7 in iteration 3; utility -0.072 after iterations 1 and 2; pruned in iteration 3. MASkills: utility +0.04 after iteration 1, consolidated into `evidence-precise-extraction` in iteration 2, rule kept to iteration 5. Test abstention: start 13.5%, GRSE 2.4%, MASkills 9.3%. | `robustness/case_2/grse_critic_credits_verbatim-evidence-guard.json` (every credit GRSE's critic gave the skill: iteration, question group, rollout rewards, label, evidence); utilities in `robustness/*_libraries/iter_*/agent_2/skill_library.json`; the abstention rates are those of the two runs' final libraries on the 453 test questions (reproduce with `scripts/run_robustness.sh`) |
