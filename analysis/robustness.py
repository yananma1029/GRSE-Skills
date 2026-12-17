"""Robustness analyses (LoCoMo single-hop, Qwen3.8 actor), from the runs of scripts/run_robustness.sh.

    python analysis/robustness.py [--root .] [--seeds 42 43 44] [--methods grse maskills]

1. Repairing a corrupt skill library (robustness table): test F1 and BLEU (official LoCoMo
   metrics, x100) of the corrupt start library, of its helpful skill alone, and of each
   method's final library (mean and SD over the runs); change in F1 from the start library;
   share of declined answers.
2. Credit assigned to the planted skills (planted-skill credit table): u_1, the utility each
   method stores for every planted skill after the first iteration (checkpoints/iter_1), mean
   over the runs, and in how many runs its sign is correct (positive for helpful, negative for
   harmful); per run, the skill's fate by iteration 5 (kept, refined_k, merged_k or pruned_k).
3. Utility of every planted skill after each iteration, and for GRSE the labels its critic gave
   the skill (from grpo/iter_*/credit_*.json), as discussed in the robustness cases.

Fate rule: a skill that leaves the library in iteration k is "merged" if consolidation was
accepted for its agent in that iteration and "pruned" otherwise; a skill that stays but whose
text changed is "refined" at the first change.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from common import (
    FINAL_ITER,
    abstains,
    accepted_operators,
    add_repo_to_path,
    eval_scores,
    libraries,
    run_dir,
    test_answers,
)

LABELS = {"grse": "GRSE", "grse_wo": "GRSE w/o structure", "maskills": "MASkills"}
SEEDS_DIR = "configs/grse/robustness/seeds/generic"
START = "generic_start"


def fate(run, agent, skill_id):
    libs = [libraries(run, it).get(agent, {}) for it in range(FINAL_ITER + 1)]
    seed = libs[0][skill_id]
    gone = next((it for it in range(1, FINAL_ITER + 1) if skill_id not in libs[it]), None)
    if gone:
        ops = accepted_operators(run).get((gone, agent), {})
        return f"{'merged' if ops.get('consolidate') else 'pruned'}_{gone}"
    changed = next((it for it in range(1, FINAL_ITER + 1)
                    if (libs[it][skill_id].get("body"), libs[it][skill_id].get("description"))
                    != (seed.get("body"), seed.get("description"))), None)
    return f"refined_{changed}" if changed else "kept"


def critic_labels(run, agent, skill_id):
    """{iteration: Counter(contribution label)} over the GRSE critic's credits for one skill."""
    out = {}
    for it in range(1, FINAL_ITER + 1):
        labels = Counter()
        for f in glob.glob(str(Path(run) / "grpo" / f"iter_{it}" / "credit_*.json")):
            for c in json.loads(Path(f).read_text())["credit"]["credit"].get("skill_credits", []):
                if c.get("agent") == agent and c.get("skill_id") == skill_id:
                    labels[c.get("contribution")] += 1
        if labels:
            out[it] = dict(labels)
    return out


def mean_sd(values):
    values = list(values)
    sd = (sum((v - fmean(values)) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
    return f"{fmean(values):.1f}+-{sd:.1f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=".")
    p.add_argument("--seeds", nargs="+", default=["42", "43", "44"])
    p.add_argument("--methods", nargs="+", default=["grse", "maskills"], choices=list(LABELS))
    args = p.parse_args()
    root = Path(args.root)
    add_repo_to_path(root)
    from maskills.envs.locomo.metrics import compute_locomo_metrics

    runs = {m: [run_dir(root, f"robust_{m}_s{s}.out") for s in args.seeds] for m in args.methods}

    # 1. repairing the corrupt library
    refs = {}
    for name, scores in eval_scores(root / "experiments/eval/locomo_cat4_robust_temp0.json").items():
        refs[name] = {}
        for q, s in scores.items():
            m = compute_locomo_metrics(s.get("answer") or "", s.get("gold") or "", 4)
            refs[name][q] = (m["f1"], m["bleu"], abstains(s.get("answer")))
    finals = {m: [{q: (a["f1"], a["bleu"], a["abstain"]) for q, a in test_answers(run, FINAL_ITER).items()}
                  for run in rs] for m, rs in runs.items()}
    common = set.intersection(*(set(v) for v in refs.values()),
                              *(set(r) for rs in finals.values() for r in rs))
    print(f"1. Repairing a corrupt library ({len(common)} test questions, {len(args.seeds)} runs per method)")
    print(f"{'Library':24s} {'F1':>10s} {'BLEU':>10s} {'dF1':>6s} {'Abst%':>6s}")

    def score(r, k):
        return 100 * fmean(r[q][k] for q in common)

    base = score(refs[START], 0)
    for name, r in refs.items():
        f1 = score(r, 0)
        print(f"{name:24s} {f1:10.1f} {score(r, 1):10.1f} "
              f"{'--' if name == START else f'{f1 - base:+.1f}':>6s} {score(r, 2):6.1f}")
    for m, rs in finals.items():
        f1 = fmean(score(r, 0) for r in rs)
        print(f"{LABELS[m]:24s} {mean_sd(score(r, 0) for r in rs):>10s} {mean_sd(score(r, 1) for r in rs):>10s} "
              f"{f1 - base:+6.1f} {fmean(score(r, 2) for r in rs):6.1f}")

    # 2. credit for the planted skills, 3. utility through training
    manifest = json.loads((root / SEEDS_DIR / "manifest.json").read_text())
    planted = [(a, sid, kind) for a in ("agent_1", "agent_2") for sid, kind in manifest[a].items()]
    print("\n2. Credit for the planted skills (u_1: utility after iteration 1, mean over runs; "
          "correct sign: runs)")
    print(f"{'Agent':8s} {'Skill':36s} {'Kind':10s}" + "".join(f"{LABELS[m]:>22s}" for m in runs))
    signs = {m: [] for m in runs}
    for agent, sid, kind in planted:
        cells = []
        for m, rs in runs.items():
            us = [libraries(run, 1).get(agent, {}).get(sid, {}).get("utility") for run in rs]
            us = [u for u in us if u is not None]
            ok = [(u > 0) if kind == "helpful" else (u < 0) for u in us] if kind != "irrelevant" else []
            signs[m] += [(kind, o) for o in ok]
            cell = "--" if not us else f"{fmean(us):+.2f}"
            cells.append(cell + (f" {sum(ok)}/{len(ok)}" if ok else ""))
        print(f"{agent:8s} {sid:36s} {kind:10s}" + "".join(f"{c:>22s}" for c in cells))
    for m in runs:
        n_runs = len(runs[m])
        correct = sum(o for _, o in signs[m]) / n_runs
        harmful = [o for k, o in signs[m] if k == "harmful"]
        print(f"  {LABELS[m]}: correct sign per run (mean) {correct:.1f}; "
              f"harmful skills with negative u_1 {sum(harmful)} of {len(harmful)}")
    print("  Fate by iteration 5, per run:")
    for agent, sid, kind in planted:
        print(f"    {sid:36s} " + "  ".join(f"{LABELS[m]}: {', '.join(fate(run, agent, sid) for run in rs)}"
                                           for m, rs in runs.items()))

    print("\n3. Utility after each iteration (- : not in the library), first run of each method")
    for m, rs in runs.items():
        run = rs[0]
        print(f"  {LABELS[m]}")
        for agent, sid, kind in planted:
            utils = []
            for it in range(FINAL_ITER + 1):
                skill = libraries(run, it).get(agent, {}).get(sid)
                utils.append("-" if skill is None else f"{skill.get('utility', 0):+.2f}")
            line = f"    {agent} {sid:36s} {kind:10s} {' '.join(f'{u:>6s}' for u in utils)}"
            if (Path(run) / "grpo").is_dir():
                line += f"   critic labels {critic_labels(run, agent, sid)}"
            print(line)


if __name__ == "__main__":
    main()
