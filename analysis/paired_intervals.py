"""Final F1 of each training run and 95% intervals for the GRSE minus MASkills gap (paper Table tab:paired).

    python analysis/paired_intervals.py [--root .] [--actors qwen gemma] [--seeds 42 43 44]

Inputs are the runs of scripts/run_main.sh (three per method and setting):
  HotpotQA / MuSiQue  experiments/eval/<bench>_test500_<method>_<actor>_s<seed>.json, token F1
  LoCoMo              each category run's test answers at iteration 5, official F1
  PhantomWiki         experiments/eval/phantomwiki_test_<method>_<actor>_s<seed>.json, the mean of
                      the three greedy evaluations of the final library (as in the main table)
Only questions scored in all six runs of a setting are used. A run's F1 is its mean over these
questions; the gap is the mean of the three GRSE runs minus that of the three MASkills runs,
from unrounded scores.

Intervals: 10,000 bootstrap resamples. Each resample draws three runs per method with
replacement, then draws the test questions with replacement (the same draw for both methods,
so the comparison stays paired), and takes the mean over the drawn questions of the GRSE
minus MASkills difference of run-averaged scores. The interval is the 2.5th and 97.5th
percentile. On LoCoMo, a second interval draws conversations instead of questions.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from common import CATEGORIES, FINAL_ITER, eval_scores, run_dir, test_answers

RESAMPLES, SEED = 10_000, 1
METHODS = ("grse", "maskills")
SHORT = {1: "MH", 2: "Temp", 3: "OD", 4: "SH"}


def passage_runs(root, bench, method, actor, seeds):
    runs = []
    for seed in seeds:
        path = root / f"experiments/eval/{bench}_test500_{method}_{actor}_s{seed}.json"
        runs.append({q: float(s["reward"]) for q, s in eval_scores(path)[method].items()})
    return runs


def locomo_runs(root, category, method, actor, seeds):
    return [{q: a["f1"] for q, a in test_answers(
                run_dir(root, f"locomo_cat{category}_{method}_{actor}_s{seed}.out"), FINAL_ITER).items()
             if a["f1"] is not None}
            for seed in seeds]


def phantomwiki_runs(root, method, actor, seeds):
    runs = []
    for seed in seeds:
        libs = eval_scores(root / f"experiments/eval/phantomwiki_test_{method}_{actor}_s{seed}.json")
        passes = [libs[f"{method}_{actor}_s{seed}_p{i}"] for i in (1, 2, 3)]
        common = set.intersection(*map(set, passes))
        runs.append({q: fmean(float(p[q]["reward"]) for p in passes) for q in common})
    return runs


def conversation(question):
    return question.split("__")[0]


def interval(grse, maskills, questions, cluster=None, resamples=RESAMPLES, seed=SEED):
    """95% interval of the gap, resampling runs within each method and then questions or clusters."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for q in questions:
        groups[cluster(q) if cluster else q].append(q)
    keys = list(groups)
    gaps = []
    for _ in range(resamples):
        g, m = rng.choices(grse, k=len(grse)), rng.choices(maskills, k=len(maskills))
        drawn = [q for k in rng.choices(keys, k=len(keys)) for q in groups[k]]
        gaps.append(100 * fmean(fmean(r[q] for r in g) - fmean(r[q] for r in m) for q in drawn))
    gaps.sort()
    return gaps[int(0.025 * resamples)], gaps[int(0.975 * resamples) - 1]


def settings(root, actor, seeds):
    for bench, name in (("hotpotqa", "HotpotQA"), ("musique", "MuSiQue")):
        yield name, [passage_runs(root, bench, m, actor, seeds) for m in METHODS], None
    for c in CATEGORIES:
        yield f"LoCoMo {SHORT[c]}", [locomo_runs(root, c, m, actor, seeds) for m in METHODS], conversation
    yield "PhantomWiki", [phantomwiki_runs(root, m, actor, seeds) for m in METHODS], None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=".")
    p.add_argument("--actors", nargs="+", default=["qwen", "gemma"])
    p.add_argument("--seeds", nargs="+", default=["42", "43", "44"])
    args = p.parse_args()
    root = Path(args.root)
    print(f"{'Task':14s} {'GRSE runs':20s} {'MASkills runs':20s} {'Gap':>7s} {'Runs + questions':>18s} {'Runs + conversations':>21s}")
    for actor in args.actors:
        print(actor)
        for name, (grse, maskills), cluster in settings(root, actor, args.seeds):
            questions = sorted(set.intersection(*map(set, grse + maskills)))
            g = [100 * fmean(r[q] for q in questions) for r in grse]
            m = [100 * fmean(r[q] for q in questions) for r in maskills]
            lo, hi = interval(grse, maskills, questions)
            conv = interval(grse, maskills, questions, cluster) if cluster else None
            print(f"{name:14s} {', '.join(f'{x:.1f}' for x in g):20s} {', '.join(f'{x:.1f}' for x in m):20s} "
                  f"{fmean(g) - fmean(m):+7.2f} {f'[{lo:.2f}, {hi:.2f}]':>18s} "
                  f"{(f'[{conv[0]:.2f}, {conv[1]:.2f}]' if conv else '--'):>21s}")


if __name__ == "__main__":
    main()
