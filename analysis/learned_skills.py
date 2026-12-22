"""Analysis of the learned skills, from the runs of scripts/run_main.sh.

    python analysis/learned_skills.py transitions [--root .] [--actors qwen gemma] [--benches ...] [--seeds 42 43 44]
    python analysis/learned_skills.py skill-types [--root .] [--actors qwen gemma]   # needs QWEN_URL

transitions (paper Figure fig:transitions): F1 change from the empty to the final library, mean
    over the three runs. Under each library, a test question is declined (empty or "not
    mentioned"-style answer), correct (F1 >= 0.5) or wrong. Delta is the change in mean F1 (x100);
    D>C, W>C and C>W are the contributions to Delta of questions moving from declined to correct,
    wrong to correct and correct to wrong. Decl.: share of declined answers before -> after.
    HotpotQA and MuSiQue use the greedy evaluation files of scripts/run_main.sh, with the empty
    library of the seed-42 GRSE file as the start of every run. On LoCoMo, each category has its
    own library, and the empty-library answers are iteration 0 of the GRSE run of that category
    with the same seed. On PhantomWiki, each run's evaluation file scores its empty library once
    and its final library three times; the first final-library evaluation is used. For LoCoMo,
    the evidence statistics are printed as well: share of questions whose retriever output cites
    no dialogue turn, and how many declined->correct questions (summed over the runs) were
    answered without evidence.
skill-types (paper Figure fig:skill-types; first runs, seed 42): every final skill is labelled by
    Qwen3.8-27B (temperature 0) with one primary type (format, retrieval, verification,
    reasoning, abstention, generic) and a specificity score; labels are cached in
    outputs/analysis/skill_labels.json, keyed by the skill text, so reruns are stable. Prints the
    share of each type and the mean length (words of description and body); LoCoMo pools the
    four per-category libraries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from common import CATEGORIES, FINAL_ITER, abstains, eval_scores, libraries, run_dir, test_answers

CORRECT = 0.5
LABELS = {"maskills": "MASkills", "grse": "GRSE", "grse_wo": "GRSE w/o struct."}
SKILL_TYPES = {
    "format": "rules about the form of the final answer (length, wording, normalization, units, dates)",
    "retrieval": "how to search for or expand evidence (queries, keywords, adjacent turns, sessions, passages)",
    "verification": "checking that an answer is grounded in or consistent with the evidence",
    "reasoning": "a procedure for inferring the answer (temporal arithmetic, aggregation, multi-hop chaining)",
    "abstention": "when to answer versus decline, including rules that forbid declining",
    "generic": "general advice without a concrete, checkable procedure",
}
LABEL_PROMPT = """You label skills that a multi-agent question-answering system learned.
Classify the skill by its PRIMARY purpose into exactly one type:
{types}
Also rate its specificity: 1 = vague advice, 2 = concrete guidance, 3 = a precise procedure with
explicit conditions, steps or examples.
Answer with JSON only: {{"type": "<one of: {names}>", "specificity": <1|2|3>, "reason": "<one sentence>"}}

Skill name: {name}
Description: {description}
Body:
{body}"""


# ── transitions ─────────────────────────────────────────────────────────
def state(score, abstain):
    if abstain:
        return "declined"
    return "correct" if score >= CORRECT else "wrong"


def transitions(before, after, keys):
    """before/after: {question: (F1, abstain, evidence)}."""
    contrib = Counter()
    for q in keys:
        contrib[state(*before[q][:2]), state(*after[q][:2])] += (after[q][0] - before[q][0]) / len(keys)
    fixed = [q for q in keys if before[q][1] and state(*after[q][:2]) == "correct"]
    return {"n": len(keys), "delta": 100 * sum(contrib.values()),
            "D>C": 100 * contrib["declined", "correct"], "W>C": 100 * contrib["wrong", "correct"],
            "C>W": 100 * contrib["correct", "wrong"],
            "declined": (100 * fmean(before[q][1] for q in keys), 100 * fmean(after[q][1] for q in keys)),
            "no_evidence": (100 * fmean(not before[q][2] for q in keys if before[q][2] is not None),
                            100 * fmean(not after[q][2] for q in keys if after[q][2] is not None))
            if before[next(iter(keys))][2] is not None else None,
            "declined_to_correct": (len(fixed), sum(not after[q][2] for q in fixed))}


FINAL_TAG = re.compile(r"<final_answer>(.*?)</final_answer>", re.DOTALL | re.IGNORECASE)  # as in envs/phantomwiki


def passage_rows(root, bench, actor, methods, seed):
    """HotpotQA / MuSiQue: greedy evaluation files of scripts/run_main.sh. The empty library is
    scored once, in the seed-42 GRSE file, and is the starting point of every run."""
    def as_tuple(lib):
        return {q: (float(s["reward"]), abstains(s.get("answer")), None) for q, s in lib.items()}
    def evals(method, s):
        path = root / f"experiments/eval/{bench}_test500_{method}_{actor}_s{s}.json"
        return eval_scores(path) if path.exists() else {}
    base = evals("grse", 42)
    if "empty" not in base:
        return
    empty = as_tuple(base["empty"])
    for m in methods:
        lib = evals(m, seed).get(m)
        if lib:
            after = as_tuple(lib)
            yield m, transitions(empty, after, sorted(set(empty) & set(after)))


def locomo_rows(root, actor, methods, grse, seed):
    """LoCoMo: one library per category; the empty-library answers are iteration 0 of the GRSE
    run of that category with the same seed (MASkills repeat r<seed - 41> is paired with it)."""
    def as_tuple(answers):
        return {q: (a["f1"], a["abstain"], a["evidence"]) for q, a in answers.items()}
    if not all((root / "logs" / f"locomo_cat{c}_{m}_{actor}_s{seed}.out").exists()
               for c in CATEGORIES for m in set(methods) | {grse}):
        return
    empty, keys = {}, []
    finals = {m: {} for m in methods}
    for c in CATEGORIES:
        base = {f"{c}/{q}": v for q, v in as_tuple(test_answers(run_dir(root, f"locomo_cat{c}_{grse}_{actor}_s{seed}.out"), 0)).items()}
        empty.update(base)
        cat_keys = set(base)
        for m in methods:
            final = {f"{c}/{q}": v for q, v in
                     as_tuple(test_answers(run_dir(root, f"locomo_cat{c}_{m}_{actor}_s{seed}.out"), FINAL_ITER)).items()}
            finals[m].update(final)
            cat_keys &= set(final)
        keys += sorted(cat_keys)
    for m in methods:
        yield m, transitions(empty, finals[m], keys)


def phantomwiki_rows(root, actor, methods, seed):
    """PhantomWiki: each evaluation file scores the run's empty library once and its final library
    three times; the first of the three greedy evaluations is used. Declined is judged on the text
    inside the final-answer tags (no tag: declined)."""
    def as_tuple(lib):
        out = {}
        for q, s in lib.items():
            tagged = FINAL_TAG.findall(s.get("answer") or "")
            out[q] = (float(s["reward"]), abstains(tagged[-1].strip() if tagged else ""), None)
        return out
    for m in methods:
        path = root / f"experiments/eval/phantomwiki_test_{m}_{actor}_s{seed}.json"
        if not path.exists():
            continue
        libs = eval_scores(path)
        empty, after = as_tuple(libs[f"empty_{m}_{actor}_s{seed}"]), as_tuple(libs[f"{m}_{actor}_s{seed}_p1"])
        yield m, transitions(empty, after, sorted(set(empty) & set(after)))


def print_transitions(args, root):
    methods = ["maskills", args.grse]
    print(f"Mean over the runs found (seeds {' '.join(map(str, args.seeds))}); D>C (no evid.) sums the runs.")
    print(f"{'':28s} {'runs':>4s} {'Delta':>6s} {'D>C':>6s} {'W>C':>6s} {'C>W':>6s}  Decl.(%)   No evid.(%)  D>C (no evid.)  Delta per run")
    for bench in args.benches:
        for actor in args.actors:
            per_method = {m: [] for m in methods}
            for seed in args.seeds:
                if bench in ("hotpotqa", "musique"):
                    rows = passage_rows(root, bench, actor, methods, seed)
                elif bench == "locomo":
                    rows = locomo_rows(root, actor, methods, args.grse, seed)
                else:
                    rows = phantomwiki_rows(root, actor, methods, seed)
                for m, r in rows:
                    per_method[m].append(r)
            if not any(per_method.values()):
                continue
            print(f"{bench}, {actor}")
            for m, rs in per_method.items():
                if not rs:
                    continue
                def mean(key, rs=rs):
                    return fmean(r[key] for r in rs)
                line = (f"  {'GRSE' if m == args.grse else LABELS[m]:26s} {len(rs):4d} {mean('delta'):+6.1f} {mean('D>C'):+6.1f} "
                        f"{mean('W>C'):+6.1f} {mean('C>W'):+6.1f}  {fmean(r['declined'][0] for r in rs):3.0f} -> "
                        f"{fmean(r['declined'][1] for r in rs):3.0f}")
                if all(r["no_evidence"] for r in rs):
                    line += (f"   {fmean(r['no_evidence'][0] for r in rs):3.0f} -> {fmean(r['no_evidence'][1] for r in rs):3.0f}   "
                             f"{sum(r['declined_to_correct'][0] for r in rs):5d} ({sum(r['declined_to_correct'][1] for r in rs)})")
                else:
                    line += " " * 27
                print(line + "  " + " ".join(f"{r['delta']:+.1f}" for r in rs))


# ── skill types ─────────────────────────────────────────────────────────
def skill_key(skill):
    text = f"{skill.get('name')}\n{skill.get('description')}\n{skill.get('body')}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def label_skills(skills, cache_path, url):
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = {skill_key(s): s for s in skills if skill_key(s) not in cache}
    if todo:
        from openai import OpenAI
        client = OpenAI(base_url=url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), timeout=600)
        types = "\n".join(f"- {k}: {v}" for k, v in SKILL_TYPES.items())
        for i, (key, skill) in enumerate(todo.items(), 1):
            prompt = LABEL_PROMPT.format(types=types, names=", ".join(SKILL_TYPES), name=skill.get("name"),
                                         description=skill.get("description"), body=skill.get("body", "")[:6000])
            for _ in range(3):
                reply = client.chat.completions.create(
                    model="Qwen/Qwen3.8-27B", temperature=0, max_tokens=300,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"}).choices[0].message.content or ""
                try:
                    label = json.loads(reply)
                    if label.get("type") in SKILL_TYPES and label.get("specificity") in (1, 2, 3):
                        cache[key] = {"name": skill.get("name"), **label}
                        break
                except json.JSONDecodeError:
                    pass
            print(f"  labelled {i}/{len(todo)}", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return cache


def print_skill_types(args, root):
    groups = defaultdict(list)
    for actor in args.actors:
        for m in LABELS:
            logs = ([f"{b}_{m}_{actor}_s42.out" for b in ("hotpotqa", "musique", "phantomwiki")]
                    + [f"locomo_cat{c}_{m}_{actor}_s42.out" for c in CATEGORIES])
            for log in logs:
                if not (root / "logs" / log).exists():
                    continue
                bench = log.split("_")[0]
                for skills in libraries(run_dir(root, log), FINAL_ITER).values():
                    groups[bench, actor, m] += skills.values()
    cache = label_skills([s for g in groups.values() for s in g], root / "outputs/analysis/skill_labels.json",
                         os.environ.get("QWEN_URL", "http://localhost:18001/v1"))
    print(f"{'':36s} {'n':>3s} " + " ".join(f"{t[:6]:>6s}" for t in SKILL_TYPES) + "  Words")
    for (bench, actor, m), skills in sorted(groups.items()):
        types = Counter(cache[skill_key(s)]["type"] for s in skills if skill_key(s) in cache)
        n = sum(types.values())
        words = fmean(len(f"{s.get('description', '')} {s.get('body', '')}".split()) for s in skills)
        print(f"{bench + ', ' + actor + ', ' + LABELS[m]:36s} {len(skills):3d} " +
              " ".join(f"{100 * types[t] / n if n else 0:6.0f}" for t in SKILL_TYPES) + f"  {words:5.0f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("analysis", choices=["transitions", "skill-types"])
    p.add_argument("--root", default=".")
    p.add_argument("--actors", nargs="+", default=["qwen", "gemma"])
    p.add_argument("--grse", default="grse", choices=["grse_wo", "grse"],
                   help="GRSE variant for the transitions")
    p.add_argument("--benches", nargs="+", default=["hotpotqa", "musique", "locomo", "phantomwiki"],
                   choices=["hotpotqa", "musique", "locomo", "phantomwiki"], help="benchmarks for the transitions")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44],
                   help="runs averaged in the transitions (GRSE seed; MASkills repeat r<seed - 41>)")
    args = p.parse_args()
    root = Path(args.root)
    (print_transitions if args.analysis == "transitions" else print_skill_types)(args, root)


if __name__ == "__main__":
    main()
