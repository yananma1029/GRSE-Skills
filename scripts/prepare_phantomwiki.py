"""Download PhantomWiki v1 (kilian-group/phantom-wiki-v1, MIT) and build env/phantomwiki/data.

Three generated 500-person worlds: seed 1 = train, 2 = val, 3 = test, so no person or article
is shared across splits. Keeps the questions with at most MAX_STEPS reasoning steps; val is a
fixed random sample of N_VAL questions (311 / 120 / 306 questions).

    python scripts/prepare_phantomwiki.py
"""
import ast
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent / "env/phantomwiki"
REPO = "kilian-group/phantom-wiki-v1"
MAX_STEPS, N_VAL = 10, 120


def table(kind, seed):
    path = hf_hub_download(REPO, f"{kind}/depth_20_size_500_seed_{seed}-00000-of-00001.parquet",
                           repo_type="dataset")
    return pq.read_table(path).to_pylist()


(ROOT / "data").mkdir(parents=True, exist_ok=True)
out = []
for split, seed in (("train", 1), ("val", 2), ("test", 3)):
    corpus = {r["title"]: r["article"].strip() for r in table("text-corpus", seed)}
    json.dump(corpus, open(ROOT / f"data/corpus_{split}.json", "w"), ensure_ascii=False, indent=0)
    rows = []
    for r in table("question-answer", seed):
        ans = r["answer"] if isinstance(r["answer"], list) else ast.literal_eval(r["answer"])
        if int(r["difficulty"]) <= MAX_STEPS:
            rows.append({"task_id": r["id"], "split": split, "question": r["question"],
                         "answers": [str(a) for a in ans], "difficulty": int(r["difficulty"]),
                         "template": str(r["type"])})
    rows.sort(key=lambda r: r["task_id"])
    random.Random(42).shuffle(rows)
    rows = rows[:N_VAL] if split == "val" else rows
    assert len({r["task_id"] for r in rows}) == len(rows)
    print(split, len(rows), "questions,", len(corpus), "people")
    out += rows
with open(ROOT / "data/tasks.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
