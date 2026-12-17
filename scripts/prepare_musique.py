"""Download MuSiQue-Ans v1.0 dev (HF bdsaglam/musique) and convert it to the language-env format.

Output: env/musique/tasks.jsonl, one task per line, shuffled with a fixed seed so that the
sequential train/val/test slices of the task loader mix hop types (train 0-99, val 100-149,
test 150-649). Passages are rendered like the HotpotQA distractor context
("[Passage i] title\\ntext") in the dataset's order. Answer aliases go to
metadata.answer_aliases; the reward takes the best token F1 over the answer and its aliases
(official MuSiQue scoring).

    python scripts/prepare_musique.py
"""
import json
import random
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

OUT = Path(__file__).resolve().parent.parent / "env/musique/tasks.jsonl"
SEED = 42

src = hf_hub_download("bdsaglam/musique", "musique_ans_v1.0_dev.jsonl", repo_type="dataset")
rows = [json.loads(line) for line in open(src)]
random.Random(SEED).shuffle(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w") as f:
    for i, r in enumerate(rows):
        ctx = "\n\n".join(f"[Passage {j}] {p['title']}\n{p['paragraph_text']}"
                          for j, p in enumerate(r["paragraphs"], 1))
        f.write(json.dumps({
            "task_id": f"musique_{i:05d}",
            "type": "qa",
            "question": r["question"],
            "context": ctx,
            "answer": r["answer"],
            "metadata": {"source": "musique", "original_id": r["id"],
                         "hops": r["id"].split("__")[0],
                         "answer_aliases": r.get("answer_aliases", [])},
        }) + "\n")


def hops(a, b):
    return dict(Counter(r["id"].split("__")[0][:4] for r in rows[a:b]))


print(f"wrote {len(rows)} tasks to {OUT}")
print("train[0:100]", hops(0, 100), "val[100:150]", hops(100, 150), "test[150:650]", hops(150, 650))
