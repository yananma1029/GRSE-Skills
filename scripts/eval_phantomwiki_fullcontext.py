#!/usr/bin/env python3
"""PhantomWiki full-context baseline (paper table tab:main-locomo, PhantomWiki column): one model
call per test question with the whole test corpus (all articles of the test world, about 70K
tokens) in the prompt, no agents and no skills.

Prompt: the PhantomWiki authors' zero-shot in-context template (phantom_eval/prompts.py,
ZeroshotLLMPrompt), with commas as the answer separator. Greedy decoding, at most max_tokens
(4,096) output tokens, the actor cap of all runs. Scored with the PhantomWiki environment's own
answer-set F1 (maskills/envs/phantomwiki/env.py), so scores compare with the agent runs.

The prompt is longer than the 65,536-token context used elsewhere: serve the model with
--max-model-len 98304 for this baseline (see scripts/run_baselines.sh).

    python scripts/eval_phantomwiki_fullcontext.py --llm-config configs/runtime/llm_qwen.json \
        --out experiments/eval/phantomwiki_fullcontext_qwen.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from openai import OpenAI  # noqa: E402

from maskills.envs.phantomwiki.env import answer_f1, answer_set, final_answer  # noqa: E402

TEMPLATE = """You are given the following evidence:
(BEGIN EVIDENCE)
{evidence}
(END EVIDENCE)

You will be provided a question. Your task is to provide an answer according to these instructions:
- The output must be one of the following: a name (if there is only one correct answer); or a list of names separated by commas (if there are multiple correct answers); or numbers separated by commas (if the answer is numerical).
- DO NOT include any additional information in your answer.

Question: {question}
Answer: """


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llm-config", required=True, help="LLM config (configs/llm/*.json or the runtime copy)")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default=str(ROOT / "env/phantomwiki/data"), help="output of scripts/prepare_phantomwiki.py")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, help="first N test questions only (smoke test)")
    a = p.parse_args()
    llm = json.loads(Path(a.llm_config).read_text())
    data = Path(a.data)
    corpus = json.loads((data / "corpus_test.json").read_text())
    evidence = "\n\n".join(article.strip() for article in corpus.values())
    tasks = [t for t in map(json.loads, (data / "tasks.jsonl").read_text().splitlines()) if t["split"] == "test"]
    tasks = tasks[:a.limit] if a.limit else tasks
    key = llm.get("api_key") or os.getenv(llm.get("api_key_env_var", "OPENAI_API_KEY")) or "EMPTY"
    client = OpenAI(base_url=llm["base_url"], api_key=key, timeout=1800)

    def run(t):
        r = client.chat.completions.create(
            model=llm["model_string"], temperature=0, max_tokens=llm.get("max_tokens", 4096),
            messages=[{"role": "user", "content": TEMPLATE.format(evidence=evidence, question=t["question"])}],
            **(llm.get("extra_params") or {}))
        text = r.choices[0].message.content or ""
        pred = answer_set(final_answer(text) or text)
        f1, prec, rec = answer_f1(t["answers"], pred)
        return {"task_id": t["task_id"], "question": t["question"], "gold": t["answers"], "output": text,
                "pred": sorted(pred), "f1": f1, "precision": prec, "recall": rec,
                "prompt_tokens": r.usage.prompt_tokens, "finish_reason": r.choices[0].finish_reason}

    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, tasks))
    res = {"model": llm["model_string"], "n": len(rows), "f1": 100 * fmean(x["f1"] for x in rows),
           "truncated": sum(x["finish_reason"] == "length" for x in rows),
           "prompt_tokens": rows[0]["prompt_tokens"] if rows else None, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"{res['model']}: F1 {res['f1']:.1f} on {res['n']} questions; prompt {res['prompt_tokens']} tokens; "
          f"{res['truncated']} truncated")


if __name__ == "__main__":
    main()
