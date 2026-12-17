#!/usr/bin/env python3
"""Train ONE MASkills library on all LOCOMO categories (1-4) together.

Upstream ``train_locomo.py`` only trains one category per run. This runner
keeps everything else from ``maskills.experiments.locomo_percat.run`` (its
runtime patches: LOCOMO prompts, actor temperature 0, edit de-dup; the same
seed-42 2/2/6 conversation split; empty retriever/reasoner roles) and matches
configs/grse/ablation/mix_wo_structure.json, so the MASkills baseline is comparable with the
joint GRSE runs.

Upstream also writes per-category coaching hints onto the optimizer, but no
skill-evolution operator reads them (see GRSE/locomo.py), so they are omitted.

    OPENAI_API_KEY=EMPTY python scripts/train_locomo_all.py \
        --model configs/llm/qwen3.8-27b-local.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from maskills.core.policy import AgentPolicy  # noqa: E402
from maskills.core.skills import SkillLibrary  # noqa: E402
from maskills.experiments import locomo_percat  # noqa: E402
from maskills.experiments.locomo import LocomoExperiment  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True,
                   help="LLM preset or JSON config for actor, critic and optimizer")
    p.add_argument("--actor-model", default="",
                   help="actor only (default: --model); --model stays critic and optimizer")
    p.add_argument("--benchmark-path",
                   default=str(PROJECT_ROOT / "env" / "locomo" / "data" / "locomo10.json"))
    # Defaults mirror configs/grse/ablation/mix_wo_structure.json.
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--train-per-iter", type=int, default=32)
    p.add_argument("--n-val", type=int, default=80)
    p.add_argument("--n-test", type=int, default=842)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--optimizer-workers", type=int, default=16)
    p.add_argument("--gate-tolerance", type=float, default=0.02)
    p.add_argument("--max-skills", type=int, default=8)
    p.add_argument("--tag", default="")
    p.add_argument("--format-repair", action="store_true",
                   help="apply the output-format handling of GRSE (GRSE/maskills_format.py)")
    return p


def main():
    args = build_parser().parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (any value works for a local server).")
    locomo_percat.install_runtime_patches()
    if args.format_repair:
        from GRSE import maskills_format
        maskills_format.install()  # after the LOCOMO prompts it appends to
    args.tag = args.tag or ("locomo_all_maskills_fmt" if args.format_repair else "locomo_all_maskills")

    ckpt_dir = PROJECT_ROOT / "experiments" / f"ckpt_{args.tag}"
    config_path = PROJECT_ROOT / "configs" / "locomo" / "qa_locomo_decentralized.json"
    experiment = LocomoExperiment.from_json(str(config_path), overrides={
        "benchmark_path": args.benchmark_path,
        "experiment_dir": str(PROJECT_ROOT / "experiments"),
        "checkpoint_dir": str(ckpt_dir),
        "exp_name": args.tag,
        "architecture": "decentralized",
        "category_filter": [1, 2, 3, 4],
        "num_iterations": args.iters,
        "trajectories_per_iteration": args.train_per_iter,
        "max_workers": args.workers,
        "optimizer_workers": args.optimizer_workers,
        "eval_test_every_iter": False,
        "inject_skill_library": False,
        "locomo_reward_metric": "f1_bleu_mean",
        "answer_brevity_hint": False,
        "llm": args.model,
        "actor_llm": args.actor_model or args.model,
        "optimizer_llm": args.model,
        "retriever_sees_conversation": False,
        "skill_evolution": True,
        "skill_eval_delta": args.gate_tolerance,
        "refine_every": 1,
        "induct_every": 1,
        "consolidate_every": 2,
        "prune_every": 3,
        "max_skills_per_agent": args.max_skills,
        "evolve_role": False,
        "hard_trajectory_threshold": 0.5,
    })

    experiment.setup_conversation_split(n_train=2, n_val=2, n_test=6, seed=42)
    loader = experiment.env.task_loader
    experiment.config.n_val = min(args.n_val, len(loader.val_tasks))
    experiment.config.n_test = min(args.n_test, len(loader.test_tasks))

    # Blank roles let the env substitute its retriever/reasoner prompts.
    policies = {agent: AgentPolicy(role="", skill_library=SkillLibrary(skills=[]))
                for agent in ("agent_1", "agent_2")}
    experiment.trainer.checkpoint.save_policies(0, policies, stats={"note": "empty start (no skills)"})

    print("=" * 80)
    print(f"MASKILLS LOCOMO ALL CATEGORIES — exp_name = {args.tag}")
    print(f"  split (seed 42): train={len(loader.train_tasks)} val={len(loader.val_tasks)} "
          f"test={len(loader.test_tasks)} QA | n_val={experiment.config.n_val} "
          f"n_test={experiment.config.n_test}")
    print(f"  iters={args.iters} train/iter={args.train_per_iter} gate={args.gate_tolerance} "
          f"max_skills={args.max_skills} format_repair={args.format_repair}")
    print(f"  model = {experiment.config.get_actor_llm().model_string}")
    print("=" * 80, flush=True)

    started = time.time()
    metrics = experiment.run()
    out_path = ckpt_dir / "metrics_summary.json"
    os.makedirs(out_path.parent, exist_ok=True)
    out_path.write_text(json.dumps({"tag": args.tag, "elapsed_sec": time.time() - started,
                                    "args": vars(args), "metrics": metrics},
                                   indent=2, default=str))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
