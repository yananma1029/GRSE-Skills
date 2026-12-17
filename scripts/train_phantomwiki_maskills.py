"""MASkills on PhantomWiki, with the same config file as the GRSE run.

Follows the LoCoMo per-category protocol (greedy actor, edit de-duplication, SKILL.md format
repair, critic on the optimizer model) but keeps the upstream benchmark-neutral operator
prompts. Both agents start from an empty library.

    OPENAI_API_KEY=EMPTY python scripts/train_phantomwiki_maskills.py --config CFG --tag r1
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import maskills  # noqa: E402
import maskills.core.optimizer as _opt_mod  # noqa: E402
import maskills.core.skill_credit as _sc_mod  # noqa: E402
import maskills.core.skill_operators as _so_mod  # noqa: E402
from maskills.config.base import LocomoConfig  # noqa: E402
from maskills.core.policy import AgentPolicy  # noqa: E402
from maskills.core.skills import SkillLibrary  # noqa: E402
from maskills.experiments import locomo_percat  # noqa: E402
from maskills.experiments.locomo import LocomoExperiment  # noqa: E402

from GRSE import maskills_format  # noqa: E402


def install_patches():
    """Greedy actor and edit de-duplication from the LoCoMo runner; upstream prompts kept."""
    saved = {
        (_so_mod, "_INDUCE_PROMPT"): _so_mod._INDUCE_PROMPT,
        (_so_mod, "_REFINE_PROMPT"): _so_mod._REFINE_PROMPT,
        (_so_mod, "_CONSOLIDATE_PROMPT"): _so_mod._CONSOLIDATE_PROMPT,
        (_sc_mod, "_SKILL_CREDIT_PROMPT"): _sc_mod._SKILL_CREDIT_PROMPT,
        (_opt_mod.PolicyGradientOptimizer, "_tool_library_block"):
            _opt_mod.PolicyGradientOptimizer._tool_library_block,
    }
    locomo_percat.install_runtime_patches()
    for (owner, name), value in saved.items():
        setattr(owner, name, value)
    maskills_format.install()


class PhantomWikiExperiment(LocomoExperiment):
    """LocomoExperiment with the phantomwiki environment."""

    def __init__(self, config):
        original = maskills.make_env
        maskills.make_env = lambda name, cfg: original("phantomwiki" if name == "locomo" else name, cfg)
        try:
            super().__init__(config)
        finally:
            maskills.make_env = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="PhantomWiki GRSE config (configs/grse/phantomwiki/)")
    p.add_argument("--tag", required=True, help="run tag, e.g. r1")
    args = p.parse_args()
    install_patches()
    data = json.loads(Path(args.config).read_text())
    assert data["env"] == "phantomwiki", data["env"]
    base, name = dict(data["base"]), f"maskills_phantomwiki_{args.tag}"
    base.update(exp_name=name, experiment_dir=str(PROJECT_ROOT / "experiments"),
                checkpoint_dir=str(PROJECT_ROOT / "experiments" / f"ckpt_{name}"),
                skill_evolution=True, inject_skill_library=False,
                actor_llm=base.get("actor_llm", base["llm"]), optimizer_llm=base["llm"], critic_llm=base["llm"])
    exp = PhantomWikiExperiment(LocomoConfig.from_dict(base))
    loader = exp.env.task_loader
    exp.config.train_test_split = 0.5  # < 1 turns on the trainer's test evaluation
    exp.trainer.checkpoint.save_policies(
        0, {a: AgentPolicy(role="", skill_library=SkillLibrary(skills=[])) for a in ("agent_1", "agent_2")},
        stats={"note": "empty start (no skills)"})
    print(f"MASKILLS run: {exp.trainer.run_id}", flush=True)
    print(f"split: {len(loader.train_tasks)}/{len(loader.val_tasks)}/{len(loader.test_tasks)}", flush=True)
    started = time.time()
    metrics = exp.run()
    out = Path(base["checkpoint_dir"]) / "metrics_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": args.config, "tag": args.tag, "run_id": exp.trainer.run_id,
                               "elapsed_sec": time.time() - started, "metrics": metrics}, indent=2, default=str))


if __name__ == "__main__":
    main()
