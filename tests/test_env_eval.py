"""Policy loading of the env-based evaluators, the role knob, the edit operator
and the validation gate, with the LLMs stubbed out."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maskills.core.skills import Skill, SkillLibrary  # noqa: E402
from maskills.experiments import env_eval  # noqa: E402

# ── fixtures ───────────────────────────────────────────────────────────


def write_skill_file(path: Path, name: str, description: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n")


def _write_library(root: Path, slugs=("alpha", "beta")) -> Path:
    write_skill_file(root / "SKILL.md", "root", "root identity", "Be careful.")
    for slug in slugs:
        write_skill_file(root / slug / "SKILL.md", f"skill-{slug}",
                         f"the {slug} skill", f"Body of {slug}.")
    return root


# ── policy loading for the env-based evaluators ────────────────────────


def test_empty_skills_gives_empty_libraries():
    policies = env_eval.load_policies(env_eval.EMPTY, num_agents=2, task_type="qa")
    assert set(policies) == {"agent_1", "agent_2"}
    assert all(not p.skill_library.skills for p in policies.values())


def test_language_task_needs_a_role_but_locomo_must_not_have_one():
    """The two environments want opposite things from a seedless policy.

    The language env leaves a supplied policy's role alone, so it has to be
    written in; LOCOMO substitutes its retriever/reasoner prompts exactly when
    the role is blank, so writing one in would suppress them.
    """
    for_language = env_eval.load_policies(env_eval.EMPTY, task_type="qa")
    for_locomo = env_eval.load_policies(env_eval.EMPTY, fill_default_role=False)

    assert for_language["agent_1"].role.strip()
    assert for_locomo["agent_1"].role == ""


def test_loads_a_training_checkpoint(tmp_path):
    library = SkillLibrary(skills=[Skill(skill_id="s1", name="s1",
                                         description="d", body="b")])
    for agent in ("agent_1", "agent_2"):
        agent_dir = tmp_path / agent
        agent_dir.mkdir()
        (agent_dir / "role.md").write_text(f"role of {agent}")
        (agent_dir / "skill_library.json").write_text(json.dumps(library.to_dict()))

    policies = env_eval.load_policies(str(tmp_path))

    assert policies["agent_1"].role == "role of agent_1"
    assert [s.skill_id for s in policies["agent_2"].skill_library.skills] == ["s1"]


def test_loads_a_skill_md_directory(tmp_path):
    for agent in ("agent_1", "agent_2"):
        _write_library(tmp_path / agent, slugs=("alpha",))

    policies = env_eval.load_policies(str(tmp_path))

    assert policies["agent_1"].skill_library.skills


def test_a_missing_library_is_reported_not_silently_empty(tmp_path):
    with pytest.raises(SystemExit, match="No skill library"):
        env_eval.load_policies(str(tmp_path / "nope"))


def test_summarize_separates_errors_from_scores():
    summary = env_eval.summarize([
        {"reward": 1.0, "f1": 1.0, "in_tok": 10, "out_tok": 5},
        {"reward": 0.0, "f1": 0.0, "in_tok": 10, "out_tok": 5},
        {"error": "boom"},
    ])
    assert summary["n"] == 2
    assert summary["n_errors"] == 1
    assert summary["reward"] == pytest.approx(0.5)
    assert summary["in_tok"] == 20  # token cost counts the failed attempt too


# ── role evolution ─────────────────────────────────────────────────────


def test_role_is_static_unless_asked_for():
    """The default keeps the role fixed; the config knob is what opts in."""
    from maskills.config.base import LanguageTaskConfig

    assert LanguageTaskConfig().evolve_role is False


def test_an_insert_never_glues_onto_its_anchor():
    """Regression: `insert_after` used to run straight into the anchor text."""
    from maskills.core.optimizer import PolicyGradientOptimizer

    text = "- You can see the responses from Agent 1\n- YOUR output is FINAL"
    edited = PolicyGradientOptimizer._apply_edits(text, [
        {"op": "insert_after", "anchor": "from Agent 1",
         "new": "You are responsible for synthesis."},
    ])

    assert "Agent 1You are" not in edited
    assert "from Agent 1\nYou are responsible" in edited
    # The line that follows the insertion keeps its own separator.
    assert "synthesis.\n- YOUR output is FINAL" in edited


def test_an_insert_that_brings_its_own_separator_is_left_alone():
    from maskills.core.optimizer import PolicyGradientOptimizer

    edited = PolicyGradientOptimizer._apply_edits("head\ntail", [
        {"op": "insert_after", "anchor": "head", "new": "\nmiddle"},
    ])

    assert edited == "head\nmiddle\ntail"


def test_the_gate_treats_a_role_only_change_as_a_change():
    """Regression: comparing only the library discarded role-only edits.

    An iteration with evolve_role on can edit the role and leave the library
    untouched. The gate has to validate that candidate rather than conclude
    nothing happened and keep the base policy.
    """
    from maskills.core.policy import AgentPolicy
    from maskills.trainer.skill_evolution import SkillEvolutionTrainer

    library = SkillLibrary(skills=[Skill(skill_id="s", name="s",
                                         description="d", body="b")])
    base = {"agent_1": AgentPolicy(role="old role", skill_library=library.copy())}
    candidate = {"agent_1": AgentPolicy(role="new role", skill_library=library.copy())}

    class _Env:
        def sample_tasks(self, n, split="val"):
            return [{"task_id": "t1"}]

    trainer = SkillEvolutionTrainer.__new__(SkillEvolutionTrainer)
    trainer.config = type("C", (), {"n_val": 1})()
    trainer.env = _Env()
    trainer.delta = 0.0
    # A candidate that scores no worse than the base must be committed.
    trainer._val_score = lambda policies, tasks: 1.0

    accepted, gate = trainer._validation_gate(base, candidate)

    assert gate["per_agent"]["agent_1"]["changed"] is True
    assert accepted["agent_1"].role == "new role"
