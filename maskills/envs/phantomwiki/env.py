"""PhantomWiki environment: a two-agent team answers multi-hop questions about fictional people.

Data: ``scripts/prepare_phantomwiki.py``. Each split is its own 500-person world.

* agent_1, retriever: ``<search>`` and ``<read>`` over the articles (``max_grep_calls`` calls
  in total), then a report.
* agent_2, reasoner: sees the question and the report only; lists every correct answer in
  ``<FINAL_ANSWER>`` tags, separated by commas.

Reward: answer-level F1 between predicted and gold answer sets, as in the PhantomWiki paper.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

from maskills.core.base import BaseReward, Trajectory
from maskills.core.policy import AgentPolicy
from maskills.core.skills import build_skill_trace
from maskills.envs import register_env

from ..locomo.env import LocomoEnv
from ..locomo.task_loader import LocomoTaskLoader

MAX_READ, MAX_INPUT, LOG_CHARS = 10, 45000, 8000
_TOOL = re.compile(r"<(search|read)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
# Gemma often answers in its own call format instead, for example
# ``<|tool_call>call:read>Ann Lee; Bo Lee</call>`` or ``<|tool_call>call:read{names: ["Ann Lee"]}``.
_NATIVE_TOOL = re.compile(r"(?:<\|?tool_call\|?>\s*(?:call\s*:)?|<call\s*:)\s*(search|read)\b([^<]*)",
                          re.IGNORECASE)
_FINAL = re.compile(r"<final_answer>(.*?)</final_answer>", re.DOTALL | re.IGNORECASE)

ROLES = {
    "retriever": (
        "You are the **retriever** in a 2-agent team that answers questions about the people of "
        "a fictional world. Each person has one short article (family, friends, attributes).\n"
        "- You see the question; look up the articles with the search tools.\n"
        "- Your job is to report the facts the reasoner needs. The reasoner sees only your "
        "report."
    ),
    "reasoner": (
        "You are the **reasoner** in a 2-agent team that answers questions about the people of "
        "a fictional world.\n"
        "- You see ONLY the question and the retriever's report.\n"
        "- Work out the answer from the reported facts. A question can have several correct "
        "answers; give all of them."
    ),
}

TOOL_DOC = (
    "## Tools\n"
    "One tool call per reply; the result comes back in the next message.\n"
    "Retriever (agent_1):\n"
    "- ``<search>TEXT</search>``: article lines that contain TEXT (case-insensitive), each with "
    "its article title.\n"
    f"- ``<read>NAME; NAME; ...</read>``: the full articles of up to {MAX_READ} people.\n"
    "Reasoner (agent_2): no tools."
)


class PhantomWikiTaskLoader(LocomoTaskLoader):
    """Tasks with the fixed split written by the prepare script."""

    def __init__(self, path, data_limit=None):
        data = Path(path) / "data"
        self.benchmark_path, self.tasks = data / "tasks.jsonl", []
        self.corpora = {s: json.loads((data / f"corpus_{s}.json").read_text(encoding="utf-8"))
                        for s in ("train", "val", "test")}
        for line in open(self.benchmark_path, encoding="utf-8"):
            t = json.loads(line)
            self.tasks.append({
                "task_id": t["task_id"], "type": "phantomwiki", "question": t["question"],
                "ground_truth": ", ".join(t["answers"]), "answers": t["answers"],
                "split": t["split"],
                "metadata": {"source": "phantomwiki", "difficulty": t["difficulty"],
                             "template": t["template"], "n_answers": len(t["answers"])}})
        for s in ("train", "val", "test"):
            rows = [t for t in self.tasks if t["split"] == s]
            setattr(self, f"{s}_tasks", rows[:data_limit] if data_limit else rows)


def search(text, corpus, max_lines):
    needle = " ".join(text.lower().split())
    if not needle:
        return "Empty search text."
    hits = [f"[{title}] {line}" for title, article in corpus.items()
            for line in article.splitlines() if line.strip() and needle in line.lower()]
    if not hits:
        return "No matching line."
    more = f"\n[{len(hits) - max_lines} more lines not shown]" if len(hits) > max_lines else ""
    return "\n".join(hits[:max_lines]) + more


def read(text, corpus):
    names = [n.strip() for n in re.split(r"[;,\n]", text) if n.strip()]
    index = {t.lower(): t for t in corpus}
    out = [corpus[index[n.lower()]] if n.lower() in index else f"No article titled '{n}'."
           for n in names[:MAX_READ]]
    if len(names) > MAX_READ:
        out.append(f"[only the first {MAX_READ} names were read]")
    return "\n\n".join(out) or "No name given."


def parse_call(text):
    """First tool call in a reply: ``(name, argument, reply up to the call)``, or None.

    A call in the model's own format is rewritten with the documented tags, so that the
    conversation shows the model the expected format.
    """
    m = _TOOL.search(text)
    if m:
        return m.group(1).lower(), m.group(2).strip(), text[:m.end()]
    text = text.replace('<|"|>', '"')
    m = _NATIVE_TOOL.search(text)
    if not m:
        return None
    name, arg = m.group(1).lower(), m.group(2).strip()
    if arg[:1] in ("{", "("):
        quoted = re.findall(r'"([^"]+)"', arg)
        arg = "; ".join(quoted) if quoted else re.sub(r"^\w+\s*:", "", arg.strip("{}() \n"))
    arg = arg.lstrip(">;:").strip()
    if arg.count('"') == 2 and arg[0] == arg[-1] == '"':
        arg = arg[1:-1].strip()
    return name, arg, f"{text[:m.start()]}<{name}>{arg}</{name}>"


def answer_set(text):
    return {" ".join(a.lower().split()).strip(" .\"'*") for a in re.split(r"[,;\n]", text)} - {""}


def final_answer(text):
    found = _FINAL.findall(text)
    return found[-1].strip() if found else ""


def answer_f1(gold, predicted):
    gold = {" ".join(g.lower().split()) for g in gold}
    hit = len(gold & predicted)
    if not hit:
        return 0.0, 0.0, 0.0
    p, r = hit / len(predicted), hit / len(gold)
    return 2 * p * r / (p + r), p, r


def _short_log(log):
    """Tool log for the critics: every query, and an equal share of each result."""
    share = max(500, LOG_CHARS // max(1, len(log)))
    return [{"query": e["query"][:1500],
             "result": e["result"] if len(e["result"]) <= share
             else e["result"][:share] + f" ...[{len(e['result']) - share} more characters]"}
            for e in log]


class PhantomWikiReward(BaseReward):
    def set_client(self, client):  # rule-based, no model calls
        pass

    def compute(self, trajectory: Trajectory) -> float:
        answer = trajectory.metadata.get("final_answer", "")
        f1, p, r = answer_f1(trajectory.task["answers"], answer_set(final_answer(answer)))
        trajectory.metadata["qa_metrics"] = {
            "f1": f1, "precision": p, "recall": r, "em": float(f1 == 1.0),
            "tagged": float(bool(_FINAL.search(answer)))}
        return f1


@register_env("phantomwiki")
class PhantomWikiEnv(LocomoEnv):
    def __init__(self, config):
        path = getattr(config, "benchmark_path", "")
        super().__init__(dataclasses.replace(config, benchmark_path=""))
        if self.num_agents != 2 or self.architecture != "decentralized":
            raise ValueError("PhantomWikiEnv supports the decentralized two-agent team only")
        if path:
            self.task_loader = PhantomWikiTaskLoader(path, getattr(config, "data_limit", None))
        self.reward_gen = PhantomWikiReward()

    def _load_role_overrides(self):
        return dict(ROLES)

    def get_tool_library(self) -> str:
        return TOOL_DOC

    def _user_input(self, kind, task, report):
        question = f"Question: {task['question']}"
        if kind == "retriever":
            return (
                f"{question}\n\n"
                f"You may make up to {self.max_grep_calls} tool calls in total, one per reply:\n"
                "- <search>TEXT</search> shows the article lines that contain TEXT, with their "
                f"article titles (at most {self.grep_max_lines} lines).\n"
                f"- <read>NAME; NAME; ...</read> shows the full articles of up to {MAX_READ} "
                "people.\n"
                "When you have the facts, reply with your report and no tool call.")
        return (
            f"{question}\n\nRetriever's report:\n{report}\n\n"
            "End your reply with every correct answer, separated by commas, in tags: "
            "<FINAL_ANSWER>answer 1, answer 2</FINAL_ANSWER>")

    def _run_tools(self, system, user, budget, corpus):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        total, log = {"input": 0, "output": 0}, []
        while True:
            text, tokens = self.llm_client.chat_messages_with_usage(messages)
            text = text or ""
            for k in total:
                total[k] += tokens.get(k, 0)
            call = parse_call(text) if budget else None
            if call is None or len(log) > budget:
                return text, total, log
            name, arg, reply = call
            if tokens.get("input", 0) > MAX_INPUT:
                budget = min(budget, len(log))
            if len(log) >= budget:
                result = "No tool calls left. Reply now without a tool call."
            elif name == "search":
                result = search(arg, corpus, self.grep_max_lines)
            else:
                result = read(arg, corpus)
            log.append({"query": f"{name}: {arg}", "result": result})
            # Text the model wrote after the call (invented results) is dropped.
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"<result>\n{result}\n</result>\n"
                          f"({max(0, budget - len(log))} tool calls left)"}]

    def _collect_decentralized(self, policies, task) -> Trajectory:
        steps, report = [], ""
        corpus = self.task_loader.corpora[task["split"]]
        for i, name in enumerate(self.agent_names):
            kind, policy = self._agent_role_kind(i), policies.get(name)
            if isinstance(policy, str):
                policy = AgentPolicy.from_legacy(policy)
            if policy is None:
                policy = AgentPolicy(role=ROLES[kind], skills="")
            elif not policy.role.strip():
                policy = AgentPolicy(role=ROLES[kind], skill_library=policy.skill_library)
            system = self._compose_system_prompt(policy, agent_name=name)
            user = self._user_input(kind, task, report)
            budget = self.max_grep_calls if kind == "retriever" else 0
            text, tokens, log = self._run_tools(system, user, budget, corpus)
            text = _TOOL.sub("", text).strip() or text.strip()
            step = {"agent": name, "agent_id": name, "system_prompt": system, "input": user,
                    "output": text, "action": text, "tokens": tokens}
            if log:
                step["grep_log"] = _short_log(log)
            steps.append(step)
            report = text
        metadata = {"task_type": "phantomwiki", "final_answer": report,
                    "short_answer": final_answer(report),
                    "architecture": "decentralized", "agent_layout": self._layout_label()}
        tr = Trajectory(task=task, steps=steps, reward=0.0, metadata=metadata)
        tr.reward = self.reward_gen.compute(tr)
        metadata["evaluation_feedback"] = f"reward={tr.reward}"
        tr.skill_trace = build_skill_trace(steps, policies)
        return tr
