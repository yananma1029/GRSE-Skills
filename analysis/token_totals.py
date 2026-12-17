"""Actor tokens (input + output over all transitions) per run, as in the runtime table:
training rollouts only, and training plus validation rollouts (millions).

    python analysis/token_totals.py RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from pathlib import Path


def total(directory):
    n = 0
    for f in Path(directory).rglob("*.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        for t in d.get("transitions", []) if isinstance(d, dict) else []:
            tok = t.get("tokens") or {}
            n += int(tok.get("input", 0)) + int(tok.get("output", 0))
    return n


for run in sys.argv[1:]:
    tr, va = total(Path(run) / "trajectories"), total(Path(run) / "trajectories_val")
    print(f"{tr/1e6:6.2f} {(tr+va)/1e6:6.2f}  {Path(run).name}")
