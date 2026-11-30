"""Shared TAU-USI -> tau2 task join.

TAU-USI was collected on tau-bench v1, whose task numbering differs from
tau2-bench. Joining on the raw numeric index pairs most airline tasks (and a
fifth of retail tasks) with unrelated tasks. Every script that compares TAU-USI
humans with tau2 rollouts must go through `tau_usi_to_tau2`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from experiments.user_fidelity.run_tau_usi_exact_join import build_bijective_task_map

REPO_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=4)
def _load(human_dir: str) -> tuple[dict[str, str], dict]:
    raw = json.load(
        open(Path(human_dir) / "tau_usi" / "data" / "tau_bench_tasks_unified.json")
    )
    res = build_bijective_task_map(raw, REPO_ROOT)
    stats = res["stats"]
    # Guard against a silent return to raw-ID joins or a broken scenario match.
    assert stats["airline"]["same_numeric_id_count"] == 1, stats
    for dom in ("airline", "retail"):
        assert stats[dom]["min_jaccard"] >= 0.25, stats
    out = {
        f"{dom}:{k}": f"{dom}:{v}"
        for dom, m in res["map"].items()
        for k, v in m.items()
    }
    return out, stats


def tau_usi_to_tau2(human_dir: Path) -> dict[str, str]:
    """Map TAU-USI `"<domain>:<index>"` to tau2 `"<domain>:<task_id>"`."""
    return _load(str(human_dir))[0]


def join_stats(human_dir: Path) -> dict:
    return _load(str(human_dir))[1]
