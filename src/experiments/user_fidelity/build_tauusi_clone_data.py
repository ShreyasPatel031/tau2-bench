"""Behaviour-cloning data from TAU-USI (training permitted by the authors,
see TAU_USI_PERMISSION.md).

Each example is (tau2 user-simulator prompt, flipped dialogue so far) -> the
real participant's next turn, in the prompt format `CalibratedUserSimulator`
uses with `preset="lora"`. After the participant's last turn and the agent's
reply, the target is `###STOP###`.

Only tasks of the **calibration half** are used (`half_of` on the TAU-USI task
key). The evaluation half is never read into an example. Within the
calibration half, a tenth of the tasks is held out as a dev slice.

Every turn is written twice: once with the tau2 scenario of the bijectively
matched task (what the simulator sees in rollouts) and once with the
instruction paragraph the participant actually read (what the rulers use).

Outputs are TAU-USI text and must not be committed or redistributed.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.build_tauusi_clone_data \
      --human-dir /path/external_human --out-dir /path/lora_data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from experiments.user_fidelity.run_tau_usi_eval import (
    GREETING,
    half_of,
    instruction_of,
    visible_agent_text,
)
from experiments.user_fidelity.tau_usi_join import tau_usi_to_tau2
from tau2.metrics.user_fidelity import _TAU_USI_CMD_SET
from tau2.user.user_simulator import UserSimulator


def system_prompt(scenario: str) -> str:
    return UserSimulator(llm="none", instructions=scenario).system_prompt


def turns_of(msgs: list[dict]) -> list[tuple[str, str]]:
    """(speaker, text) with consecutive agent messages merged; stops at a command."""
    out: list[tuple[str, str]] = []
    for m in msgs:
        role, c = m.get("role"), str(m.get("content") or "").strip()
        if not c:
            continue
        if role == "user":
            low = c.lower()
            if low.startswith("\\tau"):
                continue
            if low in _TAU_USI_CMD_SET:
                break
            c = re.sub(r"\s+", " ", c).strip()
            if out and out[-1][0] == "user":
                out[-1] = ("user", out[-1][1] + " " + c)
            else:
                out.append(("user", c))
        elif role == "assistant":
            vis = visible_agent_text(c)
            if vis and "<|canvas|>" not in c:
                if out and out[-1][0] == "agent":
                    out[-1] = ("agent", out[-1][1] + " " + vis)
                else:
                    out.append(("agent", vis))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-chars", type=int, default=9000)
    ap.add_argument("--val-tasks", type=int, default=15)
    args = ap.parse_args()
    from tau2.registry import registry

    scen: dict[str, str] = {}
    for dom in ("airline", "retail"):
        for t in registry.get_tasks_loader(dom)():
            scen[f"{dom}:{t.id}"] = str(t.user_scenario)
    tmap = tau_usi_to_tau2(args.human_dir)
    data = json.load(
        open(args.human_dir / "tau_usi" / "data" / "tau_bench_tasks_unified.json")
    )
    # Val: a fixed set of calibration-half tasks (all three participants of a
    # task stay together), chosen by hash so it never changes between builds.
    calib_keys = set()
    for inst_id, rec in data.items():
        msgs0 = rec.get("conversation") or []
        f0 = str(msgs0[0].get("content") or "") if msgs0 else ""
        m0 = re.search(r"task_index:(\S+)", f0)
        k0 = m0.group(1) if m0 else f"{inst_id.split('_')[0]}:{rec.get('task_id')}"
        if half_of(k0) == "calib":
            calib_keys.add(k0)
    order = sorted(
        calib_keys,
        key=lambda k: hashlib.md5(("clone-dev:" + k).encode()).hexdigest(),
    )
    val_keys = set(order[: args.val_tasks])
    assert not (val_keys & (calib_keys - val_keys))
    rows: dict[str, list[dict]] = {"train": [], "dev": []}
    stats: Counter = Counter()
    for inst_id, rec in sorted(data.items()):
        msgs = rec.get("conversation") or []
        instr = instruction_of(msgs)
        dom = inst_id.split("_")[0]
        first = str(msgs[0].get("content") or "") if msgs else ""
        m = re.search(r"task_index:(\S+)", first)
        task_key = m.group(1) if m else f"{dom}:{rec.get('task_id')}"
        if half_of(task_key) != "calib":
            stats["skipped_eval_half"] += 1
            continue
        if not instr:
            stats["no_instruction"] += 1
            continue
        turns = turns_of(msgs)
        if not any(s == "user" for s, _ in turns):
            stats["no_user_turns"] += 1
            continue
        if turns[0][0] == "user":
            turns.insert(0, ("agent", GREETING))
        split = "dev" if task_key in val_keys else "train"
        # TAU-USI keys read "airline-0"; the join table uses "airline:0"
        t2 = scen.get(tmap.get(task_key.replace("-", ":", 1), ""))
        scenarios = [("tau2", t2)] if t2 else []
        if split == "train":
            scenarios.append(("paragraph", instr))
        if not scenarios:
            stats["no_scenario"] += 1
            continue
        stats[f"conversations_{split}"] += 1
        for fmt, sc in scenarios:
            sysm = {"role": "system", "content": system_prompt(sc)}
            hist: list[dict] = []
            n_user = 0
            for i, (who, text) in enumerate(turns):
                if who == "user":
                    rows[split].append(
                        {
                            "id": f"tauusi_{inst_id}_u{n_user}_{fmt}",
                            "kind": "tauusi_clone",
                            "task_key": task_key,
                            "domain": dom,
                            "messages": [sysm, *hist],
                            "target": {"content": text},
                        }
                    )
                    n_user += 1
                    stats[f"turns_{split}_{fmt}"] += 1
                hist.append(
                    {"role": "user" if who == "agent" else "assistant", "content": text}
                )
            if turns[-1][0] == "agent":
                rows[split].append(
                    {
                        "id": f"tauusi_{inst_id}_stop_{fmt}",
                        "kind": "tauusi_stop",
                        "task_key": task_key,
                        "domain": dom,
                        "messages": [sysm, *hist],
                        "target": {"content": "###STOP###"},
                    }
                )
                stats[f"stops_{split}_{fmt}"] += 1
    # Long conversations would be dropped by the trainer's length limit, which
    # would bias the model toward early turns: drop the oldest history instead.
    for rs in rows.values():
        for r in rs:
            m = r["messages"]
            while len(m) > 5 and sum(len(x["content"]) for x in m) > args.max_chars:
                del m[1:3]
                stats["history_pairs_dropped"] += 1
    for split, rs in rows.items():
        with open(args.out_dir / f"tauusi_clone_{split}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tasks = {s: len({r["task_key"] for r in rs}) for s, rs in rows.items()}
    split_file = args.out_dir / "tau_usi_task_splits_v1.json"
    split_file.write_text(
        json.dumps(
            {
                "rule": "test = evaluation half (half_of); val = first N calibration tasks by md5('clone-dev:'+key)",
                "train": sorted(calib_keys - val_keys),
                "val": sorted(val_keys),
            },
            indent=1,
        )
    )
    print(json.dumps({"rows": {s: len(r) for s, r in rows.items()}, "tasks": tasks, **stats}, indent=1))


if __name__ == "__main__":
    main()
