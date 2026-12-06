"""45-task multi-turn tau2 gate (15 airline + 15 retail + 15 telecom).

Roadmap Step 0.2 / Gate 1 / Gate 2. Runs full tau2 conversations with a fixed
agent and reports Pass^1 per domain with task-clustered bootstrap 95% CIs, plus
user-side trajectory statistics and (for calibrated presets) slot retention and
scheduled behaviors from the per-turn traces.

Arms:  stock  -> --user user_simulator
       <preset> -> --user calibrated_user_simulator with that preset

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_tau2_gate \
      --arms stock off --user-llm vbridge/gemini-2.5-flash
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/gate45"
DOMAINS = ["airline", "retail", "telecom"]
AGENT_LLM = "vbridge/gemini-2.5-flash"


def gate_tasks(
    per_domain: int = 15, seed: int = 45, domains=None
) -> dict[str, list[str]]:
    from tau2.run import get_tasks

    rng = random.Random(seed)
    out = {}
    for dom in DOMAINS:
        ids = sorted(
            str(t.id) for t in get_tasks(task_set_name=dom, task_split_name="base")
        )
        picked = sorted(rng.sample(ids, min(per_domain, len(ids))))
        if domains is None or dom in domains:
            out[dom] = picked
    return out


def tag(model: str) -> str:
    return model.split("/")[-1].replace("@", "_")


def run_arm(
    arm: str,
    tasks,
    user_llm: str,
    agent_llm: str,
    work: Path,
    conc: int,
    seed: int,
    llm_extra=None,
    cal_extra=None,
    agent_args=None,
) -> list[Path]:
    from tau2.data_model.semantic_communication import (
        CommunicateScorer,
        CommunicateScoring,
    )
    from tau2.data_model.simulation import TextRunConfig
    from tau2.run import run_domain

    paths = []
    for dom, ids in tasks.items():
        save = work / f"gate_{arm}_{dom}_{tag(user_llm)}__agent_{tag(agent_llm)}.json"
        user_args: dict[str, Any] = {"temperature": 0.0, **(llm_extra or {})}
        user = "user_simulator"
        if arm.split("+")[0] != "stock":
            user = "calibrated_user_simulator"
            user_args["calibration"] = {
                "preset": arm.split("+")[0],
                **(cal_extra or {}),
            }
        cfg = TextRunConfig(
            domain=dom,
            task_ids=ids,
            agent="llm_agent",
            llm_agent=agent_llm,
            llm_args_agent=agent_args
            if agent_args is not None
            else {"temperature": 0.0},
            user=user,
            llm_user=user_llm,
            llm_args_user=user_args,
            communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
            num_trials=1,
            max_steps=80,
            max_errors=8,
            max_concurrency=conc,
            seed=seed,
            save_to=str(save.resolve()),
            auto_resume=True,
        )
        print(f"[run] arm={arm} domain={dom} user={user_llm} n={len(ids)}", flush=True)
        res = run_domain(cfg)
        if not save.exists():
            res.save(save, format="json")
        paths.append(save)
    return paths


def load_sims(path: Path) -> list[dict]:
    f = path / "results.json" if path.is_dir() else path
    return json.load(open(f))["simulations"]


def boot_ci(vals_by_cluster: dict[str, list[float]], n: int = 1000, seed: int = 0):
    keys = list(vals_by_cluster)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        v = [x for i in pick for x in vals_by_cluster[keys[i]]]
        means.append(np.mean(v))
    return [
        round(float(np.percentile(means, 2.5)), 3),
        round(float(np.percentile(means, 97.5)), 3),
    ]


def usi_block(paths: list[Path]) -> dict:
    """Heuristic USI (D1-D4 Dice vs the TAU-USI human panel) from the rollouts.

    Reported for all domains and for airline+retail only (the TAU-USI domains).
    """
    from tau2.metrics.user_fidelity import (
        evaluate_simulation_fidelity,
        load_reference_bundle,
        load_tau2_results_calls,
    )

    ref = load_reference_bundle()
    out = {}
    for name, keep in (("all", None), ("airline_retail", ("airline", "retail"))):
        calls = []
        for p in paths:
            if keep and p.name.split("_")[2] not in keep:
                continue
            try:
                calls += load_tau2_results_calls(p)[1]
            except Exception:
                continue
        if not calls:
            continue
        a = evaluate_simulation_fidelity(calls, run_name=name, reference_bundle=ref)[
            "alignment"
        ]["tau_usi"]
        out[name] = {
            "n": len(calls),
            "USI": a["USI_d1_d4"],
            "D1_style": a["D1_style"],
            "D2_pacing": a["D2_pacing"],
            "D3_clarification": a["D3_clarification"],
            "D4_affect": a["D4_affect_reaction"],
        }
    return out


def summarize(paths: list[Path]) -> dict:
    out: dict[str, Any] = {"per_domain": {}}
    all_pass: dict[str, list[float]] = {}
    beh = Counter()
    used = kept = realized = turns = 0
    for p in paths:
        dom = p.name.split("_")[2]
        sims = load_sims(p)
        passes: dict[str, list[float]] = defaultdict(list)
        n_infra = 0
        u_turns, u_words, u_tools = [], [], []
        for s in sims:
            if "infrastructure" in str(
                s.get("termination_reason", "")
            ).lower() or not s.get("reward_info"):
                n_infra += 1
                continue
            passes[f"{dom}:{s['task_id']}"].append(
                float(s["reward_info"]["reward"] >= 1.0)
            )
            um = [m for m in s["messages"] if m["role"] == "user"]
            u_turns.append(sum(bool(m.get("content")) for m in um))
            u_tools.append(sum(len(m.get("tool_calls") or []) for m in um))
            u_words += [len(m["content"].split()) for m in um if m.get("content")]
            for m in um:
                t = ((m.get("raw_data") or {}).get("calibrated_user") or {}).get("turn")
                if t:
                    turns += 1
                    beh[t.get("behavior")] += 1
                    used += t.get("slots_used") or 0
                    kept += t.get("slots_kept") or 0
                    realized += bool(t.get("realized"))
        flat = [x for v in passes.values() for x in v]
        out["per_domain"][dom] = {
            "n": len(flat),
            "infra_errors": n_infra,
            "pass1": round(float(np.mean(flat)), 3) if flat else None,
            "pass1_ci95": boot_ci(passes) if flat else None,
            "user_turns_mean": round(float(np.mean(u_turns)), 1) if u_turns else None,
            "user_words_mean": round(float(np.mean(u_words)), 1) if u_words else None,
            "user_tool_calls_mean": round(float(np.mean(u_tools)), 1)
            if u_tools
            else None,
        }
        all_pass.update(passes)
    flat = [x for v in all_pass.values() for x in v]
    out["overall"] = {
        "n": len(flat),
        "pass1": round(float(np.mean(flat)), 3) if flat else None,
        "pass1_ci95": boot_ci(all_pass) if flat else None,
    }
    if turns:
        out["calibration_trace"] = {
            "turns": turns,
            "scheduled_behaviors": dict(beh),
            "slot_retention": round(kept / used, 4) if used else None,
            "slots_used": used,
            "realized_pct": round(100 * realized / turns, 1),
        }
    out["usi"] = usi_block(paths)
    out["task_pass"] = {k: v for k, v in all_pass.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--user-llm", default="vbridge/gemini-2.5-flash")
    ap.add_argument("--agent-llm", default=AGENT_LLM)
    ap.add_argument("--per-domain", type=int, default=15)
    ap.add_argument("--max-concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--budget-cap-usd", type=float, default=40.0)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the summary file")
    ap.add_argument("--user-llm-args", default="{}")
    ap.add_argument("--domains", nargs="+", default=None)
    ap.add_argument("--calibration", default="{}")
    ap.add_argument(
        "--agent-llm-args",
        default=None,
        help="JSON llm args for the agent (default: temperature 0)",
    )
    ap.add_argument(
        "--task-keys-file", default=None, help='JSON list of "domain:task_id" to run'
    )
    args = ap.parse_args()

    os.environ["TAU2_VBRIDGE_MAX_USD"] = str(args.budget_cap_usd)
    from experiments.user_fidelity.vertex_llm_bridge import (
        get_vbridge_spend_summary,
        register_vertex_bridge,
    )
    from tau2.config import DEFAULT_LLM_NL_ASSERTIONS_ARGS
    from tau2.evaluator import evaluator_nl_assertions

    register_vertex_bridge()
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = AGENT_LLM
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {
        **DEFAULT_LLM_NL_ASSERTIONS_ARGS,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    work = OUT / "runs"
    work.mkdir(parents=True, exist_ok=True)
    # an explicit key list selects from all tasks, not from the per-domain sample
    tasks = gate_tasks(
        10**6 if args.task_keys_file else args.per_domain, domains=args.domains
    )
    if args.task_keys_file:
        # restrict to given "domain:task_id" keys (e.g. the clone's training tasks)
        keep = set(json.load(open(args.task_keys_file)))
        # Guard: a task list must not contain tasks whose human conversations
        # were used for training (the 6 Dec split error).
        _tr = Path(__file__).parent / "gpu" / "train_task_keys_tau2.json"
        if _tr.exists() and not os.environ.get("ALLOW_TRAIN_TASKS"):
            _leak = keep & set(json.load(open(_tr)))
            assert not _leak, f"{len(_leak)} task keys are training tasks: {sorted(_leak)[:5]}"
        tasks = {d: [i for i in ids if f"{d}:{i}" in keep] for d, ids in tasks.items()}
        tasks = {d: ids for d, ids in tasks.items() if ids}
    sfile = (
        OUT
        / f"gate45_{tag(args.user_llm)}__agent_{tag(args.agent_llm)}{('_' + args.tag) if args.tag else ''}.json"
    )
    report = (
        json.loads(sfile.read_text())
        if sfile.exists()
        else {"tasks": tasks, "arms": {}}
    )
    for arm in args.arms:
        if args.summarize_only:
            paths = sorted(
                work.glob(
                    f"gate_{arm}_*_{tag(args.user_llm)}__agent_{tag(args.agent_llm)}.json"
                )
            )
        else:
            paths = run_arm(
                arm,
                tasks,
                args.user_llm,
                args.agent_llm,
                work,
                args.max_concurrency,
                args.seed,
                json.loads(args.user_llm_args),
                json.loads(args.calibration),
                json.loads(args.agent_llm_args) if args.agent_llm_args else None,
            )
        report["arms"][arm] = summarize(paths)
        report["spend"] = get_vbridge_spend_summary().get("total_usd")
        report["spend_by_model"] = get_vbridge_spend_summary().get("by_model")
        sfile.write_text(json.dumps(report, indent=2))
        o = report["arms"][arm]
        print(
            f"[gate] {arm}: overall {o['overall']} | "
            + " ".join(f"{d}={v['pass1']}" for d, v in o["per_domain"].items()),
            flush=True,
        )
    # agreement of each arm with stock on the same tasks
    if "stock" in report["arms"]:
        base = report["arms"]["stock"]["task_pass"]
        for arm, o in report["arms"].items():
            common = [k for k in base if k in o["task_pass"]]
            if common and arm != "stock":
                o["task_agreement_with_stock"] = round(
                    float(
                        np.mean([base[k][0] == o["task_pass"][k][0] for k in common])
                    ),
                    3,
                )
        sfile.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
