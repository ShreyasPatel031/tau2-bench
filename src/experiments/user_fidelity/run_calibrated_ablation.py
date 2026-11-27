"""Candidate A/B/C ablation for `calibrated_user_simulator` on a discordant dev slice.

Picks tasks whose PASS/FAIL flipped across the 5 user LLMs in the full 278-task
sweep (`results/full_tau2_278/per_call_278x5_records.json`), stratified by
domain, then reruns them with `calibrated_user_simulator` presets for several
user LLMs against the same fixed agent (`vbridge/gemini-2.5-flash`, T=0,
seed 300, same settings as the baseline sweep). Baseline numbers for
`user_simulator` come from the stored sweep records on the same tasks.

Reports per preset: Pass^1 per user LLM, cross-LLM spread sigma_LLM(Pass^1),
per-task disagreement rate, D1-D4 USI vs. human panels, words/turn, and spend.

Usage:
    UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_calibrated_ablation \
        --presets controller_only C --per-domain 10 --budget-cap-usd 20
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "results/full_tau2_278/per_call_278x5_records.json"
OUT_DIR = HERE / "results/calibrated_ablation"

DEFAULT_USER_MODELS = [
    "vbridge/gemini-2.5-flash",
    "vbridge/claude-haiku-4-5@20251001",
    "vbridge/openai/gpt-oss-120b-maas",
]
AGENT_LLM = "vbridge/gemini-2.5-flash"
DOMAINS = ["airline", "retail", "telecom"]


def _tag(model: str) -> str:
    return model.removeprefix("vbridge/").replace("/", "_").replace("@", "_")


def load_baseline() -> dict[tuple[str, str, str], int]:
    recs = json.load(open(RECORDS))["live_5models"]
    return {
        (r["domain"], str(r["task_id"]), r["user_llm"]): int(float(r["passed"]))
        for r in recs
    }


def select_slice(baseline: dict, per_domain: int, seed: int) -> dict[str, list[str]]:
    by_task: dict[tuple[str, str], set[int]] = defaultdict(set)
    for (dom, tid, _), p in baseline.items():
        by_task[(dom, tid)].add(p)
    rng = random.Random(seed)
    out: dict[str, list[str]] = {}
    for dom in DOMAINS:
        disc = sorted(
            (tid for (d, tid), ps in by_task.items() if d == dom and len(ps) == 2),
            key=lambda x: (len(x), x),
        )
        out[dom] = sorted(rng.sample(disc, min(per_domain, len(disc))))
    return out


def summarize(
    pass_by: dict[str, dict[tuple[str, str], int]], models: list[str]
) -> dict[str, Any]:
    """pass_by[model][(domain, task_id)] -> 0/1."""
    keys = sorted(set.intersection(*(set(pass_by[m]) for m in models)))
    p1 = {
        m: 100.0 * sum(pass_by[m][k] for k in keys) / max(1, len(keys)) for m in models
    }
    disagree = sum(len({pass_by[m][k] for m in models}) > 1 for k in keys)
    per_dom = {}
    for dom in DOMAINS:
        dk = [k for k in keys if k[0] == dom]
        if dk:
            vals = [100.0 * sum(pass_by[m][k] for k in dk) / len(dk) for m in models]
            per_dom[dom] = {
                "pass1": dict(zip(models, [round(v, 1) for v in vals])),
                "sigma_pp": round(statistics.pstdev(vals), 2),
            }
    return {
        "num_tasks": len(keys),
        "pass1_by_model": {m: round(v, 1) for m, v in p1.items()},
        "mean_pass1": round(statistics.mean(p1.values()), 1),
        "sigma_llm_pass1_pp": round(statistics.pstdev(p1.values()), 2),
        "mean_domain_sigma_pp": round(
            statistics.mean(v["sigma_pp"] for v in per_dom.values()), 2
        )
        if per_dom
        else None,
        "task_disagreement_pct": round(100.0 * disagree / max(1, len(keys)), 1),
        "per_domain": per_dom,
    }


def run_preset(
    preset: str,
    slice_ids: dict[str, list[str]],
    models: list[str],
    work_dir: Path,
    max_concurrency: int,
) -> list[Path]:
    from tau2.data_model.semantic_communication import (
        CommunicateScorer,
        CommunicateScoring,
    )
    from tau2.data_model.simulation import TextRunConfig
    from tau2.run import run_domain

    paths = []
    for dom, ids in slice_ids.items():
        for model in models:
            save = work_dir / f"cal_{preset}_{dom}_{_tag(model)}.json"
            cfg = TextRunConfig(
                domain=dom,
                task_ids=ids,
                agent="llm_agent",
                llm_agent=AGENT_LLM,
                llm_args_agent={"temperature": 0.0},
                user="calibrated_user_simulator",
                llm_user=model,
                llm_args_user={"temperature": 0.0, "calibration": {"preset": preset}},
                communicate_scoring=CommunicateScoring(
                    scorer=CommunicateScorer.SUBSTRING
                ),
                num_trials=1,
                max_steps=80,
                max_errors=8,
                max_concurrency=max_concurrency,
                seed=300,
                save_to=str(save.resolve()),
                auto_resume=True,
            )
            print(
                f"[run] preset={preset} domain={dom} user={model} n={len(ids)}",
                flush=True,
            )
            res = run_domain(cfg)
            if not save.exists():
                res.save(save, format="json")
            paths.append(save)
    return paths


def collect(paths: list[Path]) -> tuple[dict, list[dict]]:
    from tau2.data_model.simulation import TerminationReason
    from tau2.metrics.user_fidelity import load_tau2_results_calls

    pass_by: dict[str, dict] = defaultdict(dict)
    run_meta = []
    for p in paths:
        res, calls = load_tau2_results_calls(p)
        model = res.info.user_info.llm
        dom = res.info.environment_info.domain_name
        for sim in res.simulations:
            if sim.termination_reason == TerminationReason.INFRASTRUCTURE_ERROR:
                continue
            if sim.reward_info is None:
                continue
            pass_by[model][(dom, str(sim.task_id))] = int(sim.reward_info.reward >= 1.0)
        run_meta.append({"path": p, "model": model, "domain": dom, "calls": calls})
    return pass_by, run_meta


def fidelity(run_meta: list[dict], label: str) -> dict[str, Any]:
    from tau2.metrics.user_fidelity import (
        aggregate_behavioral_panel,
        evaluate_simulation_fidelity,
    )

    out = {}
    for model in sorted({r["model"] for r in run_meta}):
        calls = [c for r in run_meta if r["model"] == model for c in r["calls"]]
        rep = evaluate_simulation_fidelity(calls, run_name=f"{label}:{model}")
        panel = aggregate_behavioral_panel(calls)["metrics"]
        out[model] = {
            "usi_d1_d4": {
                k: round(v.get("USI_d1_d4", float("nan")), 1)
                for k, v in rep["alignment"].items()
            },
            "d1_style": {
                k: round(v.get("D1_style", float("nan")), 1)
                for k, v in rep["alignment"].items()
            },
            "wds_per_turn": round(panel.get("wds_per_turn", float("nan")), 1),
            "polite_pct": round(panel.get("polite_pct", float("nan")), 1),
            "lowercase_start_pct": round(
                panel.get("lowercase_start_pct", float("nan")), 1
            ),
            "total_turns": round(panel.get("total_turns", float("nan")), 1),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=["controller_only", "C"])
    ap.add_argument("--user-models", nargs="+", default=DEFAULT_USER_MODELS)
    ap.add_argument("--per-domain", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-concurrency", type=int, default=6)
    ap.add_argument("--budget-cap-usd", type=float, default=20.0)
    ap.add_argument("--work-dir", type=Path, default=OUT_DIR / "runs")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--summary-name", default="ablation_summary.json")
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

    args.work_dir.mkdir(parents=True, exist_ok=True)
    baseline = load_baseline()
    slice_ids = select_slice(baseline, args.per_domain, args.seed)
    print("[slice]", json.dumps(slice_ids), flush=True)

    base_pass = defaultdict(dict)
    for (dom, tid, m), p in baseline.items():
        if m in args.user_models and tid in slice_ids.get(dom, []):
            base_pass[m][(dom, tid)] = p
    report: dict[str, Any] = {
        "agent_llm": AGENT_LLM,
        "user_models": args.user_models,
        "slice": slice_ids,
        "baseline_user_simulator": summarize(base_pass, args.user_models),
        "presets": {},
    }

    for preset in args.presets:
        if args.summarize_only:
            paths = sorted(args.work_dir.glob(f"cal_{preset}_*.json"))
        else:
            paths = run_preset(
                preset, slice_ids, args.user_models, args.work_dir, args.max_concurrency
            )
        pass_by, meta = collect(paths)
        models = [m for m in args.user_models if m in pass_by]
        report["presets"][preset] = {
            "outcomes": summarize(pass_by, models) if len(models) >= 2 else None,
            "fidelity": fidelity(meta, preset),
        }
        report["spend"] = get_vbridge_spend_summary()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / args.summary_name
        out.write_text(json.dumps(report, indent=2, default=str))
        print(f"[saved] {out} spend=${report['spend']['total_usd']:.2f}", flush=True)


if __name__ == "__main__":
    main()
