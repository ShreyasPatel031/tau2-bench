"""Full Un-Subsampled 278-Task `tau2-bench` Multi-Model User Simulator Sweep.

Runs ALL base tasks across all 3 canonical `tau2` domains:
  - `airline`: 50 tasks
  - `retail`: 114 tasks
  - `telecom`: 114 tasks (dual-control with user tools)
Total = 278 tasks x 5 distinct user simulator models = 1,390 full tool-backed
conversations against a fixed `vbridge/gemini-2.5-flash` agent, enforcing a
strict dollar budget circuit-breaker (`TAU2_VBRIDGE_MAX_USD`, default $105).

Syncs raw trajectories to GCS (`gs://usersim-trace-store-347838016394/tau2_calibrated_user/full_tau2_278_sweep/`),
computes full `D1-D6` + multi-embedding fidelity metrics + per-task behavioral
vectors (for within-task outcome coupling), saves compact JSON/Markdown results
locally, and cleans `/tmp` scratch.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from experiments.user_fidelity.exhaustive_features import extract_110plus_features
from experiments.user_fidelity.vertex_llm_bridge import (
    get_vbridge_spend_summary,
    register_vertex_bridge,
)
from tau2.config import DEFAULT_LLM_NL_ASSERTIONS_ARGS
from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
from tau2.data_model.simulation import Results, TerminationReason, TextRunConfig
from tau2.evaluator import evaluator_nl_assertions
from tau2.metrics.user_fidelity import (
    compute_cross_model_spread,
    evaluate_simulation_fidelity,
    load_reference_bundle,
    load_tau2_results_calls,
)
from tau2.run import get_tasks, run_domain

DEFAULT_GCS_PREFIX = "gs://usersim-trace-store-347838016394/tau2_calibrated_user"

USER_MODELS_5 = [
    "vbridge/gemini-2.5-flash",
    "vbridge/gemini-2.5-pro",
    "vbridge/claude-haiku-4-5@20251001",
    "vbridge/claude-sonnet-4-5@20250929",
    "vbridge/openai/gpt-oss-120b-maas",
]

DOMAINS_3 = ["airline", "retail", "telecom"]


def _safe_model_tag(model_id: str) -> str:
    return model_id.removeprefix("vbridge/").replace("/", "_").replace("@", "_")


def _load_clean_and_failed(
    save_path: Path, expected_ids: list[str]
) -> tuple[Results | None, list[str]]:
    if not save_path.exists():
        return None, expected_ids
    try:
        res, _ = load_tau2_results_calls(save_path)
    except Exception:
        return None, expected_ids

    clean_ids: set[str] = set()
    for sim in res.simulations:
        if (
            sim.termination_reason != TerminationReason.INFRASTRUCTURE_ERROR
            and sim.reward_info is not None
        ):
            clean_ids.add(str(sim.task_id))
    missing_or_failed = [tid for tid in expected_ids if tid not in clean_ids]
    return res, missing_or_failed


def run_all_278_tasks(
    work_dir: Path,
    *,
    user_models: list[str],
    agent_llm: str = "vbridge/gemini-2.5-flash",
    max_concurrency: int = 8,
    gcs_prefix: str = DEFAULT_GCS_PREFIX,
    skip_gcs: bool = False,
) -> list[Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = agent_llm
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {
        **DEFAULT_LLM_NL_ASSERTIONS_ARGS,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }

    # Pre-pull any already-completed runs from GCS if resuming on a clean /tmp
    if not skip_gcs:
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                "-r",
                f"{gcs_prefix}/full_tau2_278_sweep/*",
                str(work_dir),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    completed_paths: list[Path] = []
    for domain in DOMAINS_3:
        all_tasks = get_tasks(task_set_name=domain, task_split_name="base")
        all_ids = [str(t.id) for t in all_tasks]

        for u_llm in user_models:
            tag = _safe_model_tag(u_llm)
            save_path = work_dir / f"tau2_full_{domain}_{tag}.json"
            existing_res, missing_ids = _load_clean_and_failed(save_path, all_ids)
            if existing_res is not None and not missing_ids:
                print(
                    f"[skip] {save_path.name} already complete ({len(all_ids)}/{len(all_ids)} clean)"
                )
                completed_paths.append(save_path)
                continue

            t0 = time.time()
            print(
                f"[run] domain={domain} ({len(all_ids)} tasks, {len(missing_ids)} pending) | user={tag} | spend=${get_vbridge_spend_summary()['total_usd']:.2f}"
            )

            # If save_path has partial infrastructure errors, run missing_ids into a retry file and merge
            if existing_res is not None and len(missing_ids) < len(all_ids):
                retry_path = work_dir / f"_retry_{domain}_{tag}.json"
                if retry_path.exists():
                    if retry_path.is_dir():
                        shutil.rmtree(retry_path, ignore_errors=True)
                    else:
                        retry_path.unlink(missing_ok=True)
                retry_cfg = TextRunConfig(
                    domain=domain,
                    task_ids=missing_ids,
                    agent="llm_agent",
                    llm_agent=agent_llm,
                    llm_args_agent={"temperature": 0.0},
                    user="user_simulator",
                    llm_user=u_llm,
                    llm_args_user={"temperature": 0.0},
                    communicate_scoring=CommunicateScoring(
                        scorer=CommunicateScorer.SUBSTRING
                    ),
                    num_trials=1,
                    max_steps=80,
                    max_errors=8,
                    max_concurrency=max_concurrency,
                    seed=300,
                    save_to=str(retry_path.resolve()),
                    auto_resume=True,
                )
                retry_res = run_domain(retry_cfg)
                by_tid = {
                    str(s.task_id): s
                    for s in existing_res.simulations
                    if s.termination_reason != TerminationReason.INFRASTRUCTURE_ERROR
                    and s.reward_info is not None
                }
                for s in retry_res.simulations:
                    by_tid[str(s.task_id)] = s
                existing_res.simulations = [
                    by_tid[tid] for tid in all_ids if tid in by_tid
                ]
                if save_path.is_dir():
                    shutil.rmtree(save_path, ignore_errors=True)
                existing_res.save(save_path, format="json")
                if retry_path.is_dir():
                    shutil.rmtree(retry_path, ignore_errors=True)
                else:
                    retry_path.unlink(missing_ok=True)
            else:
                cfg = TextRunConfig(
                    domain=domain,
                    task_ids=all_ids,
                    agent="llm_agent",
                    llm_agent=agent_llm,
                    llm_args_agent={"temperature": 0.0},
                    user="user_simulator",
                    llm_user=u_llm,
                    llm_args_user={"temperature": 0.0},
                    communicate_scoring=CommunicateScoring(
                        scorer=CommunicateScorer.SUBSTRING
                    ),
                    num_trials=1,
                    max_steps=80,
                    max_errors=8,
                    max_concurrency=max_concurrency,
                    seed=300,
                    save_to=str(save_path.resolve()),
                    auto_resume=True,
                )
                res = run_domain(cfg)
                if not save_path.exists():
                    res.save(save_path, format="json")

                # Second-pass retry for any transient INFRASTRUCTURE_ERROR tasks
                cur_res, still_failed = _load_clean_and_failed(save_path, all_ids)
                if cur_res is not None and still_failed:
                    print(
                        f"[retry] {save_path.name}: retrying {len(still_failed)} transient failed tasks..."
                    )
                    retry_path = work_dir / f"_retry2_{domain}_{tag}.json"
                    retry_cfg = TextRunConfig(
                        domain=domain,
                        task_ids=still_failed,
                        agent="llm_agent",
                        llm_agent=agent_llm,
                        llm_args_agent={"temperature": 0.0},
                        user="user_simulator",
                        llm_user=u_llm,
                        llm_args_user={"temperature": 0.0},
                        communicate_scoring=CommunicateScoring(
                            scorer=CommunicateScorer.SUBSTRING
                        ),
                        num_trials=1,
                        max_steps=80,
                        max_errors=8,
                        max_concurrency=max(2, max_concurrency // 2),
                        seed=301,
                        save_to=str(retry_path.resolve()),
                        auto_resume=False,
                    )
                    retry_res = run_domain(retry_cfg)
                    by_tid = {
                        str(s.task_id): s
                        for s in cur_res.simulations
                        if s.termination_reason
                        != TerminationReason.INFRASTRUCTURE_ERROR
                        and s.reward_info is not None
                    }
                    for s in retry_res.simulations:
                        by_tid[str(s.task_id)] = s
                    cur_res.simulations = [
                        by_tid[tid] for tid in all_ids if tid in by_tid
                    ]
                    if save_path.is_dir():
                        shutil.rmtree(save_path, ignore_errors=True)
                    cur_res.save(save_path, format="json")
                    if retry_path.is_dir():
                        shutil.rmtree(retry_path, ignore_errors=True)
                    else:
                        retry_path.unlink(missing_ok=True)

            _, final_calls = load_tau2_results_calls(save_path)
            p1 = (
                100.0
                * float(
                    np.mean(
                        [
                            1.0 if (c.reward or 0.0) >= 0.999 else 0.0
                            for c in final_calls
                        ]
                    )
                )
                if final_calls
                else 0.0
            )
            print(
                f"[done] {save_path.name} in {time.time() - t0:.1f}s | clean={len(final_calls)}/{len(all_ids)} | Pass^1={p1:.1f}% | spend=${get_vbridge_spend_summary()['total_usd']:.2f}"
            )
            if not skip_gcs:
                subprocess.run(
                    [
                        "gcloud",
                        "storage",
                        "cp",
                        "-r",
                        str(save_path),
                        f"{gcs_prefix}/full_tau2_278_sweep/",
                    ],
                    check=False,
                )
            completed_paths.append(save_path)

    return completed_paths


def extract_per_call_records(run_paths: list[Path]) -> list[dict[str, Any]]:
    """Extract compact per-task/per-model behavioral + outcome records across all 278 tasks."""
    records: list[dict[str, Any]] = []
    for p in run_paths:
        res, calls = load_tau2_results_calls(p)
        term_by_id = {str(s.id): str(s.termination_reason) for s in res.simulations}
        for c in calls:
            u_turns = [t for t in c.turns if t.role == "user" and t.text]
            a_turns = [t for t in c.turns if t.role == "agent" and t.text]
            u_tool_calls = sum(
                len(t.tool_names) for t in c.turns if t.role == "user_tool_call"
            )
            a_tool_obs = sum(1 for t in c.turns if t.role == "agent_tool_obs")
            a_tool_errs = sum(
                1
                for t in c.turns
                if t.role == "agent_tool_obs" and t.is_error_or_refusal
            )

            # Aggregate 113-feature means across user turns in this call
            turn_feat_list: list[dict[str, float]] = []
            last_agent = ""
            prefix_hist: list[dict[str, str]] = []
            u_idx = 0
            for t in c.turns:
                if t.role == "agent" and t.text:
                    last_agent = t.text
                    prefix_hist.append({"role": "agent", "content": t.text})
                elif t.role == "user" and t.text:
                    tf = extract_110plus_features(
                        t.raw_text or t.text,
                        prev_agent_text=last_agent,
                        prefix_turns=prefix_hist[:-1] if prefix_hist else (),
                        turn_index=u_idx,
                    )
                    turn_feat_list.append(tf)
                    prefix_hist.append({"role": "user", "content": t.text})
                    u_idx += 1

            mean_feats: dict[str, float] = {}
            if turn_feat_list:
                for k in turn_feat_list[0]:
                    mean_feats[k] = round(
                        float(np.mean([d[k] for d in turn_feat_list])), 5
                    )
                opener_words = turn_feat_list[0]["word_count"]
            else:
                opener_words = 0.0

            records.append(
                {
                    "run_name": p.stem,
                    "domain": c.domain,
                    "task_id": str(c.task_id),
                    "user_llm": c.user_llm,
                    "agent_llm": c.agent_llm,
                    "reward": float(c.reward or 0.0),
                    "passed": 1 if (c.reward or 0.0) >= 0.999 else 0,
                    "termination_reason": term_by_id.get(c.call_id, "unknown"),
                    "num_user_turns": len(u_turns),
                    "num_agent_turns": len(a_turns),
                    "num_user_tool_calls": u_tool_calls,
                    "num_agent_tool_obs": a_tool_obs,
                    "num_agent_tool_errors": a_tool_errs,
                    "opener_words": opener_words,
                    "mean_features": mean_feats,
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Full 278-Task tau2-bench 5-Model Sweep"
    )
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--budget-cap-usd", type=float, default=105.0)
    parser.add_argument("--skip-gcs", action="store_true")
    parser.add_argument("--keep-tmp", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("LOGURU_LEVEL", "WARNING")
    os.environ["TAU2_VBRIDGE_MAX_USD"] = str(args.budget_cap_usd)
    register_vertex_bridge()

    repo_root = Path("/home/shreyaspatel/tau2-bench")
    work_dir = Path("/tmp/tau2_full_278_sweep")
    out_dir = repo_root / "src/experiments/user_fidelity/results/full_tau2_278"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_paths = run_all_278_tasks(
        work_dir,
        user_models=USER_MODELS_5,
        max_concurrency=args.max_concurrency,
        skip_gcs=args.skip_gcs,
    )

    print(
        "[eval] Evaluating full D1-D6 + multi-embedding fidelity across all 15 full-domain runs..."
    )
    from tau2.metrics.user_fidelity import EmbeddingProvider, extract_turn_pairs

    emb_cache_dir = work_dir / "_emb_cache"
    emb_cache_dir.mkdir(parents=True, exist_ok=True)
    ref_bundle = load_reference_bundle(
        human_data_dir=repo_root / "data/external_human",
        max_human_turns_embed=600,
        seed=42,
    )
    emb_models = [
        "gemini/text-embedding-004",
        "gemini/gemini-embedding-001",
        "local/char-ngram-256",
    ]
    union_texts_set: dict[str, None] = {
        t: None for t in ref_bundle.get("anchors_128", [])
    }
    for hp in ref_bundle.get("human_turn_pairs", {}).values():
        for t in hp:
            union_texts_set[t] = None

    loaded_runs = []
    for p in run_paths:
        res_obj, calls_obj = load_tau2_results_calls(p)
        loaded_runs.append((p, res_obj, calls_obj))
        for t in extract_turn_pairs(calls_obj, max_pairs=600, seed=42):
            union_texts_set[t] = None

    union_texts = list(union_texts_set.keys())
    for em in emb_models:
        EmbeddingProvider(em, cache_dir=emb_cache_dir).embed(union_texts)

    eval_reports: list[dict[str, Any]] = []
    for p, res_obj, calls_obj in loaded_runs:
        rep = evaluate_simulation_fidelity(
            calls_obj,
            run_name=p.stem,
            domain=res_obj.info.environment_info.domain_name,
            user_llm=res_obj.info.user_info.llm if res_obj.info.user_info else None,
            agent_llm=res_obj.info.agent_info.llm if res_obj.info.agent_info else None,
            reference_bundle=ref_bundle,
            embedding_models=emb_models,
            max_sim_turns_embed=600,
            cache_dir=emb_cache_dir,
            seed=42,
        )
        eval_reports.append(rep)

    cross_spread = compute_cross_model_spread(eval_reports)
    per_call_records = extract_per_call_records(run_paths)

    # Also extract per-call records from shipped gpt-4.1 default runs (airline/retail/telecom)
    shipped_gpt41_paths = [
        repo_root
        / "data/tau2/results/final/gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials.json",
        repo_root
        / "data/tau2/results/final/gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json",
        repo_root
        / "data/tau2/results/final/gpt-4.1-2025-04-14_telecom_default_gpt-4.1-2025-04-14_4trials.json",
    ]
    shipped_records = extract_per_call_records(
        [p for p in shipped_gpt41_paths if p.exists()]
    )

    summary = {
        "num_domains": len(DOMAINS_3),
        "num_tasks_per_model": 278,
        "user_models": USER_MODELS_5,
        "agent_llm": "vbridge/gemini-2.5-flash",
        "spend_summary": get_vbridge_spend_summary(),
        "cross_llm_spread_full_278": cross_spread,
        "runs": eval_reports,
    }
    (out_dir / "full_tau2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "per_call_278x5_records.json").write_text(
        json.dumps(
            {"live_5models": per_call_records, "shipped_gpt41": shipped_records},
        ),
        encoding="utf-8",
    )

    if not args.skip_gcs:
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                "-r",
                f"{out_dir}/*",
                f"{DEFAULT_GCS_PREFIX}/full_tau2_278_results/",
            ],
            check=False,
        )
    if not args.keep_tmp:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"COMPLETE! Full 278-task x 5-model cross-LLM spread: sigma_Pass1={cross_spread.get('sigma_pass1_pp')} pp | spend={get_vbridge_spend_summary()}"
    )


if __name__ == "__main__":
    main()
