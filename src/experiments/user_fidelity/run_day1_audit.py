"""Day 1 Unified Ruler & Cross-Model / Multi-Embedding Baseline Audit.

Executes all Day 1 deliverables from `PROJECT_PLAN.md`:
  1. Zero-cost audit across all shipped files in `data/tau2/results/final/*.json`
     (`gpt-4.1`, `gpt-4.1-mini`, `claude-3-7-sonnet`, `o4-mini` across `airline`,
     `retail`, `telecom`, `telecom-workflow`) against the 3 human baselines
     (`TAU-USI`, `ABCD v1.1`, `RealUserSim`).
  2. Multi-embedding invariance evaluation across 3 distinct embedding models
     (`BAAI/bge-small-en-v1.5`, `gemini/text-embedding-004`, `gemini/gemini-embedding-001`)
     with Spearman rank correlation across embedding families in `K=128` relative
     anchor space.
  3. Optional stratified 25-task live cross-`--user-llm` baseline sweep (`8 airline`
     + `9 retail` + `8 telecom` = `25` tasks) across 4 distinct `--user-llm` models
     with a fixed `--agent-llm` to quantify baseline cross-simulator `pass^1` and
     behavioral (`D1-D5`) variance.
  4. Saves reproducible JSON reports, Markdown tables, and diagnostic plots, and
     syncs bulky caches/simulations to external GCS storage so VM disk stays clean.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from tau2.data_model.simulation import TextRunConfig
from tau2.metrics.user_fidelity import (
    compute_cross_model_spread,
    evaluate_simulation_fidelity,
    load_reference_bundle,
    load_tau2_results_calls,
)
from tau2.run import get_tasks, run_domain

DEFAULT_GCS_PREFIX = "gs://usersim-trace-store-347838016394/tau2_calibrated_user"

DEFAULT_EMBEDDING_MODELS = [
    "gemini/text-embedding-004",
    "gemini/gemini-embedding-001",
    "local/char-ngram-256",
]

DEFAULT_LIVE_USER_LLMS = [
    "vbridge/gemini-2.5-flash",
    "vbridge/gemini-2.5-pro",
    "vbridge/claude-sonnet-4-5@20250929",
    "vbridge/claude-haiku-4-5@20251001",
]


def compute_cross_embedding_rank_correlations(
    runs: list[dict[str, Any]],
    embedding_models: list[str],
    target_ds: str = "abcd",
) -> list[dict[str, Any]]:
    """Compute pairwise Spearman rank correlation of MMD & C2ST across embedding models."""
    pairs_out: list[dict[str, Any]] = []
    norm_models = []
    for r in runs:
        if r.get("embeddings"):
            norm_models = list(r["embeddings"].keys())
            break
    if len(norm_models) < 2:
        return pairs_out

    for i in range(len(norm_models)):
        for j in range(i + 1, len(norm_models)):
            m1, m2 = norm_models[i], norm_models[j]
            mmd1, mmd2, c2st1, c2st2 = [], [], [], []
            for r in runs:
                g1 = (
                    r.get("embeddings", {})
                    .get(m1, {})
                    .get("datasets", {})
                    .get(target_ds)
                )
                g2 = (
                    r.get("embeddings", {})
                    .get(m2, {})
                    .get("datasets", {})
                    .get(target_ds)
                )
                if g1 and g2:
                    mmd1.append(g1["mmd_rbf"])
                    mmd2.append(g2["mmd_rbf"])
                    c2st1.append(g1["c2st_auroc"])
                    c2st2.append(g2["c2st_auroc"])
            if len(mmd1) >= 4:
                rho_mmd, _ = spearmanr(mmd1, mmd2)
                rho_c2st, _ = spearmanr(c2st1, c2st2)
                pairs_out.append(
                    {
                        "model_a": m1,
                        "model_b": m2,
                        "dataset": target_ds,
                        "n_runs": len(mmd1),
                        "spearman_mmd": round(float(rho_mmd), 4),
                        "spearman_c2st": round(float(rho_c2st), 4),
                    }
                )
    return pairs_out


def run_stratified_user_llm_sweep(
    out_sim_dir: Path,
    *,
    user_llms: list[str],
    agent_llm: str = "vbridge/gemini-2.5-flash",
    max_concurrency: int = 6,
) -> list[Path]:
    """Run default `user_simulator` across 4 distinct `--user-llm` models on 25 tasks."""
    from experiments.user_fidelity.vertex_llm_bridge import register_vertex_bridge
    from tau2.data_model.semantic_communication import (
        CommunicateScorer,
        CommunicateScoring,
    )
    from tau2.evaluator import evaluator_nl_assertions

    register_vertex_bridge()
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = agent_llm
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"temperature": 0.0}
    out_sim_dir.mkdir(parents=True, exist_ok=True)

    # Stratified 25-task slice: 8 airline + 9 retail + 8 telecom
    domain_counts = [("airline", 8), ("retail", 9), ("telecom", 8)]
    saved_paths: list[Path] = []

    for domain, n_tasks in domain_counts:
        all_tasks = get_tasks(task_set_name=domain, task_split_name="base")
        step = max(1, len(all_tasks) // n_tasks)
        picked_ids = [str(all_tasks[i * step].id) for i in range(n_tasks)]

        for u_llm in user_llms:
            safe_u = u_llm.split("/")[-1].replace("@", "_")
            save_file = out_sim_dir / f"day1_baseline_{domain}_{safe_u}.json"
            if save_file.exists():
                try:
                    existing, existing_calls = load_tau2_results_calls(save_file)
                    if len(existing.simulations) >= n_tasks and len(existing_calls) > 0:
                        print(
                            f"[skip] Existing run ({len(existing_calls)}/{n_tasks} clean): {save_file.name}"
                        )
                        saved_paths.append(save_file)
                        continue
                except Exception:
                    if save_file.is_dir():
                        shutil.rmtree(save_file, ignore_errors=True)
                    else:
                        save_file.unlink(missing_ok=True)

            print(
                f"[run] domain={domain} ({n_tasks} tasks) | user_llm={u_llm} | agent_llm={agent_llm}"
            )
            cfg = TextRunConfig(
                domain=domain,
                task_ids=picked_ids,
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
                save_to=str(save_file.resolve()),
                auto_resume=True,
            )
            results = run_domain(cfg)
            if not save_file.exists():
                results.save(save_file, format="json")
            saved_paths.append(save_file)

    return saved_paths


def generate_day1_plots(
    audit_data: dict[str, Any],
    figs_dir: Path,
) -> list[Path]:
    """Generate publication-quality Day 1 diagnostic figures."""
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved_figs: list[Path] = []

    human_panels = audit_data["human_panels"]
    final_runs = [
        r
        for r in audit_data["shipped_final_runs"]
        if "_default_" in r["name"] or "_base_" in r["name"]
    ]

    # Figure 1: Sim-to-Human Behavioral Gap on Key Metrics + USI Scores
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    key_metrics = [
        ("wds_per_turn", "Words / Turn"),
        ("lowercase_start_pct", "Lowercase Start %"),
        ("short_turn_pct", "Short Turn (<=3w) %"),
        ("polite_pct", "Politeness %"),
        ("frontload_pct", "Frontload %"),
    ]
    x = np.arange(len(key_metrics))
    width = 0.20

    sim_means = [
        float(np.mean([r["panel"]["metrics"][k] for r in final_runs]))
        for k, _ in key_metrics
    ]
    tau_vals = [human_panels["tau_usi"][k] for k, _ in key_metrics]
    abcd_vals = [human_panels["abcd"][k] for k, _ in key_metrics]
    rus_vals = [human_panels["realusersim"][k] for k, _ in key_metrics]

    ax0 = axes[0]
    ax0.bar(
        x - 1.5 * width,
        sim_means,
        width,
        label="Shipped tau2 UserSim (gpt-4.1)",
        color="#d95f02",
    )
    ax0.bar(x - 0.5 * width, tau_vals, width, label="Human: TAU-USI", color="#1b9e77")
    ax0.bar(
        x + 0.5 * width, abcd_vals, width, label="Human: ABCD v1.1", color="#7570b3"
    )
    ax0.bar(
        x + 1.5 * width, rus_vals, width, label="Human: RealUserSim", color="#66a61e"
    )
    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for _, lbl in key_metrics], rotation=18, ha="right")
    ax0.set_ylabel("Rate (%) or Count")
    ax0.set_title("A. Canonical Behavioral Gap: Shipped Simulator vs. 3 Human Corpora")
    ax0.legend(frameon=True, fontsize=8)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Dimension-level Dice Alignment (D1-D4 + USI) against TAU-USI & ABCD
    dims = ["D1_style", "D2_pacing", "D3_clarification", "D4_affect_reaction", "USI"]
    dim_labels = ["D1 Style", "D2 Pacing", "D3 Clarify", "D4 Affect", "Overall USI"]
    xd = np.arange(len(dims))
    w2 = 0.25

    for idx_ds, (ds_key, ds_title, col) in enumerate(
        [
            ("tau_usi", "vs. TAU-USI Humans", "#1b9e77"),
            ("abcd", "vs. ABCD Humans", "#7570b3"),
            ("realusersim", "vs. RealUserSim Humans", "#66a61e"),
        ]
    ):
        vals = [
            float(np.mean([r["alignment"][ds_key][d] for r in final_runs]))
            for d in dims
        ]
        axes[1].bar(xd + (idx_ds - 1) * w2, vals, w2, label=ds_title, color=col)

    axes[1].axhline(
        92.7,
        color="#222222",
        linestyle="--",
        linewidth=1.1,
        label="Human-Human Ceiling (92.7)",
    )
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(dim_labels, rotation=15, ha="right")
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Sorensen-Dice Fidelity Score (0–100 ↑)")
    axes[1].set_title("B. Baseline Dimension Alignment Across Shipped tau2 Runs")
    axes[1].legend(frameon=True, fontsize=8, loc="lower right")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    f1 = figs_dir / "day1_sim_vs_human_gap.png"
    fig.savefig(f1)
    plt.close(fig)
    saved_figs.append(f1)

    # Figure 2: Cross-LLM Variance (if live sweep runs exist)
    live_runs = audit_data.get("live_sweep_runs") or []
    if live_runs:
        fig2, ax_l = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
        by_ullm: dict[str, list[dict[str, Any]]] = {}
        for lr in live_runs:
            ullm = (
                str(lr.get("user_llm") or lr["name"])
                .split("/")[-1]
                .replace("@20250929", "")
                .replace("@20251001", "")
            )
            by_ullm.setdefault(ullm, []).append(lr)

        models = sorted(by_ullm.keys())
        pass1_means = [
            float(
                np.mean(
                    [
                        x["panel"]["pass_1_pct"]
                        for x in by_ullm[m]
                        if x["panel"]["pass_1_pct"] is not None
                    ]
                )
            )
            for m in models
        ]
        usi_means = [
            float(np.mean([x["alignment"]["tau_usi"]["USI"] for x in by_ullm[m]]))
            for m in models
        ]
        wds_means = [
            float(np.mean([x["panel"]["metrics"]["wds_per_turn"] for x in by_ullm[m]]))
            for m in models
        ]

        xm = np.arange(len(models))
        ax_l[0].bar(xm, pass1_means, width=0.5, color="#386cb0")
        ax_l[0].set_xticks(xm)
        ax_l[0].set_xticklabels(models, rotation=18, ha="right")
        ax_l[0].set_ylabel("Fixed-Agent Pass^1 (%)")
        spread_pp = (
            max(pass1_means) - min(pass1_means) if len(pass1_means) >= 2 else 0.0
        )
        ax_l[0].set_title(
            f"A. Agent Pass^1 Shift Across User LLMs (Range = {spread_pp:.1f} pp)"
        )
        ax_l[0].grid(axis="y", alpha=0.25)

        ax_r = ax_l[1]
        ax_r.bar(
            xm - 0.18,
            usi_means,
            width=0.35,
            label="USI (vs TAU-USI) ↑",
            color="#1b9e77",
        )
        ax_r.bar(
            xm + 0.18, wds_means, width=0.35, label="Words / Turn", color="#e7298a"
        )
        ax_r.set_xticks(xm)
        ax_r.set_xticklabels(models, rotation=18, ha="right")
        ax_r.set_ylabel("Score / Word Count")
        ax_r.set_title("B. Behavioral Drift Across Uncalibrated User LLMs")
        ax_r.legend(frameon=True, fontsize=8)
        ax_r.grid(axis="y", alpha=0.25)

        fig2.tight_layout()
        f2 = figs_dir / "day1_cross_llm_variance.png"
        fig2.savefig(f2)
        plt.close(fig2)
        saved_figs.append(f2)

    return saved_figs


def write_markdown_summary(audit_data: dict[str, Any], md_path: Path) -> None:
    """Write reproducible Day 1 Markdown summary tables."""
    lines: list[str] = []
    lines.append(
        "# Day 1 Baseline Audit: `tau2 user-fidelity` Across Shipped Runs, User LLMs & Embeddings\n"
    )

    hp = audit_data["human_panels"]
    lines.append("## 1. Human Reference Baselines (`D1–D4` Highlights)\n")
    lines.append(
        "| Dataset | License / Role | Wds/Turn | ShortTurn% | Lowcase% | NoTermPunct% | Polite% | Frontload% | IDs/Turn |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ds, role in [
        ("tau_usi", "CC-BY-NC (Held-Out Eval Only)"),
        ("abcd", "MIT (Test Split, N=1,004)"),
        ("realusersim", "ODC-BY (Held-Out Test, N=600)"),
    ]:
        m = hp[ds]
        lines.append(
            f"| **{ds}** | {role} | {m['wds_per_turn']:.1f} | {m['short_turn_pct']:.1f}% | "
            f"{m['lowercase_start_pct']:.1f}% | {m['no_terminal_punct_pct']:.1f}% | "
            f"{m['polite_pct']:.1f}% | {m['frontload_pct']:.1f}% | {m['ids_per_turn']:.2f} |"
        )
    lines.append("")

    lines.append(
        "## 2. Audit of Official Shipped `data/tau2/results/final/*.json` Runs\n"
    )
    lines.append(
        "| Run File | Domain | Agent LLM | User LLM | Calls | Wds/Turn | Lowcase% | Polite% | D1 | D2 | D3 | D4 | USI(TAU)↑ | USI(ABCD)↑ | USI(RUS)↑ | Pass^1 |"
    )
    lines.append(
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for r in audit_data["shipped_final_runs"]:
        if r["panel"].get("num_user_turns", 0) == 0:
            continue
        m = r["panel"]["metrics"]
        al = r["alignment"]
        tau = al["tau_usi"]
        p1 = r["panel"].get("pass_1_pct")
        p1_str = f"{p1:.1f}%" if p1 is not None else "—"
        lines.append(
            f"| `{r['name']}` | {r['domain']} | {r['agent_llm']} | {r['user_llm']} | "
            f"{r['panel']['num_calls']} | {m['wds_per_turn']:.1f} | {m['lowercase_start_pct']:.2f}% | "
            f"{m['polite_pct']:.1f}% | {tau['D1_style']:.1f} | {tau['D2_pacing']:.1f} | "
            f"{tau['D3_clarification']:.1f} | {tau['D4_affect_reaction']:.1f} | "
            f"**{tau['USI']:.1f}** | {al['abcd']['USI']:.1f} | {al['realusersim']['USI']:.1f} | "
            f"{p1_str} |"
        )
    lines.append("")

    if audit_data.get("embedding_rank_correlations"):
        lines.append(
            "## 3. Cross-Embedding Relative Anchor Invariance (3 Distinct Embedding Models)\n"
        )
        lines.append(
            "| Embedding Model A | Embedding Model B | Human Ref | N Runs | Spearman ρ (RBF-MMD) | Spearman ρ (C2ST AUROC) |"
        )
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
        for row in audit_data["embedding_rank_correlations"]:
            lines.append(
                f"| `{row['model_a']}` | `{row['model_b']}` | {row['dataset']} | "
                f"{row['n_runs']} | **{row['spearman_mmd']:.3f}** | **{row['spearman_c2st']:.3f}** |"
            )
        lines.append("")

    if audit_data.get("live_sweep_runs"):
        lines.append(
            "## 4. Stratified 25-Task Multi-`--user-llm` Baseline Sweep (Fixed Agent = `gemini-2.5-flash`)\n"
        )
        lines.append(
            "| Domain | User LLM | Tasks | Wds/Turn | Lowcase% | Polite% | USI(TAU)↑ | USI(ABCD)↑ | USI(RUS)↑ | Agent Pass^1 |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in audit_data["live_sweep_runs"]:
            if r["panel"].get("num_user_turns", 0) == 0:
                continue
            m = r["panel"]["metrics"]
            al = r["alignment"]
            p1 = r["panel"].get("pass_1_pct")
            p1_str = f"{p1:.1f}%" if p1 is not None else "—"
            lines.append(
                f"| {r['domain']} | `{r['user_llm']}` | {r['panel']['num_calls']} | "
                f"{m['wds_per_turn']:.1f} | {m['lowercase_start_pct']:.1f}% | {m['polite_pct']:.1f}% | "
                f"**{al['tau_usi']['USI']:.1f}** | {al['abcd']['USI']:.1f} | {al['realusersim']['USI']:.1f} | "
                f"**{p1_str}** |"
            )
        sp = audit_data.get("live_cross_llm_spread")
        if sp:
            lines.append(
                f"\n**Measured Baseline Cross-LLM Instability (`D6`):** "
                f"`σ_LLM(Pass^1) = {sp['sigma_pass1_pp']} pp`, "
                f"`σ_LLM(USI) = {sp['sigma_usi_pts']} pts`, "
                f"`σ_LLM(D1–D4) = {sp['sigma_d1_d4_mean']}`.\n"
            )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sync_to_gcs(local_dir: Path, gcs_uri: str) -> None:
    """Sync bulky experiment outputs/caches to external GCS storage."""
    if shutil.which("gcloud") is None:
        return
    subprocess.run(
        ["gcloud", "storage", "rsync", "-r", str(local_dir), gcs_uri],
        check=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Day 1 tau2 user-fidelity baseline audit"
    )
    parser.add_argument(
        "--final-glob",
        default="data/tau2/results/final/*.json",
        help="Glob for official shipped tau2 results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("src/experiments/user_fidelity/results/day1"),
        help="Directory for compact JSON/Markdown/figure outputs",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=Path("/tmp/tau2_user_fidelity_scratch"),
        help="Ephemeral scratch directory for bulky embedding/sim files before GCS offload",
    )
    parser.add_argument(
        "--gcs-prefix",
        default=DEFAULT_GCS_PREFIX,
        help="External GCS prefix for offloading bulky caches and raw simulation sweeps",
    )
    parser.add_argument(
        "--run-live-sweep",
        action="store_true",
        help="Also run the 25-task stratified multi-user-LLM live baseline sweep",
    )
    parser.add_argument(
        "--max-embed-turns",
        type=int,
        default=350,
        help="Max delexicalized turn pairs embedded per run",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    emb_cache_dir = args.scratch_dir / "emb_cache"
    emb_cache_dir.mkdir(parents=True, exist_ok=True)

    print("=== Loading Human Reference Bundle (TAU-USI + ABCD + RealUserSim) ===")
    ref = load_reference_bundle(
        human_data_dir=Path("data/external_human"),
        max_human_turns_embed=args.max_embed_turns,
        seed=42,
    )

    emb_models = list(DEFAULT_EMBEDDING_MODELS)
    if os.getenv("OPENAI_API_KEY"):
        emb_models.append("openai/text-embedding-3-small")

    json_out = args.output_dir / "day1_full_audit.json"
    if args.run_live_sweep and json_out.exists():
        print(f"=== Reusing cached 26-file shipped audit from {json_out} ===")
        cached_audit = json.loads(json_out.read_text(encoding="utf-8"))
        shipped_reports = cached_audit["shipped_final_runs"]
        primary_shipped = [
            r
            for r in shipped_reports
            if ("_default_" in r["name"] or "_base_" in r["name"])
        ]
        rank_corrs = cached_audit.get("embedding_rank_correlations", [])
    else:
        final_files = sorted(Path(".").glob(args.final_glob))
        print(
            f"=== Auditing {len(final_files)} Shipped Runs in data/tau2/results/final ==="
        )

        from tau2.metrics.user_fidelity import EmbeddingProvider, extract_turn_pairs

        loaded_shipped = []
        union_texts_set: dict[str, None] = {t: None for t in ref.get("anchors_128", [])}
        for hp in ref.get("human_turn_pairs", {}).values():
            for t in hp:
                union_texts_set[t] = None

        for fp in final_files:
            results, calls = load_tau2_results_calls(fp)
            is_primary = ("_default_" in fp.name) or ("_base_" in fp.name)
            loaded_shipped.append((fp, results, calls, is_primary))
            if is_primary:
                for t in extract_turn_pairs(
                    calls, max_pairs=args.max_embed_turns, seed=42
                ):
                    union_texts_set[t] = None

        union_texts = list(union_texts_set.keys())
        print(
            f"=== Pre-warming {len(union_texts)} unique delexicalized turns across {len(emb_models)} embedding models ==="
        )
        for em in emb_models:
            print(f"  -> Embedding batch with {em} ...")
            EmbeddingProvider(em, cache_dir=emb_cache_dir).embed(union_texts)

        # Run full multi-embedding geometry on the 14 primary default/base runs, and D1-D6 lexical on all 26
        shipped_reports = []
        for idx, (fp, results, calls, is_primary) in enumerate(loaded_shipped, 1):
            active_embs = emb_models if is_primary else []
            print(
                f"  [{idx}/{len(final_files)}] {fp.name} ({len(calls)} calls, embs={len(active_embs)})"
            )
            rep = evaluate_simulation_fidelity(
                calls,
                run_name=fp.stem,
                domain=results.info.environment_info.domain_name,
                user_llm=results.info.user_info.llm if results.info.user_info else None,
                agent_llm=results.info.agent_info.llm
                if results.info.agent_info
                else None,
                reference_bundle=ref,
                embedding_models=active_embs,
                max_sim_turns_embed=args.max_embed_turns,
                cache_dir=emb_cache_dir,
                seed=42,
            )
            shipped_reports.append(rep)

        primary_shipped = [
            r
            for r in shipped_reports
            if ("_default_" in r["name"] or "_base_" in r["name"])
        ]
        rank_corrs = []
        for ds_name in ("abcd", "realusersim"):
            rank_corrs.extend(
                compute_cross_embedding_rank_correlations(
                    primary_shipped, emb_models, target_ds=ds_name
                )
            )

    live_reports: list[dict[str, Any]] = []
    live_spread = None
    if args.run_live_sweep:
        print("=== Running Stratified 25-Task Multi-User-LLM Baseline Sweep ===")
        live_sim_dir = args.scratch_dir / "live_sims"
        sim_paths = run_stratified_user_llm_sweep(
            live_sim_dir,
            user_llms=DEFAULT_LIVE_USER_LLMS,
        )
        for sp in sim_paths:
            res, calls = load_tau2_results_calls(sp)
            rep = evaluate_simulation_fidelity(
                calls,
                run_name=sp.stem,
                domain=res.info.environment_info.domain_name,
                user_llm=res.info.user_info.llm if res.info.user_info else None,
                agent_llm=res.info.agent_info.llm if res.info.agent_info else None,
                reference_bundle=ref,
                embedding_models=emb_models,
                max_sim_turns_embed=args.max_embed_turns,
                cache_dir=emb_cache_dir,
                seed=42,
            )
            live_reports.append(rep)
        live_spread = compute_cross_model_spread(live_reports)

    audit_payload = {
        "human_panels": ref["panels"],
        "embedding_models": emb_models,
        "shipped_final_runs": shipped_reports,
        "shipped_cross_agent_spread": compute_cross_model_spread(primary_shipped),
        "embedding_rank_correlations": rank_corrs,
        "live_sweep_runs": live_reports,
        "live_cross_llm_spread": live_spread,
    }

    json_out = args.output_dir / "day1_full_audit.json"
    md_out = args.output_dir / "day1_baseline_table.md"
    figs_dir = args.output_dir / "figs"

    json_out.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
    write_markdown_summary(audit_payload, md_out)
    figs = generate_day1_plots(audit_payload, figs_dir)

    print(f"Saved JSON audit -> {json_out}")
    print(f"Saved Markdown summary -> {md_out}")
    print(f"Saved figures -> {[str(f) for f in figs]}")

    if args.gcs_prefix:
        print(f"=== Syncing bulky caches & artifacts to {args.gcs_prefix} ===")
        sync_to_gcs(args.output_dir, f"{args.gcs_prefix}/day1_results")
        sync_to_gcs(args.scratch_dir, f"{args.gcs_prefix}/day1_scratch")
        # Clean ephemeral scratch caches to keep shared VM disk uncrowded
        shutil.rmtree(args.scratch_dir / "hf_cache", ignore_errors=True)


if __name__ == "__main__":
    main()
