"""Exact Bijective Task-Paired Join Between Raw `cmu-lti/tau-usi` (495 Human Runs)
and Full `tau2-bench` Simulator Sweeps (`airline` 50 + `retail` 114).

Strictly read-only evaluation (respecting CC-BY-NC-4.0 + No-LLM-Training license:
zero `tau-usi` text is ever written to prompts, anchors, or reference bundles).

Performs:
  1. Exact 1-to-1 bipartite task matching (`scipy.optimize.linear_sum_assignment`)
     between `TAU-USI` (`50` airline + `115` retail) and `tau2-bench` (`50` airline +
     `114` retail = `164` matched tasks), overcoming the numeric task-index reordering
     in `airline` (`only 1/50` share the same numeric ID!).
  2. Empirical `D1-D5` panel audit on all `495` real Prolific human trajectories vs.
     published macro rates.
  3. Task-paired `113`-feature Human-vs-Sim analysis (`Sim_task_t - Mean_3_Humans_task_t`)
     across all `164` matched tasks and `6` simulator backbones (`5` live + `gpt-4.1`),
     plus 5-fold Task-Grouped C2ST ablation (`D1-D4` vs. `All 113` vs. `Orthogonal Residual`).
  4. Per-task `Pass^1` calibration (`ECE`), task-difficulty rank correlation
     (`Spearman rho` between Human task pass rate and Simulator pass rate), and
     Human subjective survey ("Task completed") vs. objective DB `reward` illusion rate.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr, ttest_1samp
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from experiments.user_fidelity.exhaustive_features import extract_110plus_features
from experiments.user_fidelity.run_ground_up_discovery import (
    ALL_D1_D4_PROXY_FEATURES,
    _benjamini_hochberg,
)
from tau2.metrics.user_fidelity import (
    DEFAULT_PUBLISHED_HUMAN_PANELS,
    aggregate_behavioral_panel,
    compute_ece,
    load_tau_usi_calls,
)

DEFAULT_GCS_PREFIX = "gs://usersim-trace-store-347838016394/tau2_calibrated_user"

_STOP_TOKS = {
    "you",
    "your",
    "the",
    "and",
    "for",
    "are",
    "want",
    "with",
    "not",
    "that",
    "have",
    "from",
    "this",
    "will",
    "can",
    "prefer",
    "would",
    "like",
    "also",
}


def _tok_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9#]{3,}", text.lower())) - _STOP_TOKS


def build_bijective_task_map(
    raw_tau_usi: dict[str, dict[str, Any]], repo_root: Path
) -> dict[str, dict[str, str]]:
    """Map `tau_usi` split index (`airline:k`, `retail:k`) -> exact `tau2-bench` `task_id`."""
    mapping: dict[str, dict[str, str]] = {"airline": {}, "retail": {}}
    match_stats: dict[str, Any] = {}

    for dom in ("airline", "retail"):
        t2_tasks = json.loads(
            (repo_root / f"data/tau2/domains/{dom}/tasks.json").read_text(
                encoding="utf-8"
            )
        )
        t2_ids = [str(t["id"]) for t in t2_tasks]
        t2_toks = [_tok_set(json.dumps(t["user_scenario"])) for t in t2_tasks]

        tu_indices: list[str] = []
        tu_toks: list[set[str]] = []
        for k, rec in sorted(raw_tau_usi.items()):
            if not k.startswith(dom + "_") or "_ann" in k:
                continue
            idx_s = k.split("_")[1]
            c1 = rec["conversation"][1]["content"]
            m_c = re.search(r"<\|canvas\|>(.*?)<\|/canvas\|>", c1, re.S)
            body = m_c.group(1) if m_c else c1
            body = re.split(r"\*\*(?:You may start with|Rules|Finish the Task):", body)[
                0
            ]
            tu_indices.append(idx_s)
            tu_toks.append(_tok_set(body))

        sim_mat = np.zeros((len(tu_indices), len(t2_ids)), dtype=np.float64)
        for i, ut in enumerate(tu_toks):
            for j, tt in enumerate(t2_toks):
                sim_mat[i, j] = len(ut & tt) / max(1, len(ut | tt))

        row_ind, col_ind = linear_sum_assignment(-sim_mat)
        jaccards = []
        same_numeric = 0
        for r_i, c_j in zip(row_ind, col_ind):
            tu_k = tu_indices[int(r_i)]
            t2_k = t2_ids[int(c_j)]
            mapping[dom][tu_k] = t2_k
            jaccards.append(float(sim_mat[r_i, c_j]))
            if tu_k == t2_k:
                same_numeric += 1
        match_stats[dom] = {
            "tau_usi_unique_tasks": len(tu_indices),
            "tau2_tasks": len(t2_ids),
            "bijective_matched_pairs": len(row_ind),
            "same_numeric_id_count": same_numeric,
            "min_jaccard": round(float(min(jaccards)), 3),
            "median_jaccard": round(float(np.median(jaccards)), 3),
        }
    return {"map": mapping, "stats": match_stats}


def extract_human_call_features(call) -> dict[str, float]:
    turn_feats: list[dict[str, float]] = []
    last_agent = ""
    prefix_hist: list[dict[str, str]] = []
    u_idx = 0
    for t in call.turns:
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
            turn_feats.append(tf)
            prefix_hist.append({"role": "user", "content": t.text})
            u_idx += 1
    if not turn_feats:
        return {}
    return {k: float(np.mean([d[k] for d in turn_feats])) for k in turn_feats[0]}


def main() -> None:
    repo_root = Path("/home/shreyaspatel/tau2-bench")
    tau_usi_dir = repo_root / "data/external_human/tau_usi"
    raw_json_path = tau_usi_dir / "data/tau_bench_tasks_unified.json"
    raw_tu = json.loads(raw_json_path.read_text(encoding="utf-8"))

    tmap_bundle = build_bijective_task_map(raw_tu, repo_root)
    tmap = tmap_bundle["map"]

    # 1. Load all 495 human calls via patched `load_tau_usi_calls` and compute empirical D1-D5 panel
    human_calls_all = load_tau_usi_calls(tau_usi_dir, quality_passed_only=False)
    human_calls_qp = load_tau_usi_calls(tau_usi_dir, quality_passed_only=True)
    emp_panel_all = aggregate_behavioral_panel(human_calls_all)
    emp_panel_qp = aggregate_behavioral_panel(human_calls_qp)
    pub_panel = DEFAULT_PUBLISHED_HUMAN_PANELS["tau_usi"]

    # 2. Survey vs Objective DB Reward Illusion Analysis across all 495 human runs
    n_survey = 0
    perceived_success = 0
    obj_success = 0
    illusion_false_pos = 0  # Human says Yes completed, DB reward == 0
    false_neg = 0  # Human says No/Partial, DB reward == 1
    overall_scores_pass: list[float] = []
    overall_scores_fail: list[float] = []

    for rec in raw_tu.values():
        rew = float(rec.get("reward") or 0.0)
        surv = rec.get("survey") or {}
        ts_ans = str((surv.get("task_success") or {}).get("answer") or "")
        ov_ans = (surv.get("overall_score") or {}).get("answer")
        if ts_ans:
            n_survey += 1
            h_yes = ts_ans.lower().startswith("yes")
            db_yes = rew >= 0.999
            if h_yes:
                perceived_success += 1
            if db_yes:
                obj_success += 1
            if h_yes and not db_yes:
                illusion_false_pos += 1
            if (not h_yes) and db_yes:
                false_neg += 1
        try:
            ov_num = float(str(ov_ans).split()[0])
            if rew >= 0.999:
                overall_scores_pass.append(ov_num)
            else:
                overall_scores_fail.append(ov_num)
        except Exception:
            pass

    survey_audit = {
        "total_annotated_runs": n_survey,
        "objective_db_pass_pct": round(100.0 * obj_success / max(1, n_survey), 2),
        "human_perceived_success_pct": round(
            100.0 * perceived_success / max(1, n_survey), 2
        ),
        "illusion_of_success_pct_of_all_runs": round(
            100.0 * illusion_false_pos / max(1, n_survey), 2
        ),
        "illusion_rate_among_db_failures_pct": round(
            100.0 * illusion_false_pos / max(1, n_survey - obj_success), 2
        ),
        "false_negative_pct_of_all_runs": round(
            100.0 * false_neg / max(1, n_survey), 2
        ),
        "mean_overall_rating_when_db_pass": round(
            float(np.mean(overall_scores_pass)), 3
        ),
        "mean_overall_rating_when_db_fail": round(
            float(np.mean(overall_scores_fail)), 3
        ),
    }

    # 3. Group human runs by exact mapped `(domain, tau2_task_id)`
    human_by_t2: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in human_calls_all:
        if not c.task_id or ":" not in c.task_id:
            continue
        dom, tu_k = c.task_id.split(":", 1)
        t2_tid = tmap.get(dom, {}).get(tu_k)
        if t2_tid is None:
            continue
        feats = extract_human_call_features(c)
        if feats:
            human_by_t2.setdefault((dom, t2_tid), []).append(
                {
                    "call_id": c.call_id,
                    "reward": float(c.reward or 0.0),
                    "num_user_turns": sum(
                        1 for t in c.turns if t.role == "user" and t.text
                    ),
                    "mean_features": feats,
                }
            )

    # 4. Load our 5 live 278-task simulator runs + shipped gpt-4.1 runs
    per_call_path = (
        repo_root
        / "src/experiments/user_fidelity/results/full_tau2_278/per_call_278x5_records.json"
    )
    rec_bundle = json.loads(per_call_path.read_text(encoding="utf-8"))
    live_recs = [
        r for r in rec_bundle["live_5models"] if r["domain"] in {"airline", "retail"}
    ]
    gpt41_recs = [
        r for r in rec_bundle["shipped_gpt41"] if r["domain"] in {"airline", "retail"}
    ]

    sim_by_model_task: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {}
    for r in live_recs:
        mshort = r["user_llm"].removeprefix("vbridge/").split("@")[0].split("/")[-1]
        sim_by_model_task.setdefault(mshort, {}).setdefault(
            (r["domain"], str(r["task_id"])), []
        ).append(r)
    for r in gpt41_recs:
        sim_by_model_task.setdefault("gpt-4.1 (shipped)", {}).setdefault(
            (r["domain"], str(r["task_id"])), []
        ).append(r)

    # 5. Per-Task Pass^1 Calibration & Difficulty Concordance across the 164 matched tasks
    matched_keys = sorted(human_by_t2.keys())
    task_pass_calibration: dict[str, Any] = {}
    for dom in ("airline", "retail", "combined_164"):
        keys_sub = [k for k in matched_keys if dom == "combined_164" or k[0] == dom]
        h_rates = np.array(
            [np.mean([x["reward"] for x in human_by_t2[k]]) for k in keys_sub]
        )
        dom_entry: dict[str, Any] = {
            "num_tasks": len(keys_sub),
            "human_pass_rate_pct": round(100.0 * float(h_rates.mean()), 2),
            "models": {},
        }
        for mname, mdict in sorted(sim_by_model_task.items()):
            if not all(k in mdict for k in keys_sub):
                continue
            s_rates = np.array(
                [np.mean([x["passed"] for x in mdict[k]]) for k in keys_sub]
            )
            r_p, pv_p = pearsonr(h_rates, s_rates)
            r_s, pv_s = spearmanr(h_rates, s_rates)
            sim_dict = {
                f"{k[0]}:{k[1]}": float(s_rates[idx_k])
                for idx_k, k in enumerate(keys_sub)
            }
            hum_dict = {
                f"{k[0]}:{k[1]}": float(h_rates[idx_k])
                for idx_k, k in enumerate(keys_sub)
            }
            ece_res = compute_ece(sim_dict, hum_dict, num_bins=4)
            dom_entry["models"][mname] = {
                "sim_pass_rate_pct": round(100.0 * float(s_rates.mean()), 2),
                "pass_gap_vs_human_pp": round(
                    100.0 * float(s_rates.mean() - h_rates.mean()), 2
                ),
                "task_pearson_r": round(float(r_p), 4),
                "task_spearman_rho": round(float(r_s), 4),
                "task_spearman_p": round(float(pv_s), 4),
                "mean_abs_task_error_pp": round(
                    100.0 * float(np.mean(np.abs(s_rates - h_rates))), 2
                ),
                "ece_pp": round(float(ece_res["ece_pp"]), 2) if ece_res else None,
            }
        task_pass_calibration[dom] = dom_entry

    # 6. Exact Task-Paired 113-Feature Human-vs-Sim Analysis on the 164 `tau-bench` tasks!
    feat_names = sorted(next(iter(human_by_t2.values()))[0]["mean_features"].keys())
    F = len(feat_names)
    live_model_names = sorted(m for m in sim_by_model_task if m != "gpt-4.1 (shipped)")

    H_mat = np.vstack(
        [
            np.mean(
                [[x["mean_features"][fn] for fn in feat_names] for x in human_by_t2[k]],
                axis=0,
            )
            for k in matched_keys
        ]
    )  # (164, F)
    S_list = []
    for mname in live_model_names:
        S_m = np.vstack(
            [
                np.mean(
                    [
                        [x["mean_features"][fn] for fn in feat_names]
                        for x in sim_by_model_task[mname][k]
                    ],
                    axis=0,
                )
                for k in matched_keys
            ]
        )
        S_list.append(S_m)
    S_mat = np.stack(S_list, axis=1)  # (164, 5, F)
    Delta = (S_mat - H_mat[:, None, :]).mean(axis=1)  # (164, F)

    dz_vals = np.zeros(F)
    pvals = np.ones(F)
    for j in range(F):
        v = Delta[:, j]
        sd = float(np.std(v, ddof=1))
        if sd > 1e-12:
            dz_vals[j] = float(np.mean(v) / sd)
            _, pv = ttest_1samp(v, 0.0)
            pvals[j] = float(pv) if not np.isnan(pv) else 1.0
    qvals = _benjamini_hochberg(pvals)

    tau_usi_paired_features = []
    for j, fn in enumerate(feat_names):
        m_deltas = [
            float((S_mat[:, m_i, j] - H_mat[:, j]).mean())
            for m_i in range(len(live_model_names))
        ]
        same_sign = sum(1 for md in m_deltas if np.sign(md) == np.sign(dz_vals[j]))
        tau_usi_paired_features.append(
            {
                "feature": fn,
                "in_d1_d4": fn in ALL_D1_D4_PROXY_FEATURES,
                "tau_usi_human_mean": round(float(H_mat[:, j].mean()), 4),
                "tau2_sim5_mean": round(float(S_mat[:, :, j].mean()), 4),
                "paired_cohen_dz": round(float(dz_vals[j]), 4),
                "abs_paired_dz": round(abs(float(dz_vals[j])), 4),
                "fdr_q": float(f"{qvals[j]:.3e}"),
                "n_models_same_sign": int(same_sign),
            }
        )
    tau_usi_paired_features.sort(key=lambda d: d["abs_paired_dz"], reverse=True)

    # 7. Task-Grouped C2ST Ablation directly on TAU-USI 164 tasks (Human vs Sim, D1-D4 vs All 113 vs Orthogonal Residual!)
    rng = np.random.default_rng(42)
    pick_m = rng.integers(0, len(live_model_names), size=len(matched_keys))
    S_one = np.vstack([S_mat[i, pick_m[i]] for i in range(len(matched_keys))])
    X_bin = np.vstack([H_mat, S_one])
    y_bin = np.array([0] * len(matched_keys) + [1] * len(matched_keys))
    grp = np.array(list(range(len(matched_keys))) + list(range(len(matched_keys))))

    d14_idx = [
        feat_names.index(fn) for fn in ALL_D1_D4_PROXY_FEATURES if fn in feat_names
    ]
    non_d14_idx = [i for i in range(F) if i not in d14_idx]

    def _c2st(M_in: np.ndarray) -> float:
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(y_bin))
        for tr, te in gkf.split(M_in, y_bin, grp):
            sc = StandardScaler()
            Xtr = sc.fit_transform(M_in[tr])
            Xte = sc.transform(M_in[te])
            clf = LogisticRegression(C=0.5, max_iter=1000)
            clf.fit(Xtr, y_bin[tr])
            oof[te] = clf.predict_proba(Xte)[:, 1]
        return float(roc_auc_score(y_bin, oof))

    X_orth = np.zeros_like(X_bin[:, non_d14_idx])
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(X_bin, y_bin, grp):
        sc = StandardScaler()
        Ztr = sc.fit_transform(X_bin[tr][:, d14_idx])
        Zte = sc.transform(X_bin[te][:, d14_idx])
        reg = Ridge(alpha=10.0)
        reg.fit(Ztr, X_bin[tr][:, non_d14_idx])
        X_orth[te] = X_bin[te][:, non_d14_idx] - reg.predict(Zte)

    tau_usi_c2st = {
        "c2st_d1_d4_only": round(_c2st(X_bin[:, d14_idx]), 4),
        "c2st_all_113_features": round(_c2st(X_bin), 4),
        "c2st_non_d1_d4_orthogonal_residual": round(_c2st(X_orth), 4),
    }

    # Plot: Exact 164-Task TAU-USI Human vs Sim Comparison
    out_dir = repo_root / "src/experiments/user_fidelity/results/ground_up_discovery"
    figs_dir = out_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
    models_plot = ["TAU-USI Humans\n(N=492, gpt-5.2 agt)"] + [
        m for m in sorted(task_pass_calibration["airline"]["models"].keys())
    ]
    air_vals = [task_pass_calibration["airline"]["human_pass_rate_pct"]] + [
        task_pass_calibration["airline"]["models"][m]["sim_pass_rate_pct"]
        for m in sorted(task_pass_calibration["airline"]["models"].keys())
    ]
    ret_vals = [task_pass_calibration["retail"]["human_pass_rate_pct"]] + [
        task_pass_calibration["retail"]["models"][m]["sim_pass_rate_pct"]
        for m in sorted(task_pass_calibration["retail"]["models"].keys())
    ]
    xp = np.arange(len(models_plot))
    w = 0.36
    axes[0].bar(
        xp - w / 2,
        air_vals,
        w,
        label="Airline (50 Exact Matched Tasks)",
        color="#1b9e77",
    )
    axes[0].bar(
        xp + w / 2,
        ret_vals,
        w,
        label="Retail (114 Exact Matched Tasks)",
        color="#d95f02",
    )
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(
        [
            m.replace(" (shipped)", "\n(gpt-4.1 agt)")
            .replace("claude-", "c-")
            .replace("gemini-2.5-", "g2.5-")
            for m in models_plot
        ],
        fontsize=7.8,
    )
    axes[0].set_ylabel("Task Pass Rate (%)")
    axes[0].set_title(
        "Exact 164-Task Bijective Join: Real TAU-USI Humans vs. Simulators"
    )
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    top10 = tau_usi_paired_features[:10][::-1]
    cols = ["#7570b3" if r["in_d1_d4"] else "#e7298a" for r in top10]
    axes[1].barh(
        [r["feature"] for r in top10], [r["paired_cohen_dz"] for r in top10], color=cols
    )
    axes[1].axvline(0.0, color="#333333", lw=1.0)
    axes[1].set_xlabel("Task-Paired Cohen's d_z (Sim - Real TAU-USI Human)")
    axes[1].set_title(
        "Top 10 Ground-Up Gaps on Exact 164 TAU-USI Tasks\n(Pink = Missed by D1–D4, Purple = In D1–D4)"
    )
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig_path = figs_dir / "tau_usi_exact_164task_human_vs_sim.png"
    fig.savefig(fig_path)
    plt.close(fig)

    out_payload = {
        "bijective_task_mapping_stats": tmap_bundle["stats"],
        "empirical_tau_usi_human_panel_495": {
            "num_calls_all": emp_panel_all["num_calls"],
            "num_user_turns_all": emp_panel_all["num_user_turns"],
            "pass_1_pct_all": emp_panel_all["pass_1_pct"],
            "metrics_all_495": emp_panel_all["metrics"],
            "metrics_quality_passed_478": emp_panel_qp["metrics"],
            "published_macro_reference": pub_panel,
        },
        "human_survey_vs_db_reward_audit": survey_audit,
        "exact_164_task_pass_calibration": task_pass_calibration,
        "tau_usi_164_task_c2st_ablation": tau_usi_c2st,
        "top_25_tau_usi_task_paired_features": tau_usi_paired_features[:25],
    }
    out_json = out_dir / "tau_usi_exact_join_results.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            str(out_json),
            str(fig_path),
            f"{DEFAULT_GCS_PREFIX}/ground_up_discovery/",
        ],
        check=False,
    )
    print("Saved exact TAU-USI join ->", out_json)


if __name__ == "__main__":
    main()
