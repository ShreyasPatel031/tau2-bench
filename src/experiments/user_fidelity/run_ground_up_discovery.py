"""Ground-Up Empirical Discovery of the Human-vs-Sim Gap & Literature Falsification.

Implements a hypothesis-agnostic, bottom-up statistical protocol across:
  1. Context-Matched Paired Counterfactuals (`1,000` contexts x `(Human + 5 Sims)` = `6,000` turns)
     from `ABCD` + `RealUserSim` — zero agent/scenario confounding.
  2. Multi-Turn Rollouts (`1,000` Option B rollouts on `ABCD` + `RealUserSim`).
  3. Full Un-Subsampled `tau2-bench` (`278` tasks x `5` live User LLMs = `1,390` trajectories,
     plus official `gpt-4.1` runs).

Answers four core scientific questions from data:
  Q1 (Ground-Up Axes): When context and goal are held strictly identical, what are the
      statistically significant orthogonal axes separating Human from Simulator turns
      above the Human-vs-Human split-half noise floor — in both unconstrained embedding
      space (`768d` & `3072d` delexicalized contextual embeddings) and `113` unpruned
      candidate features?
  Q2 (Universal vs. Model-Family vs. Trajectory Emergence): How much of the gap is a
      universal LLM prior shared across Gemini, Claude, and GPT-OSS vs. model-family
      quirks vs. multi-turn trajectory compounding?
  Q3 (Benchmark Coupling on Full 278-Task `tau2-bench`): Which empirical axes actually
      drive within-task `Pass^1` inflation, premature stopping, and cross-LLM variance
      (`sigma_LLM`), and which genuine Human-vs-Sim gaps is `tau2-bench` blind to?
  Q4 (`D1-D4` & `TAU-USI` Falsification / Alignment): How much of the real Human-vs-Sim
      signal do `D1-D4` capture vs. miss (orthogonalized residual C2ST & embedding R^2),
      and where does `TAU-USI`'s `USI` Sørensen-Dice index agree with vs. fail to predict
      `tau2-bench` behavior (especially on dual-control `telecom`)?
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_1samp
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

DEFAULT_GCS_PREFIX = "gs://usersim-trace-store-347838016394/tau2_calibrated_user"

# Canonical D1-D4 mapping inside our 113-feature bank for explicit ablation/residual tests
D1_STYLE_FEATURES = [
    "word_count",
    "is_short_turn_le5",
    "is_ack_only",
    "starts_lowercase",
    "no_terminal_punct",
    "has_dash",
    "polite_count",
    "has_polite",
    "trigram_rep_rate",
    "identity_confusion_present",
]
D2_PACING_FEATURES = [
    "structured_id_count",
    "has_structured_id",
    "entity_density_per_word",
    "number_token_count",
]
D3_EPISTEMIC_CLARIFY_FEATURES = [
    "uncertainty_count",
    "has_uncertainty",
    "certainty_count",
    "has_certainty",
    "clarify_q_count",
    "info_question_present",
    "multi_q_answered_all",
]
D4_AFFECT_FRICTION_FEATURES = [
    "emotion_count",
    "has_emotion",
    "accusation_count",
    "pushback_q_count",
    "self_repair_present",
    "escalation_present",
    "refusal_accept_present",
]
ALL_D1_D4_PROXY_FEATURES = sorted(
    set(
        D1_STYLE_FEATURES
        + D2_PACING_FEATURES
        + D3_EPISTEMIC_CLARIFY_FEATURES
        + D4_AFFECT_FRICTION_FEATURES
    )
)


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[order[i]] = val
        prev = val
    return q


def _varimax(
    Phi: np.ndarray, gamma: float = 1.0, q: int = 40, tol: float = 1e-6
) -> np.ndarray:
    """Orthogonal Varimax rotation so ground-up factors align cleanly with interpretable mechanisms."""
    p, k = Phi.shape
    R = np.eye(k)
    d = 0.0
    for _ in range(q):
        d_old = d
        Lambda = Phi @ R
        u, s, vh = np.linalg.svd(
            Phi.T
            @ (Lambda**3 - (gamma / p) * Lambda @ np.diag(np.diag(Lambda.T @ Lambda)))
        )
        R = u @ vh
        d = float(np.sum(s))
        if d_old != 0 and d / d_old < 1.0 + tol:
            break
    return R


def ensure_exhaustive_cache(cache_dir: Path) -> None:
    if (
        cache_dir / "features_and_embeddings" / "counterfactual_features_112.npz"
    ).exists():
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sync] Pulling exhaustive_dataset_v1 from GCS into {cache_dir}...")
    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            "-r",
            f"{DEFAULT_GCS_PREFIX}/exhaustive_dataset_v1/*",
            str(cache_dir),
        ],
        check=True,
    )


def load_counterfactual_bundle(cache_dir: Path) -> dict[str, Any]:
    fe_dir = cache_dir / "features_and_embeddings"
    f_npz = np.load(fe_dir / "counterfactual_features_112.npz", allow_pickle=True)
    X_all = f_npz["X"].astype(np.float64)
    feat_names = [str(x) for x in f_npz["feature_names"]]

    cf_rows: list[dict[str, Any]] = []
    cf_gz = cache_dir / "counterfactual_turns.jsonl.gz"
    cf_raw = cache_dir / "counterfactual_turns.jsonl"
    if cf_gz.exists():
        with gzip.open(cf_gz, "rt", encoding="utf-8") as f:
            cf_rows = [json.loads(line) for line in f if line.strip()]
    else:
        with open(cf_raw, "r", encoding="utf-8") as f:
            cf_rows = [json.loads(line) for line in f if line.strip()]

    # Load embeddings (`text-embedding-004` 768d + `gemini-embedding-001` 3072d)
    from tau2.metrics.user_fidelity import delexicalize_text

    pair_texts = [
        f"Agent: {delexicalize_text(r['prev_agent_text'])}\nUser: {delexicalize_text(r['response_text'])}"
        for r in cf_rows
    ]

    emb_maps: dict[str, np.ndarray] = {}
    for tag, key in [
        ("gemini_text-embedding-004", "emb_004"),
        ("gemini_gemini-embedding-001", "emb_001"),
    ]:
        ep = fe_dir / f"cf_emb_{tag}.npz"
        if ep.exists():
            enpz = np.load(ep, allow_pickle=True)
            t2i = {str(t): idx for idx, t in enumerate(enpz["texts"])}
            vecs = enpz["vecs"].astype(np.float64)
            aligned = np.vstack([vecs[t2i[pt]] for pt in pair_texts])
            emb_maps[key] = aligned

    return {
        "rows": cf_rows,
        "X": X_all,
        "feature_names": feat_names,
        **emb_maps,
    }


def analyze_module1_paired_counterfactuals(bundle: dict[str, Any]) -> dict[str, Any]:
    """Module 1: HH noise floor, 2-way paired variance decomposition, and ground-up SVD/Varimax axes."""
    rows = bundle["rows"]
    X = bundle["X"]
    feat_names = bundle["feature_names"]
    F = len(feat_names)

    # Index by (context_id, model_short)
    by_ctx: dict[str, dict[str, int]] = {}
    ctx_meta: dict[str, dict[str, Any]] = {}
    models_set: set[str] = set()
    for idx, r in enumerate(rows):
        cid = r["context_id"]
        ms = r["model_short"]
        by_ctx.setdefault(cid, {})[ms] = idx
        if ms != "human":
            models_set.add(ms)
        else:
            ctx_meta[cid] = r

    sim_models = sorted(models_set)
    complete_cids = sorted(
        cid
        for cid, mp in by_ctx.items()
        if "human" in mp and all(m in mp for m in sim_models)
    )
    N = len(complete_cids)
    M = len(sim_models)
    print(
        f"[Module 1] Complete matched contexts: N={N} across Human + {M} Sim models ({sim_models})"
    )

    X_human = np.vstack([X[by_ctx[cid]["human"]] for cid in complete_cids])  # (N, F)
    X_sims = np.stack(
        [np.vstack([X[by_ctx[cid][m]] for cid in complete_cids]) for m in sim_models],
        axis=1,
    )  # (N, M, F)
    datasets = np.array([ctx_meta[cid]["source_dataset"] for cid in complete_cids])

    # 1A. Human-vs-Human Split-Half Noise Floor (50 random stratified halves)
    rng = np.random.default_rng(2026)
    hh_d_samples = np.zeros((50, F), dtype=np.float64)
    hh_c2st_aucs: list[float] = []
    for rep in range(50):
        perm = rng.permutation(N)
        h1, h2 = X_human[perm[: N // 2]], X_human[perm[N // 2 : 2 * (N // 2)]]
        diff_mean = np.abs(h1.mean(axis=0) - h2.mean(axis=0))
        pooled_sd = np.sqrt(
            0.5 * (h1.var(axis=0, ddof=1) + h2.var(axis=0, ddof=1)) + 1e-12
        )
        hh_d_samples[rep] = diff_mean / pooled_sd
        if rep < 10:
            y_hh = np.array([0] * len(h1) + [1] * len(h2))
            X_hh = StandardScaler().fit_transform(np.vstack([h1, h2]))
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)
            preds = np.zeros(len(y_hh))
            for tr, te in skf.split(X_hh, y_hh):
                clf = LogisticRegression(C=0.5, max_iter=500)
                clf.fit(X_hh[tr], y_hh[tr])
                preds[te] = clf.predict_proba(X_hh[te])[:, 1]
            hh_c2st_aucs.append(float(roc_auc_score(y_hh, preds)))

    hh_d_p99 = np.percentile(hh_d_samples, 99, axis=0)
    hh_noise_ceiling_d = float(np.median(hh_d_p99))

    # 1B. Paired Residual Analysis per feature: Delta_{i,m} = X_sim[i,m] - X_human[i]
    Delta_X = X_sims - X_human[:, None, :]  # (N, M, F): positive => Sim > Human
    mean_delta_per_ctx = Delta_X.mean(axis=1)  # (N, F): universal gap per context

    pvals = np.ones(F, dtype=np.float64)
    dz_vals = np.zeros(F, dtype=np.float64)
    for f_idx in range(F):
        vec = mean_delta_per_ctx[:, f_idx]
        sd = float(np.std(vec, ddof=1))
        if sd > 1e-12:
            dz_vals[f_idx] = float(np.mean(vec) / sd)
            _, pv = ttest_1samp(vec, 0.0)
            pvals[f_idx] = float(pv) if not np.isnan(pv) else 1.0
    qvals = _benjamini_hochberg(pvals)

    # Two-way variance decomposition of standardized Delta_X across (N contexts x M models)
    # Standardize each feature by pooled Human SD (fallback to pooled Sim+Human SD if Human SD == 0)
    human_sd = np.std(X_human, axis=0, ddof=1)
    all_sd = np.std(np.vstack([X_human, X_sims.reshape(-1, F)]), axis=0, ddof=1)
    scale_sd = np.where(human_sd > 1e-6, human_sd, np.where(all_sd > 1e-6, all_sd, 1.0))
    Z_delta = Delta_X / scale_sd[None, None, :]  # (N, M, F)

    feature_rankings: list[dict[str, Any]] = []
    for f_idx, fname in enumerate(feat_names):
        model_means = {
            sim_models[m_i]: round(float(X_sims[:, m_i, f_idx].mean()), 4)
            for m_i in range(M)
        }
        model_deltas = np.array([Delta_X[:, m_i, f_idx].mean() for m_i in range(M)])
        # Sign consistency across all 5 models AND both ABCD and RealUserSim
        abcd_mask = datasets == "abcd"
        rus_mask = datasets == "realusersim"
        abcd_d = float(mean_delta_per_ctx[abcd_mask, f_idx].mean())
        rus_d = float(mean_delta_per_ctx[rus_mask, f_idx].mean())
        overall_sign = np.sign(dz_vals[f_idx])
        n_models_same_sign = (
            int(np.sum(np.sign(model_deltas) == overall_sign))
            if overall_sign != 0
            else 0
        )
        cross_dataset_same_sign = bool(
            np.sign(abcd_d) == np.sign(rus_d) and np.sign(abcd_d) != 0
        )

        # Ratio of universal shift^2 vs between-model variance
        univ_sq = float(np.mean(Z_delta[:, :, f_idx]) ** 2)
        model_var = float(np.var(Z_delta[:, :, f_idx].mean(axis=0)))

        feature_rankings.append(
            {
                "feature": fname,
                "in_d1_d4": fname in ALL_D1_D4_PROXY_FEATURES,
                "human_mean": round(float(X_human[:, f_idx].mean()), 4),
                "sim_mean_all5": round(float(X_sims[:, :, f_idx].mean()), 4),
                "paired_cohen_dz": round(float(dz_vals[f_idx]), 4),
                "abs_paired_dz": round(abs(float(dz_vals[f_idx])), 4),
                "hh_noise_p99_d": round(float(hh_d_p99[f_idx]), 4),
                "exceeds_hh_noise_floor": bool(
                    abs(dz_vals[f_idx]) > max(hh_d_p99[f_idx], 0.12)
                    and qvals[f_idx] < 0.01
                ),
                "fdr_q": float(f"{qvals[f_idx]:.3e}"),
                "n_models_same_sign": n_models_same_sign,
                "cross_dataset_consistent": cross_dataset_same_sign,
                "abcd_delta": round(abcd_d, 4),
                "realusersim_delta": round(rus_d, 4),
                "universal_vs_model_ratio": round(
                    univ_sq / max(1e-9, univ_sq + model_var), 4
                ),
                "model_means": model_means,
            }
        )
    feature_rankings.sort(key=lambda r: r["abs_paired_dz"], reverse=True)

    # 1C. Embedding-Space Two-Way Variance Decomposition + Parallel-Analysis PCA + Varimax
    emb_results: dict[str, Any] = {}
    for emb_key in ("emb_004", "emb_001"):
        if emb_key not in bundle:
            continue
        E = bundle[emb_key]
        E_human = np.vstack(
            [E[by_ctx[cid]["human"]] for cid in complete_cids]
        )  # (N, D)
        E_sims = np.stack(
            [
                np.vstack([E[by_ctx[cid][m]] for cid in complete_cids])
                for m in sim_models
            ],
            axis=1,
        )  # (N, M, D)
        D_emb = E_sims - E_human[:, None, :]  # (N, M, D)

        # Decompose total squared Euclidean deviation ||e_{i,m} - e_{i,human}||^2:
        # D_{i,m} = mu_univ + (mu_m - mu_univ) + (D_{i,.} - mu_univ) + eps_{i,m}
        total_ss = float(np.sum(D_emb**2))
        mu_univ = D_emb.mean(axis=(0, 1))  # (D,)
        ss_univ = float(N * M * np.sum(mu_univ**2))
        mu_m = D_emb.mean(axis=0)  # (M, D)
        ss_model = float(N * np.sum((mu_m - mu_univ[None, :]) ** 2))
        ctx_bar = D_emb.mean(axis=1)  # (N, D)
        ss_ctx_univ = float(M * np.sum((ctx_bar - mu_univ[None, :]) ** 2))
        ss_resid = max(0.0, total_ss - ss_univ - ss_model - ss_ctx_univ)

        # Parallel-analysis permutation null on context-averaged paired difference `ctx_bar` (N, D)
        # Under H0 (Human and Sim exchangeable within context), sign-flip s_i * ctx_bar[i] has mean 0
        # Wait: standard PCA centers `ctx_bar`! To include the mean shift direction AND structured
        # context-dependent modes, run SVD directly on uncentered `ctx_bar / sqrt(N)` vs random sign-flipped `s_i * ctx_bar / sqrt(N)`!
        # 1) Test universal mean-shift norm ||mu_univ||^2 against exact paired sign-flip null
        signs_mat = rng.choice([-1.0, 1.0], size=(200, N))  # (200, N)
        null_means = (signs_mat @ ctx_bar) / float(N)  # (200, D) in 1 BLAS call!
        obs_mean_norm2 = float(np.sum(ctx_bar.mean(axis=0) ** 2))
        null_mean_norm2_p99 = float(np.percentile(np.sum(null_means**2, axis=1), 99))

        # 2) Horn's Parallel Analysis (Buja & Eyuboglu 1992) on centered paired residuals:
        # Permuting each column independently preserves exact marginal variances while
        # destroying inter-dimension correlation structure.
        ctx_centered = ctx_bar - ctx_bar.mean(axis=0, keepdims=True)
        _, sv_obs, vt_obs = np.linalg.svd(
            ctx_centered / math.sqrt(N - 1), full_matrices=False
        )
        eig_obs = sv_obs**2
        n_perm = 25
        null_eigs = np.zeros((n_perm, min(20, len(eig_obs))))
        for p_i in range(n_perm):
            # Block-permute 64-col blocks for O(1) Python overhead while destroying covariance
            perm_mat = np.empty_like(ctx_centered)
            step_c = 16
            for c0 in range(0, ctx_centered.shape[1], step_c):
                perm_mat[:, c0 : c0 + step_c] = ctx_centered[
                    rng.permutation(N), c0 : c0 + step_c
                ]
            # Gram matrix (N x N = 1000 x 1000) eigvalsh is ~0.08s per permutation!
            evals = np.linalg.eigvalsh((perm_mat @ perm_mat.T) / float(N - 1))[::-1]
            null_eigs[p_i] = evals[: null_eigs.shape[1]]
        null_p95 = np.percentile(null_eigs, 95, axis=0)
        n_sig_axes = int(np.sum(eig_obs[: len(null_p95)] > null_p95))
        # Build orthonormal basis = [unit universal mean shift, top (n_keep-1) residual PCs orthogonalized to mu] + Varimax!
        n_keep = max(5, min(8, n_sig_axes + 1))
        _, _, vt_uncent = np.linalg.svd(ctx_bar / math.sqrt(N), full_matrices=False)
        vt_obs = vt_uncent

        # Varimax-rotate top `n_keep` uncentered SVD directions for clean mechanistic interpretability
        V_top = vt_obs[:n_keep].T  # (D, n_keep)
        R_rot = _varimax(V_top)
        V_rot = V_top @ R_rot  # (D, n_keep) orthonormal columns
        scores_ctx = ctx_bar @ V_rot  # (N, n_keep)
        # Orient each axis so mean score across contexts is >= 0 (positive => Sim > Human along this axis)
        for k_i in range(n_keep):
            if scores_ctx[:, k_i].mean() < 0:
                V_rot[:, k_i] *= -1.0
                scores_ctx[:, k_i] *= -1.0

        axes_summary: list[dict[str, Any]] = []
        mean_delta_feats = Delta_X.mean(axis=1)  # (N, F)
        for k_i in range(n_keep):
            sc = scores_ctx[:, k_i]
            # Correlate this ground-up embedding axis with all 113 feature deltas
            corrs: list[tuple[str, float, bool]] = []
            for f_i, fn in enumerate(feat_names):
                fvec = mean_delta_feats[:, f_i]
                if np.std(fvec) > 1e-9:
                    r_sp, _ = spearmanr(sc, fvec)
                    if not np.isnan(r_sp):
                        corrs.append((fn, float(r_sp), fn in ALL_D1_D4_PROXY_FEATURES))
            corrs.sort(key=lambda t: abs(t[1]), reverse=True)

            # Per-model projection mean along this axis
            per_model_proj = {
                sim_models[m_i]: round(
                    float((D_emb[:, m_i, :] @ V_rot[:, k_i]).mean()), 4
                )
                for m_i in range(M)
            }

            # Top 2 concrete matched side-by-side exemplars (exact same context!)
            top_idx = np.argsort(-sc)[:3]
            exemplars = []
            for r_idx in top_idx:
                cid = complete_cids[int(r_idx)]
                h_row = rows[by_ctx[cid]["human"]]
                sim_outs = {
                    m: rows[by_ctx[cid][m]]["cleaned_text"][:260] for m in sim_models
                }
                exemplars.append(
                    {
                        "context_id": cid,
                        "dataset": h_row["source_dataset"],
                        "domain": h_row["domain"],
                        "axis_score": round(float(sc[int(r_idx)]), 4),
                        "prev_agent": h_row["prev_agent_text"][:260],
                        "human_reply": h_row["cleaned_text"][:260],
                        "sim_replies": sim_outs,
                    }
                )

            axes_summary.append(
                {
                    "axis_index": k_i + 1,
                    "unrot_eigenvalue": round(float(eig_obs[k_i]), 5),
                    "null_p95_eigenvalue": round(float(null_p95[k_i]), 5),
                    "mean_shift_dz": round(
                        float(sc.mean() / max(1e-9, sc.std(ddof=1))), 4
                    ),
                    "per_model_projection": per_model_proj,
                    "top_correlated_features": [
                        {"feature": fn, "spearman_r": round(rv, 4), "in_d1_d4": in_d}
                        for fn, rv, in_d in corrs[:8]
                    ],
                    "matched_exemplars": exemplars[:2],
                }
            )

        # How much of the universal + context-paired embedding shift `ctx_bar` is explained by D1-D4 vs All 113 features?
        d14_idx = [
            feat_names.index(fn) for fn in ALL_D1_D4_PROXY_FEATURES if fn in feat_names
        ]
        X_d14 = StandardScaler().fit_transform(mean_delta_feats[:, d14_idx])
        X_113 = StandardScaler().fit_transform(mean_delta_feats)

        gkf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        strat_labels = (datasets == "abcd").astype(int)

        def _cv_emb_r2(X_pred: np.ndarray) -> float:
            preds = np.zeros_like(ctx_bar)
            for tr, te in gkf.split(X_pred, strat_labels):
                reg = Ridge(alpha=50.0)
                reg.fit(X_pred[tr], ctx_bar[tr])
                preds[te] = reg.predict(X_pred[te])
            ss_err = float(np.sum((ctx_bar - preds) ** 2))
            ss_tot = float(np.sum((ctx_bar - ctx_bar.mean(axis=0, keepdims=True)) ** 2))
            return 1.0 - ss_err / max(1e-12, ss_tot)

        emb_results[emb_key] = {
            "dim": int(E.shape[1]),
            "ss_fractions": {
                "universal_mean_shift_pct": round(100.0 * ss_univ / total_ss, 2),
                "between_llm_family_pct": round(100.0 * ss_model / total_ss, 2),
                "context_dependent_human_sim_pct": round(
                    100.0 * ss_ctx_univ / total_ss, 2
                ),
                "within_context_model_residual_pct": round(
                    100.0 * ss_resid / total_ss, 2
                ),
            },
            "num_statistically_significant_axes_vs_signflip_null": n_sig_axes,
            "obs_universal_mean_norm2": round(obs_mean_norm2, 6),
            "null_p99_universal_mean_norm2": round(null_mean_norm2_p99, 6),
            "scree_top12_obs": [round(float(v), 5) for v in eig_obs[:12]],
            "scree_top12_null_p95": [round(float(v), 5) for v in null_p95[:12]],
            "cv_r2_embedding_gap_from_d1_d4": round(_cv_emb_r2(X_d14), 4),
            "cv_r2_embedding_gap_from_all_113": round(_cv_emb_r2(X_113), 4),
            "ground_up_axes": axes_summary,
        }

    # 1D. Explicit D1-D4 Falsification / Residual C2ST Ablation (GroupKFold by context_id!)
    # Build binary Human (0) vs Sim (1) dataset on matched contexts (1 human + 1 randomly chosen sim per context so classes are 50/50 balanced!)
    sim_pick_idx = rng.integers(0, M, size=N)
    X_sim_1 = np.vstack([X_sims[i, sim_pick_idx[i]] for i in range(N)])
    X_bin = np.vstack([X_human, X_sim_1])
    y_bin = np.array([0] * N + [1] * N)
    groups_bin = np.array(list(range(N)) + list(range(N)))

    d14_idx = [
        feat_names.index(fn) for fn in ALL_D1_D4_PROXY_FEATURES if fn in feat_names
    ]
    non_d14_idx = [i for i in range(F) if i not in d14_idx]

    def _grouped_c2st(F_mat: np.ndarray) -> tuple[float, np.ndarray]:
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(y_bin))
        coefs = np.zeros((5, F_mat.shape[1]))
        for fold, (tr, te) in enumerate(gkf.split(F_mat, y_bin, groups_bin)):
            sc = StandardScaler()
            Xtr = sc.fit_transform(F_mat[tr])
            Xte = sc.transform(F_mat[te])
            clf = LogisticRegression(C=0.5, max_iter=1000)
            clf.fit(Xtr, y_bin[tr])
            oof[te] = clf.predict_proba(Xte)[:, 1]
            coefs[fold] = clf.coef_[0]
        return float(roc_auc_score(y_bin, oof)), coefs.mean(axis=0)

    auc_d14, _ = _grouped_c2st(X_bin[:, d14_idx])
    auc_all113, coef_113 = _grouped_c2st(X_bin)
    auc_nond14, coef_nond14 = _grouped_c2st(X_bin[:, non_d14_idx])

    # Strictly orthogonalized residual test: regress EVERY non-D1-D4 feature AND 768d embedding ON D1-D4 out-of-fold, then classify Human vs Sim from the pure residual!
    gkf = GroupKFold(n_splits=5)
    X_nond14_resid = np.zeros_like(X_bin[:, non_d14_idx])
    for tr, te in gkf.split(X_bin, y_bin, groups_bin):
        sc = StandardScaler()
        Ztr = sc.fit_transform(X_bin[tr][:, d14_idx])
        Zte = sc.transform(X_bin[te][:, d14_idx])
        reg = Ridge(alpha=10.0)
        reg.fit(Ztr, X_bin[tr][:, non_d14_idx])
        X_nond14_resid[te] = X_bin[te][:, non_d14_idx] - reg.predict(Zte)
    auc_nond14_orth_resid, coef_orth = _grouped_c2st(X_nond14_resid)

    auc_emb004 = None
    auc_emb004_orth_d14 = None
    if "emb_004" in bundle:
        E0 = bundle["emb_004"]
        E_h = np.vstack([E0[by_ctx[cid]["human"]] for cid in complete_cids])
        E_s1 = np.vstack(
            [
                E0[by_ctx[complete_cids[i]][sim_models[sim_pick_idx[i]]]]
                for i in range(N)
            ]
        )
        E_bin = np.vstack([E_h, E_s1])
        auc_emb004, _ = _grouped_c2st(E_bin)
        E_resid = np.zeros_like(E_bin)
        for tr, te in gkf.split(E_bin, y_bin, groups_bin):
            sc = StandardScaler()
            Ztr = sc.fit_transform(X_bin[tr][:, d14_idx])
            Zte = sc.transform(X_bin[te][:, d14_idx])
            reg = Ridge(alpha=20.0)
            reg.fit(Ztr, E_bin[tr])
            E_resid[te] = E_bin[te] - reg.predict(Zte)
        auc_emb004_orth_d14, _ = _grouped_c2st(E_resid)

    top_missed_by_d14 = sorted(
        [
            {
                "feature": feat_names[non_d14_idx[i]],
                "orth_logistic_weight": round(float(coef_orth[i]), 4),
                "paired_cohen_dz": round(float(dz_vals[non_d14_idx[i]]), 4),
            }
            for i in range(len(non_d14_idx))
        ],
        key=lambda d: abs(d["orth_logistic_weight"]),
        reverse=True,
    )[:15]

    return {
        "num_matched_contexts": N,
        "sim_models": sim_models,
        "hh_split_half_noise_floor": {
            "c2st_auroc_mean": round(float(np.mean(hh_c2st_aucs)), 4),
            "c2st_auroc_std": round(float(np.std(hh_c2st_aucs)), 4),
            "median_p99_cohen_d": round(hh_noise_ceiling_d, 4),
        },
        "num_features_total": F,
        "num_features_exceeding_hh_noise_floor": sum(
            1 for r in feature_rankings if r["exceeds_hh_noise_floor"]
        ),
        "num_universal_consistent_features": sum(
            1
            for r in feature_rankings
            if r["exceeds_hh_noise_floor"]
            and r["n_models_same_sign"] == M
            and r["cross_dataset_consistent"]
        ),
        "top_35_features_by_paired_dz": feature_rankings[:35],
        "d1_d4_ablation_and_falsification": {
            "c2st_auroc_hh_noise_floor": round(float(np.mean(hh_c2st_aucs)), 4),
            "c2st_auroc_d1_d4_only": round(auc_d14, 4),
            "c2st_auroc_non_d1_d4_only": round(auc_nond14, 4),
            "c2st_auroc_all_113_features": round(auc_all113, 4),
            "c2st_auroc_non_d1_d4_orthogonalized_to_d1_d4": round(
                auc_nond14_orth_resid, 4
            ),
            "c2st_auroc_emb768_raw": round(auc_emb004, 4)
            if auc_emb004 is not None
            else None,
            "c2st_auroc_emb768_orthogonalized_to_d1_d4": (
                round(auc_emb004_orth_d14, 4)
                if auc_emb004_orth_d14 is not None
                else None
            ),
            "top_15_signals_missed_by_d1_d4": top_missed_by_d14,
        },
        "embedding_ground_up_decomposition": emb_results,
    }


def analyze_module2_trajectory_amplification(
    cache_dir: Path, cf_bundle: dict[str, Any]
) -> dict[str, Any]:
    """Compare single-turn counterfactuals (Option A) vs full multi-turn rollouts (Option B)."""
    fe_dir = cache_dir / "features_and_embeddings"
    rb_npz = np.load(fe_dir / "rollout_user_features_112.npz", allow_pickle=True)
    X_rb = rb_npz["X"].astype(np.float64)
    feat_names = [str(x) for x in rb_npz["feature_names"]]

    X_cf = cf_bundle["X"]
    cf_rows = cf_bundle["rows"]
    sim_mask = np.array([r["model_short"] != "human" for r in cf_rows])
    hum_mask = ~sim_mask

    X_cf_sim = X_cf[sim_mask]
    X_cf_hum = X_cf[hum_mask]

    amplified: list[dict[str, Any]] = []
    for i, fn in enumerate(feat_names):
        h_m = float(X_cf_hum[:, i].mean())
        cf_m = float(X_cf_sim[:, i].mean())
        rb_m = float(X_rb[:, i].mean())
        h_sd = max(1e-6, float(np.std(X_cf_hum[:, i], ddof=1)))
        gap_single = (cf_m - h_m) / h_sd
        gap_rollout = (rb_m - h_m) / h_sd
        amplified.append(
            {
                "feature": fn,
                "human_mean": round(h_m, 4),
                "single_turn_sim_mean": round(cf_m, 4),
                "full_rollout_sim_mean": round(rb_m, 4),
                "single_turn_z_gap": round(gap_single, 4),
                "full_rollout_z_gap": round(gap_rollout, 4),
                "trajectory_drift_z": round(gap_rollout - gap_single, 4),
            }
        )
    amplified.sort(key=lambda d: abs(d["trajectory_drift_z"]), reverse=True)

    # Termination & turn-count stats from full_rollouts.jsonl(.gz)
    rb_gz = cache_dir / "full_rollouts.jsonl.gz"
    term_by_model: dict[str, dict[str, Any]] = {}
    if rb_gz.exists():
        with gzip.open(rb_gz, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                um = r["user_model"]
                st = term_by_model.setdefault(
                    um, {"n": 0, "turns": [], "stop": 0, "max_turns": 0, "transfer": 0}
                )
                st["n"] += 1
                st["turns"].append(r["num_user_turns"])
                tr = r["termination_reason"]
                if tr in st:
                    st[tr] += 1
    for um, st in term_by_model.items():
        st["mean_user_turns"] = round(float(np.mean(st["turns"])), 2)
        st["stop_pct"] = round(100.0 * st["stop"] / max(1, st["n"]), 1)
        st["max_turns_pct"] = round(100.0 * st["max_turns"] / max(1, st["n"]), 1)
        del st["turns"]

    return {
        "num_rollout_user_turns": int(X_rb.shape[0]),
        "rollout_termination_by_model": term_by_model,
        "top_20_trajectory_amplified_features": amplified[:20],
    }


def analyze_module3_tau2_278_coupling(tau2_dir: Path) -> dict[str, Any]:
    """Module 3 & 4: Full 278-task tau2-bench outcome coupling & TAU-USI correlation audit."""
    summary_p = tau2_dir / "full_tau2_summary.json"
    records_p = tau2_dir / "per_call_278x5_records.json"
    if not summary_p.exists() or not records_p.exists():
        return {"status": "missing_full_tau2_278"}

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    rec_bundle = json.loads(records_p.read_text(encoding="utf-8"))
    live_recs = rec_bundle["live_5models"]

    # 3A. Domain x Model table (Pass^1, USI(TAU), USI(ABCD), USI(RUS), D1-D4, Emb MMD)
    domain_model_table: list[dict[str, Any]] = []
    for rep in summary["runs"]:
        emb004_abcd = (
            rep.get("embeddings", {})
            .get("gemini/text-embedding-004", {})
            .get("datasets", {})
            .get("abcd", {})
        )
        domain_model_table.append(
            {
                "domain": rep["domain"],
                "user_llm": rep["user_llm"],
                "num_calls": rep["panel"]["num_calls"],
                "pass_1_pct": round(float(rep["panel"]["pass_1_pct"]), 2),
                "wds_per_turn": round(
                    float(rep["panel"]["metrics"]["wds_per_turn"]), 2
                ),
                "polite_pct": round(float(rep["panel"]["metrics"]["polite_pct"]), 2),
                "dash_pct": round(float(rep["panel"]["metrics"]["dash_pct"]), 2),
                "frontload_pct": round(
                    float(rep["panel"]["metrics"]["frontload_pct"]), 2
                ),
                "multi_q_compliance": round(
                    float(rep["panel"]["metrics"]["multi_q_compliance_ratio"]), 2
                ),
                "usi_tau": round(float(rep["alignment"]["tau_usi"]["USI"]), 2),
                "usi_abcd": round(float(rep["alignment"]["abcd"]["USI"]), 2),
                "usi_rus": round(float(rep["alignment"]["realusersim"]["USI"]), 2),
                "D1": round(float(rep["alignment"]["tau_usi"]["D1_style"]), 2),
                "D2": round(float(rep["alignment"]["tau_usi"]["D2_pacing"]), 2),
                "D3": round(float(rep["alignment"]["tau_usi"]["D3_clarification"]), 2),
                "D4": round(
                    float(rep["alignment"]["tau_usi"]["D4_affect_reaction"]), 2
                ),
                "mmd_abcd_004": emb004_abcd.get("mmd_rbf"),
            }
        )

    # 3B. Does TAU-USI's `USI` index actually predict Pass^1 ("easy-mode inflation") per domain?
    usi_vs_pass1_by_domain: dict[str, Any] = {}
    for dom in ("airline", "retail", "telecom"):
        sub = [r for r in domain_model_table if r["domain"] == dom]
        if len(sub) >= 4:
            p1 = [r["pass_1_pct"] for r in sub]
            usi_t = [r["usi_tau"] for r in sub]
            r_p, pv_p = pearsonr(usi_t, p1)
            r_s, pv_s = spearmanr(usi_t, p1)
            usi_vs_pass1_by_domain[dom] = {
                "min_pass1_pct": min(p1),
                "max_pass1_pct": max(p1),
                "range_pass1_pp": round(max(p1) - min(p1), 2),
                "std_pass1_pp": round(float(np.std(p1, ddof=1)), 2),
                "pearson_r_usi_vs_pass1": round(float(r_p), 4),
                "spearman_rho_usi_vs_pass1": round(float(r_s), 4),
                "pvalue_spearman": round(float(pv_s), 4),
            }

    # 3C. Within-Task Fixed-Effects Analysis across all 278 tasks x 5 models (1,390 runs)!
    # Demean `passed` and every behavioral/trajectory feature WITHIN each `(domain, task_id)`
    # so intrinsic task difficulty is 100% removed! Only tasks where NOT all 5 models got identical
    # pass/fail contribute variance ("discordant / simulator-sensitive tasks").
    by_task: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in live_recs:
        if rec.get("mean_features"):
            by_task.setdefault((rec["domain"], rec["task_id"]), []).append(rec)

    total_tasks = len(by_task)
    discordant_tasks = [
        recs
        for recs in by_task.values()
        if len(recs) >= 2 and len({r["passed"] for r in recs}) > 1
    ]
    discordant_by_domain = {}
    for dom in ("airline", "retail", "telecom"):
        dom_tasks = [v for (d, _), v in by_task.items() if d == dom]
        dom_disc = [v for v in dom_tasks if len({r["passed"] for r in v}) > 1]
        discordant_by_domain[dom] = {
            "total_tasks": len(dom_tasks),
            "simulator_sensitive_discordant_tasks": len(dom_disc),
            "discordant_pct": round(100.0 * len(dom_disc) / max(1, len(dom_tasks)), 1),
        }

    # Collect task-demeaned outcome `y_tilde` and task-demeaned predictors `x_tilde`
    traj_extra_keys = [
        "num_user_turns",
        "num_user_tool_calls",
        "num_agent_tool_errors",
        "opener_words",
    ]
    sample_fkeys = (
        sorted(discordant_tasks[0][0]["mean_features"].keys())
        if discordant_tasks
        else []
    )
    all_pred_keys = traj_extra_keys + sample_fkeys

    y_tilde: list[float] = []
    X_tilde_rows: list[list[float]] = []
    for recs in discordant_tasks:
        p_mean = float(np.mean([r["passed"] for r in recs]))
        vals_mat = []
        for r in recs:
            row_v = [float(r[k]) for k in traj_extra_keys] + [
                float(r["mean_features"][fk]) for fk in sample_fkeys
            ]
            vals_mat.append(row_v)
        V = np.asarray(vals_mat, dtype=np.float64)
        V_bar = V.mean(axis=0, keepdims=True)
        V_dem = V - V_bar
        for idx_r, r in enumerate(recs):
            y_tilde.append(float(r["passed"]) - p_mean)
            X_tilde_rows.append(V_dem[idx_r].tolist())

    within_task_drivers: list[dict[str, Any]] = []
    if y_tilde:
        yv = np.asarray(y_tilde, dtype=np.float64)
        Xv = np.asarray(X_tilde_rows, dtype=np.float64)
        raw_ps = []
        tmp_rows = []
        for j, pk in enumerate(all_pred_keys):
            xj = Xv[:, j]
            if np.std(xj) > 1e-9:
                r_val, pv = pearsonr(xj, yv)
            else:
                r_val, pv = 0.0, 1.0
            raw_ps.append(float(pv) if not np.isnan(pv) else 1.0)
            tmp_rows.append((pk, float(r_val), float(pv)))
        qs = _benjamini_hochberg(np.asarray(raw_ps))
        for (pk, rv, pv), qv in zip(tmp_rows, qs):
            within_task_drivers.append(
                {
                    "predictor": pk,
                    "in_d1_d4": pk in ALL_D1_D4_PROXY_FEATURES,
                    "within_task_r_with_pass": round(rv, 4),
                    "p_value": float(f"{pv:.3e}"),
                    "fdr_q": float(f"{qv:.3e}"),
                }
            )
        within_task_drivers.sort(
            key=lambda d: abs(d["within_task_r_with_pass"]), reverse=True
        )

    return {
        "total_unique_tasks": total_tasks,
        "discordant_simulator_sensitive_tasks": len(discordant_tasks),
        "discordant_pct_overall": round(
            100.0 * len(discordant_tasks) / max(1, total_tasks), 1
        ),
        "discordant_by_domain": discordant_by_domain,
        "cross_llm_spread_full_278": summary["cross_llm_spread_full_278"],
        "domain_model_table": domain_model_table,
        "usi_vs_pass1_by_domain": usi_vs_pass1_by_domain,
        "top_25_within_task_pass1_drivers": within_task_drivers[:25],
    }


def build_2x2_diagnostic_matrix(
    m1: dict[str, Any], m3: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Cross-join Stage 1 (Human-vs-Sim paired |dz|) with Stage 2 (Within-task tau2 |r|)."""
    # Need full feature dict — rebuild from top_35 + remaining if needed; top_35 has the largest gaps,
    # and m3 has top_25 within-task drivers
    stage1_map = {r["feature"]: r for r in m1["top_35_features_by_paired_dz"]}
    stage2_map = {
        r["predictor"]: r for r in m3.get("top_25_within_task_pass1_drivers", [])
    }

    both_high: list[dict[str, Any]] = []
    human_gap_but_benchmark_blind: list[dict[str, Any]] = []
    benchmark_driver_missed_by_surface: list[dict[str, Any]] = []

    for fn, s1 in stage1_map.items():
        s2 = stage2_map.get(fn)
        r_pass = s2["within_task_r_with_pass"] if s2 else 0.0
        entry = {
            "feature": fn,
            "in_d1_d4": s1["in_d1_d4"],
            "paired_human_sim_dz": s1["paired_cohen_dz"],
            "within_task_pass1_r": r_pass,
        }
        if abs(r_pass) >= 0.08:
            both_high.append(entry)
        else:
            human_gap_but_benchmark_blind.append(entry)

    for pk, s2 in stage2_map.items():
        if pk not in stage1_map and abs(s2["within_task_r_with_pass"]) >= 0.08:
            benchmark_driver_missed_by_surface.append(
                {
                    "predictor": pk,
                    "in_d1_d4": s2["in_d1_d4"],
                    "within_task_pass1_r": s2["within_task_r_with_pass"],
                    "fdr_q": s2["fdr_q"],
                }
            )

    return {
        "quadrant_1_true_calibration_targets_high_gap_and_moves_tau2": both_high,
        "quadrant_2_benchmark_blind_high_human_gap_zero_tau2_effect": human_gap_but_benchmark_blind[
            :12
        ],
        "quadrant_3_silent_tau2_drivers_trajectory_and_tool_mechanics": benchmark_driver_missed_by_surface[
            :12
        ],
    }


def generate_discovery_plots(results: dict[str, Any], figs_dir: Path) -> list[Path]:
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    m1 = results["module1_paired_counterfactual_discovery"]
    emb004 = m1["embedding_ground_up_decomposition"].get("emb_004", {})

    # Plot 1: Ground-up Scree vs Sign-Flip Null + C2ST D1-D4 Residual Ablation
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
    if emb004:
        obs = emb004["scree_top12_obs"]
        null95 = emb004["scree_top12_null_p95"]
        ks = np.arange(1, len(obs) + 1)
        axes[0].plot(
            ks,
            obs,
            "o-",
            color="#d95f02",
            lw=2.2,
            label="Observed Paired Human–Sim SVD",
        )
        axes[0].plot(
            ks,
            null95,
            "--",
            color="#555555",
            lw=1.8,
            label="95th Pct Paired Sign-Flip Null",
        )
        axes[0].set_title("Ground-Up Embedding Residual Scree (768d Delex)")
        axes[0].set_xlabel("Orthogonal Component Index")
        axes[0].set_ylabel("Uncentered Paired Eigenvalue")
        axes[0].legend(frameon=True)
        axes[0].grid(alpha=0.25)

    abl = m1["d1_d4_ablation_and_falsification"]
    bars = [
        ("HH Split-Half\nNoise Floor", abl["c2st_auroc_hh_noise_floor"], "#888888"),
        ("TAU-USI\nD1–D4 Only", abl["c2st_auroc_d1_d4_only"], "#7570b3"),
        ("All 113\nFeatures", abl["c2st_auroc_all_113_features"], "#1b9e77"),
        (
            "Non-D1–D4\n(Orthog. Resid!)",
            abl["c2st_auroc_non_d1_d4_orthogonalized_to_d1_d4"],
            "#e7298a",
        ),
        (
            "768d Emb\n(Orthog. to D1–D4!)",
            abl["c2st_auroc_emb768_orthogonalized_to_d1_d4"] or 0.5,
            "#d95f02",
        ),
    ]
    x_pos = np.arange(len(bars))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    axes[1].bar(x_pos, vals, color=cols, width=0.62)
    axes[1].axhline(0.5, ls="--", color="#333333", lw=1.0)
    axes[1].set_ylim(0.45, 1.03)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([b[0] for b in bars], fontsize=8.5)
    axes[1].set_ylabel("5-Fold Context-Grouped C2ST AUROC")
    axes[1].set_title("Does D1–D4 Capture the Full Human–Sim Gap?")
    for xi, v in enumerate(vals):
        axes[1].text(
            xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold"
        )
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    p1 = figs_dir / "ground_up_scree_and_d1_d4_ablation.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # Plot 2: Full 278-task tau2-bench Pass^1 across 5 User Models & USI vs Pass^1
    m3 = results.get("module3_full_tau2_278_coupling", {})
    table = m3.get("domain_model_table", [])
    if table:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
        doms = ["airline", "retail", "telecom"]
        umodels = sorted({r["user_llm"] for r in table})
        width = 0.15
        xd = np.arange(len(doms))
        palette = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
        for m_i, um in enumerate(umodels):
            short = um.split("/")[-1].split("@")[0]
            ys = [
                next(
                    (
                        r["pass_1_pct"]
                        for r in table
                        if r["domain"] == d and r["user_llm"] == um
                    ),
                    0.0,
                )
                for d in doms
            ]
            axes[0].bar(
                xd + (m_i - 2) * width,
                ys,
                width,
                label=short,
                color=palette[m_i % len(palette)],
            )
        axes[0].set_xticks(xd)
        axes[0].set_xticklabels(["Airline (50)", "Retail (114)", "Telecom (114)"])
        axes[0].set_ylabel("Agent Pass^1 (%) [Fixed Gemini-2.5-Flash Agent]")
        axes[0].set_title("Full 278-Task tau2-bench Across 5 User Simulators")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.25)

        dom_colors = {"airline": "#1b9e77", "retail": "#d95f02", "telecom": "#7570b3"}
        for d in doms:
            sub = [r for r in table if r["domain"] == d]
            axes[1].scatter(
                [r["usi_tau"] for r in sub],
                [r["pass_1_pct"] for r in sub],
                label=f"{d} (N={sub[0]['num_calls']})",
                s=75,
                color=dom_colors[d],
            )
            for r in sub:
                short = (
                    r["user_llm"]
                    .split("/")[-1]
                    .split("@")[0]
                    .replace("gemini-2.5-", "g2.5-")
                    .replace("claude-", "c-")
                )
                axes[1].annotate(
                    short,
                    (r["usi_tau"], r["pass_1_pct"]),
                    fontsize=7.5,
                    xytext=(4, 3),
                    textcoords="offset points",
                )
        axes[1].set_xlabel("TAU-USI Fidelity Score (USI ↑)")
        axes[1].set_ylabel("Agent Pass^1 (%)")
        axes[1].set_title("Testing TAU-USI's 'Easy-Mode' Hypothesis Across Domains")
        axes[1].legend()
        axes[1].grid(alpha=0.25)

        plt.tight_layout()
        p2 = figs_dir / "full_tau2_278_pass1_and_usi_audit.png"
        fig.savefig(p2)
        plt.close(fig)
        saved.append(p2)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Ground-Up Discovery & D1-D4/TAU-USI Audit"
    )
    parser.add_argument(
        "--exhaustive-cache",
        type=Path,
        default=Path("/tmp/tau2_exhaustive_cache_read"),
    )
    parser.add_argument("--cleanup-cache", action="store_true")
    args = parser.parse_args()

    repo_root = Path("/home/shreyaspatel/tau2-bench")
    tau2_278_dir = repo_root / "src/experiments/user_fidelity/results/full_tau2_278"
    out_dir = repo_root / "src/experiments/user_fidelity/results/ground_up_discovery"
    out_dir.mkdir(parents=True, exist_ok=True)

    ensure_exhaustive_cache(args.exhaustive_cache)
    cf_bundle = load_counterfactual_bundle(args.exhaustive_cache)

    m1 = analyze_module1_paired_counterfactuals(cf_bundle)
    m2 = analyze_module2_trajectory_amplification(args.exhaustive_cache, cf_bundle)
    m3 = analyze_module3_tau2_278_coupling(tau2_278_dir)
    diag_2x2 = build_2x2_diagnostic_matrix(m1, m3)

    results = {
        "module1_paired_counterfactual_discovery": m1,
        "module2_trajectory_amplification": m2,
        "module3_full_tau2_278_coupling": m3,
        "diagnostic_2x2_prior_and_benchmark_audit": diag_2x2,
    }
    (out_dir / "ground_up_discovery_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    figs = generate_discovery_plots(results, out_dir / "figs")
    print("Generated figures:", [str(f) for f in figs])

    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            "-r",
            f"{out_dir}/*",
            f"{DEFAULT_GCS_PREFIX}/ground_up_discovery/",
        ],
        check=False,
    )
    if args.cleanup_cache and args.exhaustive_cache.exists():
        import shutil

        shutil.rmtree(args.exhaustive_cache, ignore_errors=True)

    print(
        "Ground-Up Discovery Complete ->", out_dir / "ground_up_discovery_results.json"
    )


if __name__ == "__main__":
    main()
