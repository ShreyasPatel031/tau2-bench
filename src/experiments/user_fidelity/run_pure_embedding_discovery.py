"""100% Prior-Free, Zero-Regex Embedding Discovery & Within-Task `tau2` Coupling.

Fixes all hand-made feature biases by working strictly in multi-family embedding
spaces (`OpenAI`, `Gemini`, `ModernBERT`, `Snowflake`, `Qwen3`):

  Step 1 (Embedding-Space HH Noise Floor):
    Computes 50 random 50/50 splits of ONLY real humans (`Human Pile A` vs `Human Pile B`)
    directly inside each embedding space — reporting `MMD_HH` (99th pct), `C2ST_HH` (`AUROC`),
    and standardized centroid shift `d_emb_HH = ||mu_A - mu_B|| / sigma_pool` vs. the
    observed `Human-vs-Sim` `MMD`, `C2ST`, and `d_emb`!

  Step 2 (Cross-Embedder Consensus Axes & Organic Failure Archetypes — Zero Regexes):
    Forms the multi-embedder whitened paired difference representation across our
    1,000 exact `(goal, prefix_t)` contexts (`Delta e_i = bar{e}_{i,sim} - e_{i,human}`),
    verifies cross-embedder cluster stability (Adjusted Rand Index across OpenAI, Gemini,
    and Open-Weight embedders), extracts organic K-Means / Ward failure clusters and
    consensus SVD axes WITHOUT touching a single hand-made feature, and outputs the
    nearest pure medoid/pole transcripts `(prev_agent, human_reply, 5_sim_replies)`
    so clusters are interpreted *after* discovery directly from text!

  Step 3 (Pure Embedding Within-Task `Pass^1` Regression on All 152 Discordant `tau2` Tasks):
    Embeds all 1,387 full `tau2-bench` trajectories (`278` tasks x `5` simulators) and
    495 `TAU-USI` human trajectories in `gemini/text-embedding-004` (`768d`) AND
    `openai/text-embedding-3-small` (`1536d`), projects every trajectory onto the
    organically discovered embedding clusters & consensus axes, AND learns the direct
    cross-validated within-task `Pass^1` direction `w_pass` in raw embedding space
    (`GroupKFold` by `task_id` across the 152 discordant tasks), reporting:
      - Out-of-fold `AUROC` / `r` predicting which simulator passes vs. fails the SAME task
        purely from delexicalized turn embeddings (zero hand-made features!),
      - Which organic embedding clusters & consensus axes significantly shift `Pass^1`
        vs. which genuine Human-vs-Sim clusters `tau2-bench` is blind to,
      - Cosine alignment `cos(w_human_sim, w_pass)` between realism and task pass rate,
      - Exact task-matched transcripts at the top vs. bottom of `w_pass`!

  Step 4 (Post-Hoc `D1-D4` Alignment Check):
    Only AFTER Steps 1-3 finish with zero hand-made features, measures how much of
    each organic cluster and `w_pass` is captured vs. missed by `TAU-USI`'s `D1-D4`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from tau2.metrics.user_fidelity import (
    EmbeddingProvider,
    delexicalize_text,
    load_tau2_results_calls,
    load_tau_usi_calls,
)

DEFAULT_GCS_PREFIX = "gs://usersim-trace-store-347838016394/tau2_calibrated_user"


def _l2_norm(E: np.ndarray) -> np.ndarray:
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def _rbf_mmd(
    X: np.ndarray, Y: np.ndarray, gamma: float | None = None
) -> tuple[float, float]:
    if gamma is None:
        Z = np.vstack([X[:200], Y[:200]])
        sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
        med = float(np.median(sq[sq > 0])) if np.any(sq > 0) else 1.0
        gamma = 1.0 / max(1e-6, med)

    def _k(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sq_ab = (
            np.sum(A**2, axis=1, keepdims=True) + np.sum(B**2, axis=1) - 2.0 * (A @ B.T)
        )
        return np.exp(-gamma * np.maximum(0.0, sq_ab))

    Kxx, Kyy, Kxy = _k(X, X), _k(Y, Y), _k(X, Y)
    n, m = len(X), len(Y)
    mmd2 = (
        (np.sum(Kxx) - np.trace(Kxx)) / (n * (n - 1))
        + (np.sum(Kyy) - np.trace(Kyy)) / (m * (m - 1))
        - 2.0 * np.mean(Kxy)
    )
    return float(max(0.0, mmd2) ** 0.5), gamma


def compute_step1_embedding_hh_noise_floor(
    emb_dict: dict[str, np.ndarray],
    by_ctx: dict[str, dict[str, int]],
    cids: list[str],
    sim_models: list[str],
    n_splits: int = 50,
) -> dict[str, Any]:
    """Compute exact HH split-half noise floor vs Human-Sim gap directly in each embedding space."""
    rng = np.random.default_rng(2026)
    N, M = len(cids), len(sim_models)
    out: dict[str, Any] = {}

    for em_name, E_raw in emb_dict.items():
        E = _l2_norm(E_raw)
        E_h = np.vstack([E[by_ctx[cid]["human"]] for cid in cids])  # (N, D)
        E_s = np.stack(
            [np.vstack([E[by_ctx[cid][m]] for cid in cids]) for m in sim_models], axis=1
        )  # (N, M, D)

        # Pooled scalar dispersion sigma_pool = sqrt(trace(Cov_human))
        h_centered = E_h - E_h.mean(axis=0, keepdims=True)
        sigma_pool = math.sqrt(float(np.sum(h_centered**2)) / max(1, N - 1))

        # 50 random HH split-halves
        hh_d_emb: list[float] = []
        hh_mmd: list[float] = []
        hh_auroc: list[float] = []

        _, gamma_ref = _rbf_mmd(E_h[:250], E_h[250:500])
        for rep in range(n_splits):
            perm = rng.permutation(N)
            h1, h2 = E_h[perm[: N // 2]], E_h[perm[N // 2 : 2 * (N // 2)]]
            d_val = float(
                np.linalg.norm(h1.mean(axis=0) - h2.mean(axis=0))
                / max(1e-12, sigma_pool)
            )
            hh_d_emb.append(d_val)
            m_val, _ = _rbf_mmd(h1, h2, gamma=gamma_ref)
            hh_mmd.append(m_val)
            if rep < 10:
                X_hh = np.vstack([h1, h2])
                y_hh = np.array([0] * len(h1) + [1] * len(h2))
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)
                oof = np.zeros(len(y_hh))
                for tr, te in skf.split(X_hh, y_hh):
                    clf = LogisticRegression(C=1.0, max_iter=500)
                    clf.fit(X_hh[tr], y_hh[tr])
                    oof[te] = clf.predict_proba(X_hh[te])[:, 1]
                hh_auroc.append(float(roc_auc_score(y_hh, oof)))

        # Observed Human vs Sim (matched 1-to-1 per context)
        pick = rng.integers(0, M, size=N)
        E_s_one = np.vstack([E_s[i, pick[i]] for i in range(N)])
        obs_d_emb = float(
            np.linalg.norm(E_s_one.mean(axis=0) - E_h.mean(axis=0))
            / max(1e-12, sigma_pool)
        )
        obs_mmd, _ = _rbf_mmd(E_s_one, E_h, gamma=gamma_ref)

        X_hs = np.vstack([E_h, E_s_one])
        y_hs = np.array([0] * N + [1] * N)
        grp_hs = np.array(list(range(N)) + list(range(N)))
        gkf = GroupKFold(n_splits=5)
        oof_hs = np.zeros(len(y_hs))
        for tr, te in gkf.split(X_hs, y_hs, grp_hs):
            clf = LogisticRegression(C=1.0, max_iter=500)
            clf.fit(X_hs[tr], y_hs[tr])
            oof_hs[te] = clf.predict_proba(X_hs[te])[:, 1]
        obs_auroc = float(roc_auc_score(y_hs, oof_hs))

        hh_d_p99 = float(np.percentile(hh_d_emb, 99))
        hh_mmd_p99 = float(np.percentile(hh_mmd, 99))

        out[em_name] = {
            "dim": int(E.shape[1]),
            "hh_noise_floor": {
                "d_emb_mean": round(float(np.mean(hh_d_emb)), 4),
                "d_emb_p99": round(hh_d_p99, 4),
                "mmd_mean": round(float(np.mean(hh_mmd)), 4),
                "mmd_p99": round(hh_mmd_p99, 4),
                "c2st_auroc_mean": round(float(np.mean(hh_auroc)), 4),
            },
            "human_vs_sim_observed": {
                "d_emb": round(obs_d_emb, 4),
                "ratio_to_hh_p99_d": round(obs_d_emb / max(1e-9, hh_d_p99), 2),
                "mmd": round(obs_mmd, 4),
                "ratio_to_hh_p99_mmd": round(obs_mmd / max(1e-9, hh_mmd_p99), 2),
                "c2st_auroc": round(obs_auroc, 4),
            },
        }
    return out


def compute_step2_organic_clusters_and_axes(
    emb_dict: dict[str, np.ndarray],
    rows: list[dict[str, Any]],
    by_ctx: dict[str, dict[str, int]],
    cids: list[str],
    sim_models: list[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Discover organic clusters & consensus SVD directions from pure paired embeddings (zero regexes!)."""
    N = len(cids)

    # For each embedder, compute paired residual Delta_i = mean_m(e_{i,m}) - e_{i,human}
    # and compress to top 32 SVD coordinates (preserving >85% signal while equalizing dimension across 768d..3072d!)
    per_emb_blocks: list[np.ndarray] = []
    per_emb_delta: dict[str, np.ndarray] = {}
    per_emb_basis: dict[
        str, np.ndarray
    ] = {}  # (D_em, K_axes) for projecting tau2 trajectories!
    per_emb_centroids: dict[
        str, np.ndarray
    ] = {}  # (K_clusters, D_em) in paired-diff or turn space!

    for em_name, E_raw in sorted(emb_dict.items()):
        E = _l2_norm(E_raw)
        E_h = np.vstack([E[by_ctx[cid]["human"]] for cid in cids])
        E_s_mean = np.mean(
            [np.vstack([E[by_ctx[cid][m]] for cid in cids]) for m in sim_models], axis=0
        )
        Delta = E_s_mean - E_h  # (N, D)
        per_emb_delta[em_name] = Delta
        # Normalize block Frobenius norm to sqrt(N) so every embedder family has equal weight!
        frob = float(np.linalg.norm(Delta))
        u, s, _ = np.linalg.svd(Delta / max(1e-12, frob), full_matrices=False)
        k_sub = min(32, len(s))
        per_emb_blocks.append(u[:, :k_sub] * s[:k_sub])

    # Consensus Multi-Embedder Representation (N, sum(k_sub))
    Z_consensus = np.hstack(per_emb_blocks)
    Z_unit = _l2_norm(Z_consensus)

    # Select optimal K in [4..8] by silhouette score on directional paired residuals `Z_unit`
    sil_by_k: dict[int, float] = {}
    km_by_k: dict[int, KMeans] = {}
    for k_try in range(4, 9):
        km = KMeans(n_clusters=k_try, n_init=25, random_state=42)
        lbl = km.fit_predict(Z_unit)
        sil_by_k[k_try] = round(
            float(silhouette_score(Z_unit, lbl, metric="cosine")), 4
        )
        km_by_k[k_try] = km

    best_k = max(sil_by_k, key=lambda k: sil_by_k[k])
    # Ensure at least 5 clusters if K=4 and K=5/6 are within 0.015 so fine archetypes aren't merged
    for k_cand in (6, 5):
        if k_cand in sil_by_k and sil_by_k[k_cand] >= sil_by_k[best_k] - 0.015:
            best_k = k_cand
            break
    labels = km_by_k[best_k].labels_

    # Cross-embedder cluster agreement: cluster each embedder's Delta independently & compute pairwise ARI!
    indep_labels: dict[str, np.ndarray] = {}
    for em_name, Delta in per_emb_delta.items():
        km_single = KMeans(n_clusters=best_k, n_init=20, random_state=42)
        indep_labels[em_name] = km_single.fit_predict(_l2_norm(Delta))

    ari_pairs = []
    em_keys = sorted(indep_labels.keys())
    for i in range(len(em_keys)):
        for j in range(i + 1, len(em_keys)):
            ari = adjusted_rand_score(
                indep_labels[em_keys[i]], indep_labels[em_keys[j]]
            )
            ari_pairs.append(
                {
                    "emb_a": em_keys[i],
                    "emb_b": em_keys[j],
                    "adjusted_rand_index": round(float(ari), 4),
                }
            )

    # Extract pure medoid exemplars for each organic cluster (ranked ONLY by cosine closeness to cluster centroid!)
    clusters_out: list[dict[str, Any]] = []
    centroids_unit = _l2_norm(km_by_k[best_k].cluster_centers_)
    for c_idx in range(best_k):
        mask = np.where(labels == c_idx)[0]
        sims_to_cent = Z_unit[mask] @ centroids_unit[c_idx]
        order = mask[np.argsort(-sims_to_cent)]

        # Magnitude of divergence in this cluster (mean L2 norm of Delta across embedders)
        mean_shift_mag = float(
            np.mean(
                [
                    np.linalg.norm(per_emb_delta[em][mask], axis=1).mean()
                    for em in em_keys
                ]
            )
        )
        ds_counts: dict[str, int] = {}
        dom_counts: dict[str, int] = {}
        for idx_i in mask:
            hr = rows[by_ctx[cids[int(idx_i)]]["human"]]
            ds_counts[hr["source_dataset"]] = ds_counts.get(hr["source_dataset"], 0) + 1
            dom_counts[hr["domain"]] = dom_counts.get(hr["domain"], 0) + 1

        exemplars = []
        for idx_i in order[:5]:
            cid = cids[int(idx_i)]
            hr = rows[by_ctx[cid]["human"]]
            sr = {m: rows[by_ctx[cid][m]]["cleaned_text"][:280] for m in sim_models}
            exemplars.append(
                {
                    "context_id": cid,
                    "dataset": hr["source_dataset"],
                    "domain": hr["domain"],
                    "turn_index": hr["turn_index"],
                    "cosine_to_centroid": round(
                        float(Z_unit[int(idx_i)] @ centroids_unit[c_idx]), 4
                    ),
                    "prev_agent": hr["prev_agent_text"][:280],
                    "human_reply": hr["cleaned_text"][:280],
                    "sim_replies": sr,
                }
            )

        clusters_out.append(
            {
                "cluster_id": c_idx,
                "size": int(len(mask)),
                "share_pct": round(100.0 * len(mask) / N, 1),
                "mean_embedding_divergence_norm": round(mean_shift_mag, 4),
                "dataset_mix": ds_counts,
                "top_domains": dict(
                    sorted(dom_counts.items(), key=lambda kv: -kv[1])[:4]
                ),
                "pure_medoid_exemplars": exemplars,
            }
        )

    # Also build projection bases `V_axes` (top 6 consensus SVD directions mapped into each cloud embedder's space)
    # AND turn-space simulator-vs-human cluster centroids in each cloud embedder so ANY trajectory `(a_t, u_t)` can be projected!
    u_cons, s_cons, _ = np.linalg.svd(Z_consensus, full_matrices=False)
    n_axes = 6
    U_top = u_cons[:, :n_axes]  # (N, 6) consensus context scores!

    axes_exemplars = []
    for a_i in range(n_axes):
        sc = U_top[:, a_i]
        # Orient so mean score >= 0
        if sc.mean() < 0:
            sc = -sc
            U_top[:, a_i] = sc
        pos_idx = np.argsort(-sc)[:3]
        neg_idx = np.argsort(sc)[:2]
        axes_exemplars.append(
            {
                "axis_id": a_i + 1,
                "singular_value": round(float(s_cons[a_i]), 4),
                "variance_share_pct": round(
                    100.0 * float(s_cons[a_i] ** 2 / np.sum(s_cons**2)), 2
                ),
                "top_positive_pole_exemplars": [
                    {
                        "context_id": cids[int(ix)],
                        "prev_agent": rows[by_ctx[cids[int(ix)]]["human"]][
                            "prev_agent_text"
                        ][:240],
                        "human_reply": rows[by_ctx[cids[int(ix)]]["human"]][
                            "cleaned_text"
                        ][:240],
                        "sim_sample": rows[by_ctx[cids[int(ix)]][sim_models[0]]][
                            "cleaned_text"
                        ][:240],
                    }
                    for ix in pos_idx
                ],
                "top_negative_pole_exemplars": [
                    {
                        "context_id": cids[int(ix)],
                        "prev_agent": rows[by_ctx[cids[int(ix)]]["human"]][
                            "prev_agent_text"
                        ][:240],
                        "human_reply": rows[by_ctx[cids[int(ix)]]["human"]][
                            "cleaned_text"
                        ][:240],
                        "sim_sample": rows[by_ctx[cids[int(ix)]][sim_models[0]]][
                            "cleaned_text"
                        ][:240],
                    }
                    for ix in neg_idx
                ],
            }
        )

    # Map consensus axes + cluster prototypes into every embedder's native D-dim turn space!
    # Specifically: for axis k, direction in embedder m is `v_k^{(m)} = normalize(Delta^{(m)T} U_top[:, k])` (D_m,)
    # And for cluster c, prototype shift vector is `p_c^{(m)} = normalize(mean_{i in c} Delta_i^{(m)})` + human centroid `h_c^{(m)}`!
    for em_name, E_raw in emb_dict.items():
        E = _l2_norm(E_raw)
        Delta = per_emb_delta[em_name]  # (N, D)
        V_em = Delta.T @ U_top  # (D, n_axes)
        # Orthonormalize via QR so coordinates in D-space are orthogonal!
        Q_em, _ = np.linalg.qr(V_em)
        # Keep sign aligned with V_em
        for a_i in range(n_axes):
            if float(Q_em[:, a_i] @ V_em[:, a_i]) < 0:
                Q_em[:, a_i] *= -1.0
        per_emb_basis[em_name] = Q_em  # (D, n_axes)

        # Prototype directions for the K organic clusters in D-space:
        # Turn-level Simulator excess vector for cluster c: mean(e_{i,sim} - e_{i,human}) for i in cluster c
        P_em = np.vstack(
            [
                _l2_norm(Delta[labels == c_i].mean(axis=0, keepdims=True))[0]
                for c_i in range(best_k)
            ]
        )  # (best_k, D)
        per_emb_centroids[em_name] = P_em

    summary = {
        "num_embedders_in_consensus": len(emb_dict),
        "embedders_used": sorted(emb_dict.keys()),
        "silhouette_by_k": sil_by_k,
        "selected_k": best_k,
        "cross_embedder_cluster_ari": ari_pairs,
        "organic_clusters": clusters_out,
        "consensus_svd_axes": axes_exemplars,
    }
    return summary, per_emb_basis, per_emb_centroids


def run_step3_pure_embedding_tau2_regression(
    repo_root: Path,
    per_emb_basis: dict[str, np.ndarray],
    per_emb_centroids: dict[str, np.ndarray],
    work_dir: Path,
) -> dict[str, Any]:
    """Embed ALL 1,387 full `tau2-bench` trajectories + 495 `TAU-USI` human calls and regress `Pass^1` PURELY in embedding space!"""
    # Pull raw 15 simulation files from GCS so we have every turn's text!
    sim_dir = work_dir / "tau2_15_runs"
    sim_dir.mkdir(parents=True, exist_ok=True)
    if len(list(sim_dir.glob("*.json"))) < 15:
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                "-r",
                f"{DEFAULT_GCS_PREFIX}/full_tau2_278_sweep/*",
                str(sim_dir),
            ],
            check=True,
        )

    call_records: list[dict[str, Any]] = []
    all_pair_texts_set: dict[str, None] = {}

    for p in sorted(sim_dir.glob("tau2_full_*.json")):
        _, calls = load_tau2_results_calls(p)
        for c in calls:
            pairs = []
            sample_turns = []
            last_a = "<START>"
            for t in c.turns:
                if t.role == "agent" and t.text:
                    last_a = delexicalize_text(t.text)[:400]
                elif t.role == "user" and t.text:
                    u_clean = delexicalize_text(t.text)[:400]
                    if u_clean:
                        pt = f"Agent: {last_a}\nUser: {u_clean}"
                        pairs.append(pt)
                        all_pair_texts_set[pt] = None
                        if len(sample_turns) < 3:
                            sample_turns.append(t.text[:220])
            if pairs:
                call_records.append(
                    {
                        "source": "tau2_sim",
                        "domain": c.domain,
                        "task_id": str(c.task_id),
                        "user_llm": str(c.user_llm),
                        "passed": 1 if (c.reward or 0.0) >= 0.999 else 0,
                        "num_turns": len(pairs),
                        "pair_texts": pairs,
                        "sample_turns": sample_turns,
                    }
                )

    # Also include the 495 real TAU-USI human trajectories for direct projection onto the same embedding axes!
    tau_usi_calls = load_tau_usi_calls(repo_root / "data/external_human/tau_usi")
    human_call_records: list[dict[str, Any]] = []
    for c in tau_usi_calls:
        pairs = []
        last_a = "<START>"
        for t in c.turns:
            if t.role == "agent" and t.text:
                last_a = delexicalize_text(t.text)[:400]
            elif t.role == "user" and t.text:
                u_clean = delexicalize_text(t.text)[:400]
                if u_clean:
                    pt = f"Agent: {last_a}\nUser: {u_clean}"
                    pairs.append(pt)
                    all_pair_texts_set[pt] = None
        if pairs:
            human_call_records.append(
                {
                    "domain": c.domain,
                    "task_id": str(c.task_id),
                    "passed": 1 if (c.reward or 0.0) >= 0.999 else 0,
                    "pair_texts": pairs,
                }
            )

    uniq_pairs = list(all_pair_texts_set.keys())
    p2i = {pt: idx for idx, pt in enumerate(uniq_pairs)}
    print(
        f"[Step 3] Embedding {len(uniq_pairs)} unique `(agent, user)` turns across 1,387 tau2 sims + 495 TAU-USI human runs..."
    )

    target_embedders = [
        em
        for em in ("gemini/text-embedding-004", "openai/text-embedding-3-small")
        if em in per_emb_basis
    ]
    out_by_embedder: dict[str, Any] = {}

    for em_name in target_embedders:
        prov = EmbeddingProvider(em_name, cache_dir=work_dir / "step3_emb_cache")
        V_turns = _l2_norm(prov.embed(uniq_pairs).astype(np.float64))

        # Mean-pool normalized turn vectors per call
        call_vecs = np.vstack(
            [
                _l2_norm(
                    V_turns[[p2i[pt] for pt in rec["pair_texts"]]].mean(
                        axis=0, keepdims=True
                    )
                )[0]
                for rec in call_records
            ]
        )  # (N_calls, D)
        human_vecs = np.vstack(
            [
                _l2_norm(
                    V_turns[[p2i[pt] for pt in rec["pair_texts"]]].mean(
                        axis=0, keepdims=True
                    )
                )[0]
                for rec in human_call_records
            ]
        )  # (495, D)

        # True TAU-USI Human-to-Sim shift vector `w_sim2real` in this embedder space!
        air_ret_mask = np.array(
            [r["domain"] in {"airline", "retail"} for r in call_records]
        )
        w_human_to_sim = _l2_norm(
            (call_vecs[air_ret_mask].mean(axis=0) - human_vecs.mean(axis=0))[None, :]
        )[0]

        # Project each call onto:
        #   (a) the 6 organic consensus axes `Q_em` (D, 6), and
        #   (b) the K organic cluster directions `P_em` (K, D) (both mean projection AND fraction of turns closest to cluster c!)
        Q_em = per_emb_basis[em_name]  # (D, 6)
        P_em = per_emb_centroids[em_name]  # (K, D)
        K_cl = P_em.shape[0]

        axis_proj = call_vecs @ Q_em  # (N_calls, 6)
        cluster_proj = call_vecs @ P_em.T  # (N_calls, K)
        # Also turn-level cluster assignment frequency per call
        cluster_freq = np.zeros((len(call_records), K_cl), dtype=np.float64)
        for idx_c, rec in enumerate(call_records):
            t_vecs = V_turns[[p2i[pt] for pt in rec["pair_texts"]]]
            best_c = np.argmax(t_vecs @ P_em.T, axis=1)
            for c_id in range(K_cl):
                cluster_freq[idx_c, c_id] = float(np.mean(best_c == c_id))

        # Group by `(domain, task_id)` and filter to the 152 discordant tasks
        by_task: dict[tuple[str, str], list[int]] = {}
        for idx_c, rec in enumerate(call_records):
            by_task.setdefault((rec["domain"], rec["task_id"]), []).append(idx_c)
        disc_tasks = [
            idxs
            for idxs in by_task.values()
            if len(idxs) >= 2 and len({call_records[i]["passed"] for i in idxs}) > 1
        ]

        E_tilde_list = []
        ax_tilde_list = []
        cl_tilde_list = []
        cf_tilde_list = []
        y_tilde_list = []
        y_bin_list = []
        task_grp_list = []
        disc_flat_meta = []

        for t_num, idxs in enumerate(disc_tasks):
            ys = np.array([float(call_records[i]["passed"]) for i in idxs])
            E_sub = call_vecs[idxs]
            ax_sub = axis_proj[idxs]
            cl_sub = cluster_proj[idxs]
            cf_sub = cluster_freq[idxs]

            E_tilde_list.append(E_sub - E_sub.mean(axis=0, keepdims=True))
            ax_tilde_list.append(ax_sub - ax_sub.mean(axis=0, keepdims=True))
            cl_tilde_list.append(cl_sub - cl_sub.mean(axis=0, keepdims=True))
            cf_tilde_list.append(cf_sub - cf_sub.mean(axis=0, keepdims=True))
            y_tilde_list.extend((ys - ys.mean()).tolist())
            y_bin_list.extend([int(call_records[i]["passed"]) for i in idxs])
            task_grp_list.extend([t_num] * len(idxs))
            for i in idxs:
                disc_flat_meta.append(call_records[i])

        E_tilde = np.vstack(E_tilde_list)  # (N_disc, D)
        ax_tilde = np.vstack(ax_tilde_list)  # (N_disc, 6)
        cl_tilde = np.vstack(cl_tilde_list)  # (N_disc, K)
        cf_tilde = np.vstack(cf_tilde_list)  # (N_disc, K)
        y_tilde = np.asarray(y_tilde_list, dtype=np.float64)
        y_bin = np.asarray(y_bin_list, dtype=int)
        task_grps = np.asarray(task_grp_list, dtype=int)

        # 1) Pure Embedding Out-of-Fold Prediction of Within-Task Pass/Fail (`GroupKFold` by `task_id` — ZERO hand-made features!)
        gkf = GroupKFold(n_splits=5)
        oof_pred = np.zeros(len(y_tilde))
        w_folds = []
        for tr, te in gkf.split(E_tilde, y_bin, task_grps):
            reg = Ridge(alpha=10.0)
            reg.fit(E_tilde[tr], y_tilde[tr])
            oof_pred[te] = reg.predict(E_tilde[te])
            w_folds.append(reg.coef_)
        oof_r, oof_p = pearsonr(oof_pred, y_tilde)
        oof_auc = float(roc_auc_score(y_bin, oof_pred))
        w_pass = _l2_norm(np.mean(w_folds, axis=0, keepdims=True))[0]

        # Cosine angle between the pure `Human -> Sim` shift direction and the `Within-Task Pass^1` direction!
        cos_sim2real_vs_pass = float(w_human_to_sim @ w_pass)

        # 2) Within-Task `Pass^1` correlation for EACH of the 6 organic consensus SVD axes & K organic clusters!
        axis_pass_corrs = []
        for a_i in range(ax_tilde.shape[1]):
            rv, pv = pearsonr(ax_tilde[:, a_i], y_tilde)
            axis_pass_corrs.append(
                {
                    "axis_id": a_i + 1,
                    "within_task_r_with_pass": round(float(rv), 4),
                    "p_value": float(f"{pv:.3e}"),
                }
            )
        cluster_pass_corrs = []
        for c_i in range(cl_tilde.shape[1]):
            rv_proj, pv_proj = pearsonr(cl_tilde[:, c_i], y_tilde)
            rv_freq, pv_freq = pearsonr(cf_tilde[:, c_i], y_tilde)
            cluster_pass_corrs.append(
                {
                    "cluster_id": c_i,
                    "within_task_r_alignment": round(float(rv_proj), 4),
                    "p_alignment": float(f"{pv_proj:.3e}"),
                    "within_task_r_turn_share": round(float(rv_freq), 4),
                    "p_turn_share": float(f"{pv_freq:.3e}"),
                }
            )

        # 3) Extract concrete SAME-TASK PASS vs FAIL exemplar pairs ranked purely by `E_tilde @ w_pass`!
        scores_pass_dir = E_tilde @ w_pass
        # Find tasks with largest within-task gap on `w_pass` where high-score passed and low-score failed
        by_tnum: dict[int, list[int]] = {}
        for idx_f, tn in enumerate(task_grps):
            by_tnum.setdefault(int(tn), []).append(idx_f)

        task_contrasts = []
        for tn, f_idxs in by_tnum.items():
            passed_f = [i for i in f_idxs if y_bin[i] == 1]
            failed_f = [i for i in f_idxs if y_bin[i] == 0]
            if not passed_f or not failed_f:
                continue
            best_p = max(passed_f, key=lambda i: scores_pass_dir[i])
            worst_f = min(failed_f, key=lambda i: scores_pass_dir[i])
            gap_w = float(scores_pass_dir[best_p] - scores_pass_dir[worst_f])
            task_contrasts.append(
                (
                    gap_w,
                    {
                        "domain": disc_flat_meta[best_p]["domain"],
                        "task_id": disc_flat_meta[best_p]["task_id"],
                        "w_pass_gap": round(gap_w, 4),
                        "passing_sim": {
                            "user_llm": disc_flat_meta[best_p]["user_llm"],
                            "num_turns": disc_flat_meta[best_p]["num_turns"],
                            "sample_user_turns": disc_flat_meta[best_p]["sample_turns"],
                        },
                        "failing_sim": {
                            "user_llm": disc_flat_meta[worst_f]["user_llm"],
                            "num_turns": disc_flat_meta[worst_f]["num_turns"],
                            "sample_user_turns": disc_flat_meta[worst_f][
                                "sample_turns"
                            ],
                        },
                    },
                )
            )
        task_contrasts.sort(key=lambda t: -t[0])

        out_by_embedder[em_name] = {
            "num_discordant_tasks": len(disc_tasks),
            "num_discordant_runs": len(y_tilde),
            "pure_embedding_oof_within_task_r": round(float(oof_r), 4),
            "pure_embedding_oof_within_task_p": float(f"{oof_p:.3e}"),
            "pure_embedding_oof_pass_fail_auroc": round(oof_auc, 4),
            "cosine_human_to_sim_vs_pass_direction": round(cos_sim2real_vs_pass, 4),
            "consensus_axes_within_task_pass_coupling": axis_pass_corrs,
            "organic_clusters_within_task_pass_coupling": cluster_pass_corrs,
            "top_same_task_pass_vs_fail_exemplars_along_w_pass": [
                x[1] for x in task_contrasts[:5]
            ],
        }

    return out_by_embedder


def compute_step4_posthoc_d1_d4_check(
    X_113: np.ndarray,
    feat_names: list[str],
    by_ctx: dict[str, dict[str, int]],
    cids: list[str],
    sim_models: list[str],
    cluster_labels: np.ndarray,
) -> dict[str, Any]:
    """Post-hoc check: ONLY after organic clusters are found, check how much D1-D4 explains cluster membership."""
    from experiments.user_fidelity.run_ground_up_discovery import (
        ALL_D1_D4_PROXY_FEATURES,
    )

    X_h = np.vstack([X_113[by_ctx[cid]["human"]] for cid in cids])
    X_s = np.mean(
        [np.vstack([X_113[by_ctx[cid][m]] for cid in cids]) for m in sim_models], axis=0
    )
    Delta_X = X_s - X_h

    d14_idx = [
        feat_names.index(fn) for fn in ALL_D1_D4_PROXY_FEATURES if fn in feat_names
    ]
    X_d14 = StandardScaler().fit_transform(Delta_X[:, d14_idx])

    # Multiclass 5-fold CV AUROC (macro OvR) predicting organic embedding cluster ID from D1-D4 alone!
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_cl = len(set(cluster_labels.tolist()))
    oof_probs = np.zeros((len(cids), n_cl))
    for tr, te in skf.split(X_d14, cluster_labels):
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit(X_d14[tr], cluster_labels[tr])
        oof_probs[te] = clf.predict_proba(X_d14[te])
    macro_auc = float(
        roc_auc_score(cluster_labels, oof_probs, multi_class="ovr", average="macro")
    )
    per_cl_auc = {
        f"cluster_{c_i}": round(
            float(
                roc_auc_score((cluster_labels == c_i).astype(int), oof_probs[:, c_i])
            ),
            4,
        )
        for c_i in range(n_cl)
    }
    return {
        "d1_d4_predicting_organic_clusters_macro_auroc": round(macro_auc, 4),
        "chance_auroc": 0.5,
        "per_cluster_d1_d4_auroc": per_cl_auc,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()

    repo_root = Path("/home/shreyaspatel/tau2-bench")
    work_dir = Path("/tmp/tau2_pure_emb_discovery")
    work_dir.mkdir(parents=True, exist_ok=True)

    # Pull counterfactuals + all cached embedding npz files from GCS
    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            f"{DEFAULT_GCS_PREFIX}/exhaustive_dataset_v1/counterfactual_turns.jsonl.gz",
            f"{DEFAULT_GCS_PREFIX}/exhaustive_dataset_v1/features_and_embeddings/counterfactual_features_112.npz",
            f"{DEFAULT_GCS_PREFIX}/exhaustive_dataset_v1/features_and_embeddings/cf_emb_gemini_text-embedding-004.npz",
            f"{DEFAULT_GCS_PREFIX}/exhaustive_dataset_v1/features_and_embeddings/cf_emb_gemini_gemini-embedding-001.npz",
            str(work_dir),
        ],
        check=True,
    )
    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            "-r",
            f"{DEFAULT_GCS_PREFIX}/open_embeddings_audit/open_embs/*",
            str(work_dir),
        ],
        check=False,
    )

    with gzip.open(
        work_dir / "counterfactual_turns.jsonl.gz", "rt", encoding="utf-8"
    ) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    fnpz = np.load(work_dir / "counterfactual_features_112.npz", allow_pickle=True)
    X_113 = fnpz["X"].astype(np.float64)
    feat_names = [str(x) for x in fnpz["feature_names"]]

    by_ctx: dict[str, dict[str, int]] = {}
    sim_models_set: set[str] = set()
    for idx, r in enumerate(rows):
        by_ctx.setdefault(r["context_id"], {})[r["model_short"]] = idx
        if r["model_short"] != "human":
            sim_models_set.add(r["model_short"])
    sim_models = sorted(sim_models_set)
    cids = sorted(
        cid
        for cid, mp in by_ctx.items()
        if "human" in mp and all(m in mp for m in sim_models)
    )

    # Align all cached embedding `.npz` files + OpenAI `text-embedding-3-small` if key in env
    pair_texts_std = [
        f"Agent: {delexicalize_text(r['prev_agent_text'])}\nUser: {delexicalize_text(r['response_text'])}"
        for r in rows
    ]
    from experiments.user_fidelity.run_open_embeddings_audit import _delex_simple

    pair_texts_open = [
        f"Agent: {_delex_simple(r['prev_agent_text'])[:400]}\nUser: {_delex_simple(r['response_text'])[:400]}"
        for r in rows
    ]

    emb_dict: dict[str, np.ndarray] = {}
    # First check which subset of rows is covered by the open-weight CPU `.npz` caches
    open_npz_files = [
        ("BAAI/bge-base-en-v1.5", "cf_emb_BAAI_bge-base-en-v1.5.npz"),
        (
            "Snowflake/snowflake-arctic-embed-m-v1.5",
            "cf_emb_Snowflake_snowflake-arctic-embed-m-v1.5.npz",
        ),
        ("Qwen/Qwen3-Embedding-0.6B", "cf_emb_Qwen_Qwen3-Embedding-0.6B.npz"),
    ]
    loaded_open_maps: dict[str, tuple[dict[str, int], np.ndarray]] = {}
    for label, fname in open_npz_files:
        p = work_dir / fname
        if p.exists():
            npz = np.load(p, allow_pickle=True)
            loaded_open_maps[label] = (
                {str(t): i for i, t in enumerate(npz["texts"])},
                npz["vecs"].astype(np.float64),
            )

    if loaded_open_maps:
        # Restrict cids to the stratified contexts encoded across all open-weight + cloud models so all 7 embedders align 1-to-1!
        valid_cids = []
        for cid in cids:
            idxs_cid = list(by_ctx[cid].values())
            if all(
                all(pair_texts_open[ix] in t2i for ix in idxs_cid)
                for t2i, _ in loaded_open_maps.values()
            ):
                valid_cids.append(cid)
        if len(valid_cids) >= 200:
            cids = valid_cids
            keep_row_set = {ix for cid in cids for ix in by_ctx[cid].values()}
            # Rebuild compact rows & by_ctx on the aligned 7-embedder context set
            old_to_new = {}
            new_rows = []
            new_X = []
            new_pt_std = []
            new_pt_open = []
            for old_i, r in enumerate(rows):
                if old_i in keep_row_set:
                    old_to_new[old_i] = len(new_rows)
                    new_rows.append(r)
                    new_X.append(X_113[old_i])
                    new_pt_std.append(pair_texts_std[old_i])
                    new_pt_open.append(pair_texts_open[old_i])
            rows = new_rows
            X_113 = np.vstack(new_X)
            pair_texts_std = new_pt_std
            pair_texts_open = new_pt_open
            by_ctx = {
                cid: {ms: old_to_new[old_ix] for ms, old_ix in by_ctx[cid].items()}
                for cid in cids
            }
            for label, (t2i, vecs) in loaded_open_maps.items():
                emb_dict[label] = np.vstack([vecs[t2i[k]] for k in pair_texts_open])

    for label, fname in [
        ("gemini/text-embedding-004", "cf_emb_gemini_text-embedding-004.npz"),
        ("gemini/gemini-embedding-001", "cf_emb_gemini_gemini-embedding-001.npz"),
    ]:
        p = work_dir / fname
        if p.exists():
            npz = np.load(p, allow_pickle=True)
            t2i = {str(t): i for i, t in enumerate(npz["texts"])}
            vecs = npz["vecs"].astype(np.float64)
            if all(k in t2i for k in pair_texts_std):
                emb_dict[label] = np.vstack([vecs[t2i[k]] for k in pair_texts_std])

    if os.getenv("OPENAI_API_KEY"):
        uniq_std = list(dict.fromkeys(pair_texts_std))
        u2i = {t: i for i, t in enumerate(uniq_std)}
        for oa_em in ("openai/text-embedding-3-small", "openai/text-embedding-3-large"):
            prov_oa = EmbeddingProvider(oa_em, cache_dir=work_dir / "step3_emb_cache")
            v_oa = prov_oa.embed(uniq_std).astype(np.float64)
            emb_dict[oa_em] = np.vstack([v_oa[u2i[k]] for k in pair_texts_std])

    print(
        f"[Pure Discovery] Active aligned embedders ({len(emb_dict)}): {list(emb_dict.keys())}"
    )

    # Step 1: Embedding-space HH Noise Floor
    step1 = compute_step1_embedding_hh_noise_floor(emb_dict, by_ctx, cids, sim_models)

    # Step 2: Organic Multi-Embedder Consensus Clusters & Axes (Zero regexes!)
    step2, per_emb_basis, per_emb_centroids = compute_step2_organic_clusters_and_axes(
        emb_dict, rows, by_ctx, cids, sim_models
    )

    # Recompute cluster labels for post-hoc Step 4 check
    blocks = []
    for em_name in sorted(emb_dict.keys()):
        E = _l2_norm(emb_dict[em_name])
        E_h = np.vstack([E[by_ctx[cid]["human"]] for cid in cids])
        E_s = np.mean(
            [np.vstack([E[by_ctx[cid][m]] for cid in cids]) for m in sim_models], axis=0
        )
        Delta = E_s - E_h
        u, s, _ = np.linalg.svd(
            Delta / max(1e-12, float(np.linalg.norm(Delta))), full_matrices=False
        )
        blocks.append(u[:, : min(32, len(s))] * s[: min(32, len(s))])
    Z_unit = _l2_norm(np.hstack(blocks))
    km_final = KMeans(n_clusters=step2["selected_k"], n_init=25, random_state=42)
    cluster_labels = km_final.fit_predict(Z_unit)

    # Step 3: Pure Embedding Within-Task Pass^1 Regression across all 152 discordant tau2-bench tasks!
    step3 = run_step3_pure_embedding_tau2_regression(
        repo_root, per_emb_basis, per_emb_centroids, work_dir
    )

    # Step 4: Post-Hoc D1-D4 alignment check (ONLY after organic clusters exist!)
    step4 = compute_step4_posthoc_d1_d4_check(
        X_113, feat_names, by_ctx, cids, sim_models, cluster_labels
    )

    out_dir = repo_root / "src/experiments/user_fidelity/results/ground_up_discovery"
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir = out_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Diagnostic Figure: Multi-Embedder HH Noise Floor vs Human-Sim Gap + Pure Embedding Pass^1 Prediction
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=160)
    em_names = list(step1.keys())
    short_em = [
        e.split("/")[-1]
        .replace("snowflake-arctic-embed-", "arctic-")
        .replace("modernbert-embed-base", "modernbert")
        .replace("Qwen3-Embedding-0.6B", "Qwen3-0.6B")
        for e in em_names
    ]
    x = np.arange(len(em_names))
    w = 0.36
    hh_vals = [step1[e]["hh_noise_floor"]["c2st_auroc_mean"] for e in em_names]
    hs_vals = [step1[e]["human_vs_sim_observed"]["c2st_auroc"] for e in em_names]
    axes[0].bar(
        x - w / 2,
        hh_vals,
        w,
        label="Human-vs-Human Split-Half Noise Floor",
        color="#888888",
    )
    axes[0].bar(
        x + w / 2,
        hs_vals,
        w,
        label="Observed Human-vs-Sim (Matched Contexts)",
        color="#d95f02",
    )
    axes[0].axhline(0.5, ls="--", color="#333333", lw=1.0)
    axes[0].set_ylim(0.42, 0.96)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_em, rotation=18, ha="right", fontsize=8.2)
    axes[0].set_ylabel("5-Fold Context-Grouped Embedding C2ST AUROC")
    axes[0].set_title(
        "Embedding-Space HH Noise Floor vs. Human–Sim Gap Across Families"
    )
    axes[0].legend(fontsize=8.2)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Within-Task Pass^1 Coupling of Organic Embedding Clusters
    first_em = next(iter(step3.keys()))
    cl_corrs = step3[first_em]["organic_clusters_within_task_pass_coupling"]
    c_ids = [
        f"Cluster {c['cluster_id']}\n({step2['organic_clusters'][c['cluster_id']]['share_pct']}%)"
        for c in cl_corrs
    ]
    r_vals = [c["within_task_r_alignment"] for c in cl_corrs]
    c_cols = [
        "#1b9e77" if rv > 0.08 else ("#e7298a" if rv < -0.08 else "#888888")
        for rv in r_vals
    ]
    axes[1].bar(np.arange(len(c_ids)), r_vals, color=c_cols, width=0.58)
    axes[1].axhline(0.0, color="#333333", lw=1.0)
    axes[1].set_xticks(np.arange(len(c_ids)))
    axes[1].set_xticklabels(c_ids, fontsize=8.3)
    axes[1].set_ylabel(
        f"Within-Task r with Pass^1 (152 Tasks, {first_em.split('/')[-1]})"
    )
    axes[1].set_title(
        f"Pure Embedding Organic Clusters -> Within-Task Pass^1\n(Raw Emb OOF AUROC = {step3[first_em]['pure_embedding_oof_pass_fail_auroc']:.3f})"
    )
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_p = figs_dir / "pure_embedding_discovery_and_pass1.png"
    fig.savefig(fig_p)
    plt.close(fig)

    payload = {
        "step1_embedding_hh_noise_floor": step1,
        "step2_organic_consensus_clusters_and_axes": step2,
        "step3_pure_embedding_within_task_tau2_coupling": step3,
        "step4_posthoc_d1_d4_alignment_with_organic_clusters": step4,
    }
    out_json = out_dir / "pure_embedding_discovery_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            str(out_json),
            str(fig_p),
            f"{DEFAULT_GCS_PREFIX}/ground_up_discovery/",
        ],
        check=False,
    )
    if args.cleanup:
        shutil.rmtree(work_dir, ignore_errors=True)
    print("PURE EMBEDDING DISCOVERY COMPLETE ->", out_json)


if __name__ == "__main__":
    main()
