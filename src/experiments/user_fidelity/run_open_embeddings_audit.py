"""Cross-Family Open-Weight Embedding Audit on Paired Human-vs-Sim Counterfactuals.

Runs 3 architecturally distinct open-weight embedding families locally on CPU
(one model loaded at a time for 7.8 GB VM RAM safety, offloaded to GCS, and
local HuggingFace download cache cleaned afterward):
  1. `Qwen/Qwen3-Embedding-0.6B` (Causal LLM-infused decoder, 1024d)
  2. `nomic-ai/modernbert-embed-base` (ModernBERT bidirectional encoder, 768d)
  3. `Snowflake/snowflake-arctic-embed-m-v1.5` (Enterprise hard-negative retrieval, 768d)

On our 1,000 exact context-matched `(goal, prefix_t)` counterfactuals (`6,000` turns
= Human + 5 Simulator LLMs), computes for each open-weight embedder:
  - Two-way paired variance decomposition (`% Context-Dependent Human-Sim`, `% Universal`, `% Model-Family`)
  - 5-fold Context-Grouped C2ST AUROC (Raw Embedding vs. Orthogonalized to D1-D4!)
  - Cross-embedding rank agreement (`Spearman rho`) with Google's `text-embedding-004`
    and `gemini-embedding-001` across the 5 simulator models (`RBF-MMD` & `C2ST`).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

DEFAULT_GCS_PREFIX = "gs://usersim-trace-store-347838016394/tau2_calibrated_user"

DEFAULT_OPEN_MODELS = [
    "BAAI/bge-base-en-v1.5",
    "Snowflake/snowflake-arctic-embed-m-v1.5",
    "Qwen/Qwen3-Embedding-0.6B",
]

D1_D4_PROXY_FEATURES = sorted(
    {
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
        "structured_id_count",
        "has_structured_id",
        "entity_density_per_word",
        "number_token_count",
        "uncertainty_count",
        "has_uncertainty",
        "certainty_count",
        "has_certainty",
        "clarify_q_count",
        "info_question_present",
        "multi_q_answered_all",
        "emotion_count",
        "has_emotion",
        "accusation_count",
        "pushback_q_count",
        "self_repair_present",
        "escalation_present",
        "refusal_accept_present",
    }
)


def _delex_simple(text: str) -> str:
    import re

    t = re.sub(r"###(?:STOP|TRANSFER|OUT-OF-SCOPE)###|/close", " ", text or "")
    t = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "<EMAIL>", t)
    t = re.sub(r"\$\s*\d+(?:,\d{3})*(?:\.\d{1,2})?\b", "<AMOUNT>", t)
    t = re.sub(r"\b\d{5}(?:-\d{4})?\b", "<ZIP>", t)
    return re.sub(r"\s+", " ", t).strip()


def _rbf_mmd(X: np.ndarray, Y: np.ndarray) -> float:
    """Fast unbiased RBF-MMD with median heuristic bandwidth."""
    Z = np.vstack([X, Y])
    sub = Z[: min(400, len(Z))]
    dists = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
    med = float(np.median(dists[dists > 0])) if np.any(dists > 0) else 1.0
    gamma = 1.0 / max(1e-6, med)

    def _k(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sq = (
            np.sum(A**2, axis=1, keepdims=True) + np.sum(B**2, axis=1) - 2.0 * (A @ B.T)
        )
        return np.exp(-gamma * np.maximum(0.0, sq))

    Kxx = _k(X, X)
    Kyy = _k(Y, Y)
    Kxy = _k(X, Y)
    n, m = len(X), len(Y)
    mmd2 = (
        (np.sum(Kxx) - np.trace(Kxx)) / (n * (n - 1))
        + (np.sum(Kyy) - np.trace(Kyy)) / (m * (m - 1))
        - 2.0 * np.mean(Kxy)
    )
    return float(max(0.0, mmd2) ** 0.5)


def evaluate_embedding_matrix(
    E: np.ndarray,
    rows: list[dict[str, Any]],
    X_113: np.ndarray,
    feat_names: list[str],
    seed: int = 42,
) -> dict[str, Any]:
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
    N, M = len(cids), len(sim_models)

    # Normalize vectors to unit L2 so Euclidean SS is directly comparable across dims/models
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E_norm = E / np.maximum(norms, 1e-12)

    E_human = np.vstack([E_norm[by_ctx[cid]["human"]] for cid in cids])
    E_sims = np.stack(
        [np.vstack([E_norm[by_ctx[cid][m]] for cid in cids]) for m in sim_models],
        axis=1,
    )
    D_emb = E_sims - E_human[:, None, :]

    total_ss = float(np.sum(D_emb**2))
    mu_univ = D_emb.mean(axis=(0, 1))
    ss_univ = float(N * M * np.sum(mu_univ**2))
    mu_m = D_emb.mean(axis=0)
    ss_model = float(N * np.sum((mu_m - mu_univ[None, :]) ** 2))
    ctx_bar = D_emb.mean(axis=1)
    ss_ctx_univ = float(M * np.sum((ctx_bar - mu_univ[None, :]) ** 2))
    ss_resid = max(0.0, total_ss - ss_univ - ss_model - ss_ctx_univ)

    # Per-model RBF-MMD vs Human on exact same N=1000 contexts
    per_model_mmd = {
        sim_models[m_i]: round(_rbf_mmd(E_sims[:, m_i, :], E_human), 5)
        for m_i in range(M)
    }

    # 5-fold Context-Grouped C2ST AUROC (Raw Embedding vs Orthogonalized to D1-D4!)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, M, size=N)
    E_s1 = np.vstack([E_sims[i, pick[i]] for i in range(N)])
    E_bin = np.vstack([E_human, E_s1])
    y_bin = np.array([0] * N + [1] * N)
    groups = np.array(list(range(N)) + list(range(N)))

    X_h = np.vstack([X_113[by_ctx[cid]["human"]] for cid in cids])
    X_s1 = np.vstack([X_113[by_ctx[cids[i]][sim_models[pick[i]]]] for i in range(N)])
    X_bin = np.vstack([X_h, X_s1])
    d14_idx = [feat_names.index(fn) for fn in D1_D4_PROXY_FEATURES if fn in feat_names]

    gkf = GroupKFold(n_splits=5)

    def _c2st(mat: np.ndarray) -> float:
        oof = np.zeros(len(y_bin))
        for tr, te in gkf.split(mat, y_bin, groups):
            sc = StandardScaler()
            clf = LogisticRegression(C=0.5, max_iter=500)
            clf.fit(sc.fit_transform(mat[tr]), y_bin[tr])
            oof[te] = clf.predict_proba(sc.transform(mat[te]))[:, 1]
        return float(roc_auc_score(y_bin, oof))

    E_resid = np.zeros_like(E_bin)
    for tr, te in gkf.split(E_bin, y_bin, groups):
        sc = StandardScaler()
        Ztr = sc.fit_transform(X_bin[tr][:, d14_idx])
        Zte = sc.transform(X_bin[te][:, d14_idx])
        reg = Ridge(alpha=20.0)
        reg.fit(Ztr, E_bin[tr])
        E_resid[te] = E_bin[te] - reg.predict(Zte)

    return {
        "dim": int(E.shape[1]),
        "num_matched_contexts": N,
        "ss_fractions": {
            "universal_mean_shift_pct": round(100.0 * ss_univ / total_ss, 2),
            "between_llm_family_pct": round(100.0 * ss_model / total_ss, 2),
            "context_dependent_human_sim_pct": round(100.0 * ss_ctx_univ / total_ss, 2),
            "within_context_model_residual_pct": round(100.0 * ss_resid / total_ss, 2),
        },
        "c2st_auroc_raw": round(_c2st(E_bin), 4),
        "c2st_auroc_orthogonalized_to_d1_d4": round(_c2st(E_resid), 4),
        "per_model_mmd_vs_human": per_model_mmd,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_OPEN_MODELS)
    parser.add_argument("--max-contexts", type=int, default=1000)
    args = parser.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf_emb_cache_tmp"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    work_dir = Path("/tmp/tau2_open_emb_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    # Pull counterfactuals + features + Google embeddings from GCS
    if not (work_dir / "counterfactual_turns.jsonl.gz").exists():
        print("[sync] Pulling exhaustive_dataset_v1 from GCS...")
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

    with gzip.open(
        work_dir / "counterfactual_turns.jsonl.gz", "rt", encoding="utf-8"
    ) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    fnpz = np.load(work_dir / "counterfactual_features_112.npz", allow_pickle=True)
    X_113 = fnpz["X"].astype(np.float64)
    feat_names = [str(x) for x in fnpz["feature_names"]]

    # Stratified subsample across ABCD & RealUserSim if max_contexts < 1000
    if args.max_contexts < 1000:
        import random

        rng_s = random.Random(42)
        abcd_cids = sorted(
            {r["context_id"] for r in rows if r["source_dataset"] == "abcd"}
        )
        rus_cids = sorted(
            {r["context_id"] for r in rows if r["source_dataset"] == "realusersim"}
        )
        rng_s.shuffle(abcd_cids)
        rng_s.shuffle(rus_cids)
        n_a = int(round(args.max_contexts * 0.6))
        n_r = args.max_contexts - n_a
        keep_set = set(abcd_cids[:n_a] + rus_cids[:n_r])
        keep_idx = [i for i, r in enumerate(rows) if r["context_id"] in keep_set]
        rows = [rows[i] for i in keep_idx]
        X_113 = X_113[keep_idx]

    pair_texts = [
        f"Agent: {_delex_simple(r['prev_agent_text'])[:400]}\nUser: {_delex_simple(r['response_text'])[:400]}"
        for r in rows
    ]
    uniq_texts = list(dict.fromkeys(pair_texts))
    t2i = {t: i for i, t in enumerate(uniq_texts)}
    row_to_u = [t2i[t] for t in pair_texts]
    print(
        f"[data] Loaded {len(rows)} counterfactual rows ({len(uniq_texts)} unique delex pairs)"
    )

    results: dict[str, Any] = {}

    # 1. Include Google cloud embeddings on the exact same eval function for 1-to-1 comparison
    for g_label, g_file in [
        ("gemini/text-embedding-004", "cf_emb_gemini_text-embedding-004.npz"),
        ("gemini/gemini-embedding-001", "cf_emb_gemini_gemini-embedding-001.npz"),
    ]:
        gp = work_dir / g_file
        if gp.exists():
            gnpz = np.load(gp, allow_pickle=True)
            gt2i = {str(t): i for i, t in enumerate(gnpz["texts"])}
            gvecs = gnpz["vecs"].astype(np.float64)
            # Match original delex keys
            aligned = []
            for r in rows:
                key_try = f"Agent: {_delex_simple(r['prev_agent_text'])}\nUser: {_delex_simple(r['response_text'])}"
                idx_g = gt2i.get(key_try)
                if idx_g is not None:
                    aligned.append(gvecs[idx_g])
            if len(aligned) == len(rows):
                results[g_label] = evaluate_embedding_matrix(
                    np.vstack(aligned), rows, X_113, feat_names
                )

    # 2. Run each open-weight embedding model sequentially on CPU
    from sentence_transformers import SentenceTransformer

    emb_out_dir = work_dir / "open_embs"
    emb_out_dir.mkdir(exist_ok=True)

    for model_name in args.models:
        t0 = time.time()
        print(f"[embed] Loading {model_name} ...")
        try:
            st = SentenceTransformer(
                model_name,
                device="cpu",
                trust_remote_code=True,
                model_kwargs={"dtype": "float32"},
            )
            if hasattr(st, "max_seq_length"):
                st.max_seq_length = min(int(st.max_seq_length or 192), 192)
            vecs = st.encode(
                uniq_texts,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
            elapsed = time.time() - t0
            print(f"[embed] {model_name} encoded {vecs.shape} in {elapsed:.1f}s")

            safe_name = model_name.replace("/", "_")
            npz_path = emb_out_dir / f"cf_emb_{safe_name}.npz"
            np.savez_compressed(
                npz_path, texts=np.asarray(uniq_texts, dtype=object), vecs=vecs
            )

            E_aligned = vecs[row_to_u].astype(np.float64)
            metrics = evaluate_embedding_matrix(E_aligned, rows, X_113, feat_names)
            metrics["encode_seconds"] = round(elapsed, 1)
            results[model_name] = metrics

            del st, vecs, E_aligned
            gc.collect()
        except Exception as exc:
            print(f"[error] {model_name}: {exc}")
            results[model_name] = {"error": str(exc)}
        finally:
            # Clear HF model weights immediately after each model so VM disk stays free
            shutil.rmtree("/tmp/hf_emb_cache_tmp", ignore_errors=True)

    # 3. Cross-embedding rank agreement (Spearman rho of per-model MMD across the 5 LLM simulators)
    valid_models = [k for k, v in results.items() if "per_model_mmd_vs_human" in v]
    cross_corr = []
    for i in range(len(valid_models)):
        for j in range(i + 1, len(valid_models)):
            m1, m2 = valid_models[i], valid_models[j]
            keys = sorted(results[m1]["per_model_mmd_vs_human"].keys())
            v1 = [results[m1]["per_model_mmd_vs_human"][k] for k in keys]
            v2 = [results[m2]["per_model_mmd_vs_human"][k] for k in keys]
            rho, pv = spearmanr(v1, v2)
            cross_corr.append(
                {
                    "emb_a": m1,
                    "emb_b": m2,
                    "spearman_rho_mmd_5llms": round(float(rho), 4),
                    "p_value": round(float(pv), 4),
                }
            )

    out_dir = Path(
        "/home/shreyaspatel/tau2-bench/src/experiments/user_fidelity/results/ground_up_discovery"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "open_embeddings_audit.json"
    out_json.write_text(
        json.dumps(
            {"models": results, "cross_embedding_mmd_rank_agreement": cross_corr},
            indent=2,
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            "gcloud",
            "storage",
            "cp",
            "-r",
            str(emb_out_dir),
            str(out_json),
            f"{DEFAULT_GCS_PREFIX}/open_embeddings_audit/",
        ],
        check=False,
    )
    shutil.rmtree(work_dir, ignore_errors=True)
    print("OPEN EMBEDDINGS AUDIT COMPLETE ->", out_json)


if __name__ == "__main__":
    main()
