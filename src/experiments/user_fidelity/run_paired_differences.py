"""Step 1 of meaning discovery: analyse paired (same-context) Human-vs-Sim differences.

For every context `c` (one agent turn from ABCD / RealUserSim) we have the real
human reply and one reply from each of 5 simulator LLMs. In each embedding space
we work only with paired differences

    delta[c, m] = E(Agent_c + Sim_m reply) - E(Agent_c + Human reply)

so the context itself (which dominates raw variance) cancels out.

Reports, per embedding model:
  1. context share of raw variance (why unpaired metrics fail)
  2. a cross-validated universal paired direction (held-out effect size,
     sign-flip null)
  3. decomposition of paired-difference variance into universal / context-shared
     / family main effect / residual
  4. cross-family agreement: do different LLM families deviate from the human the
     same way in the same context?
  5. human distance vs between-simulator distance in the same context
  6. gap by context type (dataset, opening vs later turn)
and across embedding models: rank agreement of per-context gap size, plus
exemplars of the contexts with the largest / smallest consensus gap.

Inputs (from gs://.../exhaustive_dataset_v1 and open_embeddings_audit/open_embs):
  counterfactual_turns.jsonl.gz, cf_emb_*.npz

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_paired_differences \
      --data-dir /path/to/paired_data
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from experiments.user_fidelity.run_open_embeddings_audit import _delex_simple
from tau2.metrics.user_fidelity import delexicalize_text

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results/paired_differences"

GEMINI = [
    ("gemini/text-embedding-004", "cf_emb_gemini_text-embedding-004.npz", "std"),
    ("gemini/gemini-embedding-001", "cf_emb_gemini_gemini-embedding-001.npz", "std"),
]
OPEN = [
    ("BAAI/bge-base-en-v1.5", "cf_emb_BAAI_bge-base-en-v1.5.npz", "open"),
    (
        "Snowflake/snowflake-arctic-embed-m-v1.5",
        "cf_emb_Snowflake_snowflake-arctic-embed-m-v1.5.npz",
        "open",
    ),
    ("Qwen/Qwen3-Embedding-0.6B", "cf_emb_Qwen_Qwen3-Embedding-0.6B.npz", "open"),
]


def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n > 1e-12, n, 1.0)


def load(data_dir: Path):
    with gzip.open(data_dir / "counterfactual_turns.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    keys = {
        "std": [
            f"Agent: {delexicalize_text(r['prev_agent_text'])}\n"
            f"User: {delexicalize_text(r['response_text'])}"
            for r in rows
        ],
        "open": [
            f"Agent: {_delex_simple(r['prev_agent_text'])[:400]}\n"
            f"User: {_delex_simple(r['response_text'])[:400]}"
            for r in rows
        ],
    }
    by_ctx: dict[str, dict[str, int]] = {}
    for i, r in enumerate(rows):
        by_ctx.setdefault(r["context_id"], {})[r["model_short"]] = i
    models = sorted({r["model_short"] for r in rows} - {"human"})
    cids = sorted(
        c for c, mp in by_ctx.items() if all(k in mp for k in ["human", *models])
    )

    emb: dict[str, dict[int, np.ndarray]] = {}
    for label, fname, keytype in GEMINI + OPEN:
        p = data_dir / fname
        if not p.exists():
            continue
        # Object array of texts in our own pipeline's cache file.
        z = np.load(p, allow_pickle=True)
        t2i = {str(t): i for i, t in enumerate(z["texts"])}
        vecs = _norm(z["vecs"].astype(np.float64))
        emb[label] = {i: vecs[t2i[k]] for i, k in enumerate(keys[keytype]) if k in t2i}
    return rows, by_ctx, models, cids, emb


def tensor(emb_map, by_ctx, cids, models):
    """Return H (C, D) and S (C, M, D) for contexts fully covered by this model."""
    ok = [c for c in cids if all(by_ctx[c][k] in emb_map for k in ["human", *models])]
    H = np.stack([emb_map[by_ctx[c]["human"]] for c in ok])
    S = np.stack([np.stack([emb_map[by_ctx[c][m]] for m in models]) for c in ok])
    return ok, H, S


def analyse_space(H, S, models, seed=0, n_splits=50, n_perm=300) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    C, M, _ = S.shape
    delta = S - H[:, None, :]  # (C, M, D)

    # 1. Context share of raw variance across all 6 replies.
    allr = np.concatenate([H[:, None, :], S], axis=1)  # (C, 6, D)
    grand = allr.reshape(-1, allr.shape[-1]).mean(0)
    ss_tot = ((allr - grand) ** 2).sum()
    ss_ctx = (allr.shape[1] * ((allr.mean(1) - grand) ** 2).sum()) / ss_tot

    # 2. Cross-validated universal paired direction.
    dctx = delta.mean(1)  # per-context mean over families (C, D)

    def heldout_dz(d_ctx: np.ndarray) -> tuple[float, float]:
        dzs, pos = [], []
        for _ in range(n_splits):
            perm = rng.permutation(C)
            a, b = perm[: C // 2], perm[C // 2 :]
            mu = d_ctx[a].mean(0)
            mu /= np.linalg.norm(mu) + 1e-12
            proj = d_ctx[b] @ mu
            dzs.append(proj.mean() / (proj.std(ddof=1) + 1e-12))
            pos.append((proj > 0).mean())
        return float(np.mean(dzs)), float(np.mean(pos))

    dz, pos = heldout_dz(dctx)
    null = []
    for _ in range(n_perm // 10):
        signs = rng.choice([-1.0, 1.0], size=(C, 1))
        null.append(heldout_dz(dctx * signs)[0])
    per_model_dz = {}
    for j, m in enumerate(models):
        per_model_dz[m] = round(heldout_dz(delta[:, j])[0], 3)

    # 3. Decomposition of paired-difference variance.
    mu_all = delta.reshape(-1, delta.shape[-1]).mean(0)
    ctx_eff = delta.mean(1) - mu_all  # (C, D)
    fam_eff = delta.mean(0) - mu_all  # (M, D)
    resid = delta - mu_all - ctx_eff[:, None, :] - fam_eff[None, :, :]
    ss = {
        "universal": C * M * (mu_all**2).sum(),
        "context_shared": M * (ctx_eff**2).sum(),
        "family_main_effect": C * (fam_eff**2).sum(),
        "context_x_family_residual": (resid**2).sum(),
    }
    tot = sum(ss.values())
    decomposition = {k: round(100 * v / tot, 2) for k, v in ss.items()}

    # 4. Cross-family agreement on the same context vs mismatched contexts.
    dn = _norm(delta)
    same, shuffled = [], []
    pair_agree = {}
    for i in range(M):
        for j in range(i + 1, M):
            s_same = (dn[:, i] * dn[:, j]).sum(-1)
            s_shuf = (dn[:, i] * dn[rng.permutation(C), j]).sum(-1)
            same.append(s_same.mean())
            shuffled.append(s_shuf.mean())
            pair_agree[f"{models[i]}|{models[j]}"] = round(float(s_same.mean()), 3)

    # 5. Human distance vs between-simulator distance (same context).
    d_h = np.linalg.norm(delta, axis=-1)  # (C, M)
    d_ss = np.mean(
        [
            np.linalg.norm(S[:, i] - S[:, j], axis=-1)
            for i in range(M)
            for j in range(i + 1, M)
        ],
        axis=0,
    )  # (C,)
    ratio = d_h.mean(1) / (d_ss + 1e-12)

    return {
        "num_contexts": C,
        "raw_variance_explained_by_context_pct": round(100 * ss_ctx, 1),
        "universal_paired_direction": {
            "heldout_dz": round(dz, 3),
            "heldout_frac_contexts_positive": round(pos, 3),
            "signflip_null_dz_p99": round(float(np.percentile(np.abs(null), 99)), 3),
            "per_family_heldout_dz": per_model_dz,
        },
        "paired_variance_decomposition_pct": decomposition,
        "cross_family_agreement": {
            "mean_cos_same_context": round(float(np.mean(same)), 3),
            "mean_cos_shuffled_context": round(float(np.mean(shuffled)), 3),
            "pairwise_same_context": pair_agree,
        },
        "human_vs_between_sim_distance": {
            "median_ratio": round(float(np.median(ratio)), 3),
            "pct_contexts_human_farther_than_sims": round(
                float(100 * (ratio > 1).mean()), 1
            ),
            "per_family_mean_distance_to_human": {
                m: round(float(d_h[:, j].mean()), 4) for j, m in enumerate(models)
            },
            "mean_between_sim_distance": round(float(d_ss.mean()), 4),
        },
        "_per_context_gap": d_h.mean(1) / np.median(d_h.mean(1)),
        "_ratio": ratio,
    }


def by_context_type(rows, by_ctx, ok, gap) -> dict[str, Any]:
    out: dict[str, list[float]] = {}
    for c, g in zip(ok, gap):
        r = rows[by_ctx[c]["human"]]
        turn = int(r.get("turn_index") or 0)
        for key in (
            f"dataset={r['source_dataset']}",
            "turn=opening" if turn <= 1 else "turn=later",
        ):
            out.setdefault(key, []).append(float(g))
    return {
        k: {"n": len(v), "mean_gap_rel_median": round(float(np.mean(v)), 3)}
        for k, v in sorted(out.items())
    }


def exemplars(rows, by_ctx, models, ctx_ids, k=12) -> list[dict]:
    out = []
    for c in ctx_ids[:k]:
        h = rows[by_ctx[c]["human"]]
        out.append(
            {
                "context_id": c,
                "agent": h["prev_agent_text"][:300],
                "human": h["cleaned_text"][:300],
                "sims": {m: rows[by_ctx[c][m]]["cleaned_text"][:300] for m in models},
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    args = ap.parse_args()

    rows, by_ctx, models, cids, emb = load(args.data_dir)
    report: dict[str, Any] = {"families": models, "spaces": {}, "tiers": {}}
    per_ctx_gap: dict[str, dict[str, float]] = {}
    for label, emap in emb.items():
        ok, H, S = tensor(emap, by_ctx, cids, models)
        res = analyse_space(H, S, models)
        gap = res.pop("_per_context_gap")
        res.pop("_ratio")
        res["gap_by_context_type"] = by_context_type(rows, by_ctx, ok, gap)
        report["spaces"][label] = res
        per_ctx_gap[label] = dict(zip(ok, gap.tolist()))
        print(f"[space] {label}: {res['num_contexts']} contexts", flush=True)

    # Cross-embedder agreement on which contexts have the largest paired gap.
    labels = list(per_ctx_gap)
    common = sorted(set.intersection(*(set(v) for v in per_ctx_gap.values())))
    rho = {}
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a = [per_ctx_gap[labels[i]][c] for c in common]
            b = [per_ctx_gap[labels[j]][c] for c in common]
            rho[f"{labels[i]}|{labels[j]}"] = round(float(spearmanr(a, b)[0]), 3)
    ranks = np.mean(
        [
            np.argsort(np.argsort([per_ctx_gap[lab][c] for c in common]))
            for lab in labels
        ],
        axis=0,
    )
    order = [common[i] for i in np.argsort(-ranks)]
    report["cross_embedder"] = {
        "num_common_contexts": len(common),
        "spearman_per_context_gap": rho,
        "mean_spearman": round(float(np.mean(list(rho.values()))), 3),
        "largest_consensus_gap_exemplars": exemplars(rows, by_ctx, models, order),
        "smallest_consensus_gap_exemplars": exemplars(
            rows, by_ctx, models, order[::-1]
        ),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "paired_differences_results.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
