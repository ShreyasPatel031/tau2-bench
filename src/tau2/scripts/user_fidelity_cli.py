"""CLI entrypoint for `tau2 user-fidelity`."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from rich.console import Console


def add_user_fidelity_args(parser: argparse.ArgumentParser) -> None:
    """Register CLI arguments for `tau2 user-fidelity`."""
    parser.add_argument(
        "paths",
        nargs="+",
        help=(
            "Paths or globs to saved tau2 simulation JSON files or run directories "
            "(e.g. data/tau2/results/final/*.json)."
        ),
    )
    parser.add_argument(
        "--embedding-model",
        "-e",
        action="append",
        default=None,
        help=(
            "Embedding model(s) for relative-anchor distributional metrics "
            "(e.g. text-embedding-3-small, gemini/text-embedding-004, "
            "BAAI/bge-small-en-v1.5, local/char-ngram-256, or 'none' to skip). "
            "Repeatable."
        ),
    )
    parser.add_argument(
        "--human-data-dir",
        type=Path,
        default=Path("data/external_human"),
        help="Directory containing optional full external human datasets (default: data/external_human).",
    )
    parser.add_argument(
        "--max-embed-turns",
        type=int,
        default=600,
        help="Maximum delexicalized turn pairs sampled per run/dataset for embedding geometry (default: 600).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for caching computed embeddings.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional JSON file path to save the full user-fidelity report.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic subsampling and 5-fold C2ST (default: 42).",
    )
    parser.set_defaults(func=run_user_fidelity_cli)


def discover_simulation_inputs(raw_paths: Sequence[str]) -> list[Path]:
    """Resolve files, directories, and shell/unexpanded globs into Results paths."""
    resolved: list[Path] = []
    seen: set[Path] = set()

    for raw in raw_paths:
        matches = sorted(glob.glob(raw, recursive=True))
        candidates = [Path(m) for m in matches] if matches else [Path(raw)]
        for p in candidates:
            if not p.exists():
                raise FileNotFoundError(f"Simulation input path does not exist: {p}")
            if p.is_dir():
                if (p / "results.json").exists():
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        resolved.append(p)
                else:
                    sub_json = sorted(p.glob("*.json"))
                    for sj in sub_json:
                        rp = sj.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            resolved.append(sj)
            elif p.suffix == ".json":
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    resolved.append(p)
    if not resolved:
        raise FileNotFoundError(f"No simulation JSON files found in: {raw_paths}")
    return resolved


def _print_fidelity_tables(report: dict[str, Any], console: "Console") -> None:
    from rich import box
    from rich.table import Table

    runs = report["runs"]

    # Table 1: Behavioral Mechanics & USI Alignment
    t1 = Table(
        title="User Simulator Fidelity — Behavioral Panel (D1–D5) & Human Alignment (USI ↑)",
        box=box.SIMPLE_HEAVY,
    )
    t1.add_column("Run / Domain", style="bold cyan", no_wrap=True)
    t1.add_column("User LLM", no_wrap=True)
    t1.add_column("Calls", justify="right")
    t1.add_column("Wds/Turn", justify="right")
    t1.add_column("Lowcase%", justify="right")
    t1.add_column("Polite%", justify="right")
    t1.add_column("Frontload%", justify="right")
    t1.add_column("USI(TAU)↑", justify="right", style="bold green")
    t1.add_column("USI(ABCD)↑", justify="right")
    t1.add_column("USI(RUS)↑", justify="right")
    t1.add_column("Pass^1", justify="right")

    for r in runs:
        m = r["panel"]["metrics"]
        al = r["alignment"]
        p1 = r["panel"].get("pass_1_pct")
        label = f"{r['name'][:30]} ({r['domain']})"
        t1.add_row(
            label,
            str(r.get("user_llm") or "—"),
            str(r["panel"]["num_calls"]),
            f"{m.get('wds_per_turn', 0.0):.1f}",
            f"{m.get('lowercase_start_pct', 0.0):.1f}%",
            f"{m.get('polite_pct', 0.0):.1f}%",
            f"{m.get('frontload_pct', 0.0):.1f}%",
            f"{al['tau_usi']['USI']:.1f}" if "tau_usi" in al else "—",
            f"{al['abcd']['USI']:.1f}" if "abcd" in al else "—",
            f"{al['realusersim']['USI']:.1f}" if "realusersim" in al else "—",
            f"{p1:.1f}%" if p1 is not None else "—",
        )
    console.print()
    console.print(t1)

    # Table 2: Embedding Distributional Geometry (if computed)
    has_emb = any(r.get("embeddings") for r in runs)
    if has_emb:
        t2 = Table(
            title="Relative-Anchor Multi-Embedding Geometry (MMD ↓, Frechet ↓, C2ST → 0.50, P/R ↑)",
            box=box.SIMPLE_HEAVY,
        )
        t2.add_column("Run", style="bold cyan", no_wrap=True)
        t2.add_column("Embedding Model", no_wrap=True)
        t2.add_column("Human Ref", no_wrap=True)
        t2.add_column("RBF-MMD ↓", justify="right")
        t2.add_column("Frechet ↓", justify="right")
        t2.add_column("C2ST AUROC", justify="right")
        t2.add_column("Precision ↑", justify="right")
        t2.add_column("Recall ↑", justify="right")

        for r in runs:
            for emb_name, emb_block in r.get("embeddings", {}).items():
                for ds_name, g in emb_block.get("datasets", {}).items():
                    t2.add_row(
                        r["name"][:28],
                        emb_name,
                        ds_name,
                        f"{g['mmd_rbf']:.4f}",
                        f"{g['frechet_distance']:.4f}",
                        f"{g['c2st_auroc']:.3f}",
                        f"{g['manifold_precision_pct']:.1f}%",
                        f"{g['manifold_recall_pct']:.1f}%",
                    )
        console.print()
        console.print(t2)

    spread = report.get("cross_model_spread")
    if spread and spread.get("sigma_d1_d4_mean"):
        console.print(
            f"\n[bold magenta]D6 Cross-Model Spread (N={spread['num_runs_compared']} runs):[/bold magenta] "
            f"σ_LLM(D1–D4)={spread['sigma_d1_d4_mean']:.3f}, "
            f"σ_LLM(USI)={spread['sigma_usi_pts'] if spread['sigma_usi_pts'] is not None else '—'}, "
            f"σ_LLM(Pass^1)={spread['sigma_pass1_pp'] if spread['sigma_pass1_pp'] is not None else '—'} pp"
        )


def run_user_fidelity_cli(args: argparse.Namespace) -> dict[str, Any]:
    """Execute `tau2 user-fidelity` from parsed CLI arguments."""
    import sys

    from loguru import logger
    from rich.console import Console

    from tau2.metrics.user_fidelity import (
        USER_FIDELITY_VERSION,
        compute_cross_model_spread,
        evaluate_simulation_fidelity,
        load_reference_bundle,
        load_tau2_results_calls,
    )

    logger.configure(handlers=[{"sink": sys.stderr, "level": "WARNING"}])
    console = Console()

    paths = discover_simulation_inputs(args.paths)
    emb_models = args.embedding_model or ["BAAI/bge-small-en-v1.5"]

    ref = load_reference_bundle(
        human_data_dir=args.human_data_dir,
        max_human_turns_embed=args.max_embed_turns,
        seed=args.seed,
    )

    run_reports: list[dict[str, Any]] = []
    for p in paths:
        results, calls = load_tau2_results_calls(p)
        domain = results.info.environment_info.domain_name
        user_llm = results.info.user_info.llm if results.info.user_info else None
        agent_llm = results.info.agent_info.llm if results.info.agent_info else None
        rep = evaluate_simulation_fidelity(
            calls,
            run_name=p.stem if p.is_file() else p.name,
            domain=domain,
            user_llm=user_llm,
            agent_llm=agent_llm,
            reference_bundle=ref,
            embedding_models=emb_models,
            max_sim_turns_embed=args.max_embed_turns,
            cache_dir=args.cache_dir,
            seed=args.seed,
        )
        run_reports.append(rep)

    spread = compute_cross_model_spread(run_reports)
    full_report = {
        "version": USER_FIDELITY_VERSION,
        "human_panels_loaded": sorted(ref["panels"].keys()),
        "live_human_datasets_loaded": sorted(ref["human_calls"].keys()),
        "embedding_models": emb_models,
        "runs": run_reports,
        "cross_model_spread": spread,
    }

    _print_fidelity_tables(full_report, console)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
        )
        console.print(f"\n[green]Saved user-fidelity report to {args.output}[/green]")

    return full_report
