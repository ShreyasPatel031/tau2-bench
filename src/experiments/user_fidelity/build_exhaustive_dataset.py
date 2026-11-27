"""Build the Exhaustive Paired Human-vs-Sim Dataset (Option A + Option B).

Generates and packages:
  1. Unified Trajectory Bank (~22.5K full conversations: ABCD + RealUserSim +
     official tau2 final/*.json + Day 1 live sweep + Option B full rollouts).
  2. Option A: 1,000 context-matched next-turn counterfactuals (600 ABCD +
     400 RealUserSim) across 5 models spanning 3 families:
       - vbridge/gemini-2.5-flash
       - vbridge/gemini-2.5-pro
       - vbridge/claude-haiku-4-5@20251001
       - vbridge/claude-sonnet-4-5@20250929
       - vbridge/openai/gpt-oss-120b-maas
  3. Option B: 200 full multi-turn rollouts (100 ABCD + 100 RealUserSim) x 5
     user simulator models against fixed `vbridge/gemini-2.5-flash` assistant.
  4. Exhaustive 112-feature matrix + delexicalized multi-embedding cache
     (`gemini/text-embedding-004`, `gemini/gemini-embedding-001`, `local/char-ngram-256`).
  5. Syncs compressed artifacts to GCS and removes bulky `/tmp` scratch.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import random
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

import litellm
import numpy as np

from experiments.user_fidelity.exhaustive_features import extract_110plus_features
from experiments.user_fidelity.vertex_llm_bridge import register_vertex_bridge
from tau2.data_model.persona import PersonaConfig
from tau2.metrics.user_fidelity import (
    EmbeddingProvider,
    delexicalize_text,
    load_abcd_calls,
    load_realusersim_calls,
    load_tau2_results_calls,
    strip_control_tokens,
)
from tau2.user.guidelines import simulation_guidelines
from tau2.user.user_simulator import build_user_system_prompt
from tau2.user.user_simulator_base import OUT_OF_SCOPE, STOP, TRANSFER

DEFAULT_GCS_PREFIX = "gs://usersim-trace-store-347838016394/tau2_calibrated_user"

MODELS_5: list[dict[str, Any]] = [
    {
        "id": "vbridge/gemini-2.5-flash",
        "short": "gemini-2.5-flash",
        "family": "gemini",
        "max_tokens": 512,
        "in_per_m": 0.30,
        "out_per_m": 2.50,
    },
    {
        "id": "vbridge/gemini-2.5-pro",
        "short": "gemini-2.5-pro",
        "family": "gemini",
        "max_tokens": 1024,
        "in_per_m": 1.25,
        "out_per_m": 10.00,
    },
    {
        "id": "vbridge/claude-haiku-4-5@20251001",
        "short": "claude-haiku-4-5",
        "family": "claude",
        "max_tokens": 512,
        "in_per_m": 1.00,
        "out_per_m": 5.00,
    },
    {
        "id": "vbridge/claude-sonnet-4-5@20250929",
        "short": "claude-sonnet-4-5",
        "family": "claude",
        "max_tokens": 512,
        "in_per_m": 3.00,
        "out_per_m": 15.00,
    },
    {
        "id": "vbridge/openai/gpt-oss-120b-maas",
        "short": "gpt-oss-120b",
        "family": "openai_oss",
        "max_tokens": 1024,
        "in_per_m": 0.09,
        "out_per_m": 0.36,
    },
]

ASSISTANT_MODEL = "vbridge/gemini-2.5-flash"

_USER_GUIDELINES_TEXT = simulation_guidelines(
    PersonaConfig(), mode="text", use_tools=False
)


def _format_abcd_scenario(scenario: dict[str, Any]) -> str:
    personal = scenario.get("personal") or {}
    order = scenario.get("order") or {}
    product = scenario.get("product") or {}
    flow = scenario.get("flow", "customer_support")
    subflow = scenario.get("subflow", "general")
    parts = [
        f"Support Reason / Flow: {flow} -> {subflow}",
        f"Personal Info: {json.dumps(personal, ensure_ascii=False)}",
    ]
    if order:
        parts.append(f"Order Info: {json.dumps(order, ensure_ascii=False)}")
    if product and (product.get("names") or product.get("amounts")):
        parts.append(f"Product Info: {json.dumps(product, ensure_ascii=False)}")
    return "\n".join(parts)


def _format_rus_scenario(row: dict[str, Any]) -> str:
    parts = [
        f"Domain: {row.get('domain', 'general')} | Task Type: {row.get('task_type', 'general')}",
        f"User Goal: {row.get('user_goal') or row.get('problem_desc') or row.get('task_description', '')}",
    ]
    if row.get("solution_conditions"):
        parts.append(f"Success Criteria:\n{row['solution_conditions']}")
    return "\n".join(parts)


def _build_user_sys_prompt(instructions: str) -> str:
    return build_user_system_prompt(
        instructions,
        persona_config=PersonaConfig(),
        mode="text",
        guidelines=_USER_GUIDELINES_TEXT,
    )


def _merge_abcd_turns(original: list[list[str]]) -> list[dict[str, str]]:
    """Merge consecutive same-speaker chat messages into alternating dialogue turns."""
    turns: list[dict[str, str]] = []
    for speaker, text in original:
        txt = (text or "").strip()
        if not txt or speaker == "action":
            continue
        role = "user" if speaker == "customer" else "agent"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] = f"{turns[-1]['content']} {txt}".strip()
        else:
            turns.append({"role": role, "content": txt})
    return turns


def _prefix_to_sim_messages(
    sys_prompt: str, prefix_turns: list[dict[str, str]]
) -> list[dict[str, str]]:
    """Convert `(agent/user)` prefix into LLM messages for the user simulator."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for t in prefix_turns:
        role = "assistant" if t["role"] == "user" else "user"
        content = t["content"] or "..."
        if msgs[-1]["role"] == role:
            msgs[-1]["content"] = f"{msgs[-1]['content']}\n{content}"
        else:
            msgs.append({"role": role, "content": content})
    # Simulator always responds to an assistant/agent message (role="user" in flipped view)
    if msgs[-1]["role"] != "user":
        msgs.append({"role": "user", "content": "Hello, how can I help you today?"})
    return msgs


def _call_llm(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.7,
    retries: int = 4,
) -> tuple[str, int, int]:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = litellm.completion(
                model=model_id,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            if not content and attempt < retries - 1:
                time.sleep(0.5)
                continue
            return content, p_tok, c_tok
        except Exception as exc:
            last_exc = exc
            time.sleep(min(8.0, 1.0 * (2**attempt)))
    raise RuntimeError(f"Failed {model_id} after {retries} attempts: {last_exc}")


def _sample_counterfactual_contexts(
    abcd_path: Path,
    rus_dir: Path,
    n_abcd: int = 600,
    n_rus: int = 400,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    contexts: list[dict[str, Any]] = []

    # 1. ABCD (dev + test splits; keep train untouched)
    with open(abcd_path, "r", encoding="utf-8") as f:
        abcd = json.load(f)
    abcd_pool: list[dict[str, Any]] = []
    for split_name in ("test", "dev"):
        for convo in abcd.get(split_name, []):
            turns = _merge_abcd_turns(convo.get("original", []))
            scenario = convo.get("scenario") or {}
            instr = _format_abcd_scenario(scenario)
            for idx, t in enumerate(turns):
                if t["role"] != "user":
                    continue
                if idx == 0:
                    continue  # prefer turns with at least 1 agent turn before them
                prefix = turns[:idx]
                prev_agent = next(
                    (p["content"] for p in reversed(prefix) if p["role"] == "agent"), ""
                )
                if not prev_agent:
                    continue
                abcd_pool.append(
                    {
                        "context_id": f"abcd_{convo['convo_id']}_t{idx}",
                        "source_dataset": "abcd",
                        "split": split_name,
                        "domain": str(scenario.get("flow", "retail_support")),
                        "subflow": str(scenario.get("subflow", "general")),
                        "turn_index": idx,
                        "instructions": instr,
                        "prefix_turns": prefix,
                        "prev_agent_text": prev_agent,
                        "human_turn_text": t["content"],
                    }
                )
    rng.shuffle(abcd_pool)
    # Stratify by flow so rare flows are represented
    by_flow: dict[str, list[dict[str, Any]]] = {}
    for item in abcd_pool:
        by_flow.setdefault(item["domain"], []).append(item)
    picked_abcd: list[dict[str, Any]] = []
    flows = sorted(by_flow.keys())
    pos = {fl: 0 for fl in flows}
    while len(picked_abcd) < n_abcd and any(pos[fl] < len(by_flow[fl]) for fl in flows):
        for fl in flows:
            if pos[fl] < len(by_flow[fl]) and len(picked_abcd) < n_abcd:
                picked_abcd.append(by_flow[fl][pos[fl]])
                pos[fl] += 1
    contexts.extend(picked_abcd)

    # 2. RealUserSim (all 6 domains)
    rus_by_domain: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(rus_dir.glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_msgs = row.get("original_messages") or []
                turns = [
                    {
                        "role": ("user" if m.get("role") == "user" else "agent"),
                        "content": (m.get("content") or "").strip(),
                    }
                    for m in raw_msgs
                    if (m.get("content") or "").strip()
                ]
                instr = _format_rus_scenario(row)
                dom = str(row.get("domain") or p.stem)
                for idx, t in enumerate(turns):
                    if t["role"] != "user" or idx == 0:
                        continue
                    prefix = turns[:idx]
                    # Cap ultra-long WildChat prefixes to last 8 turns for prompt hygiene
                    if len(prefix) > 8:
                        prefix = prefix[-8:]
                    prev_agent = next(
                        (
                            p2["content"]
                            for p2 in reversed(prefix)
                            if p2["role"] == "agent"
                        ),
                        "",
                    )
                    if not prev_agent:
                        continue
                    # Skip mega-prompt > 3500 chars to keep costs bounded
                    if sum(len(x["content"]) for x in prefix) > 3500:
                        continue
                    rus_by_domain.setdefault(dom, []).append(
                        {
                            "context_id": f"rus_{p.stem}_{row.get('test_id')}_t{idx}",
                            "source_dataset": "realusersim",
                            "split": "test",
                            "domain": dom,
                            "subflow": str(row.get("task_type", "general")),
                            "turn_index": idx,
                            "instructions": instr,
                            "prefix_turns": prefix,
                            "prev_agent_text": prev_agent,
                            "human_turn_text": t["content"],
                        }
                    )
    for dom in rus_by_domain:
        rng.shuffle(rus_by_domain[dom])
    picked_rus: list[dict[str, Any]] = []
    doms = sorted(rus_by_domain.keys())
    rpos = {dm: 0 for dm in doms}
    while len(picked_rus) < n_rus and any(
        rpos[dm] < len(rus_by_domain[dm]) for dm in doms
    ):
        for dm in doms:
            if rpos[dm] < len(rus_by_domain[dm]) and len(picked_rus) < n_rus:
                picked_rus.append(rus_by_domain[dm][rpos[dm]])
                rpos[dm] += 1
    contexts.extend(picked_rus)
    return contexts


def _sample_rollout_scenarios(
    abcd_path: Path,
    rus_dir: Path,
    n_abcd: int = 100,
    n_rus: int = 100,
    seed: int = 123,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    scenarios: list[dict[str, Any]] = []

    with open(abcd_path, "r", encoding="utf-8") as f:
        abcd = json.load(f)
    test_convos = list(abcd.get("test", []))
    rng.shuffle(test_convos)
    for convo in test_convos[:n_abcd]:
        sc = convo.get("scenario") or {}
        scenarios.append(
            {
                "scenario_id": f"rollout_abcd_{convo['convo_id']}",
                "source_dataset": "abcd",
                "domain": str(sc.get("flow", "retail_support")),
                "instructions": _format_abcd_scenario(sc),
                "assistant_system_prompt": (
                    "You are a helpful retail customer service representative. "
                    "Assist the customer concisely and professionally with their request. "
                    f"Topic area: {sc.get('flow', 'support')} / {sc.get('subflow', 'general')}. "
                    "Ask for verification details (name, email, order ID, etc.) when needed."
                ),
            }
        )

    rus_by_dom: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(rus_dir.glob("*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                dom = str(row.get("domain") or p.stem)
                rus_by_dom.setdefault(dom, []).append((p.stem, row))
    for dom in rus_by_dom:
        rng.shuffle(rus_by_dom[dom])
    doms = sorted(rus_by_dom.keys())
    dpos = {dm: 0 for dm in doms}
    picked = 0
    while picked < n_rus and any(dpos[dm] < len(rus_by_dom[dm]) for dm in doms):
        for dm in doms:
            if dpos[dm] < len(rus_by_dom[dm]) and picked < n_rus:
                stem, row = rus_by_dom[dm][dpos[dm]]
                dpos[dm] += 1
                picked += 1
                scenarios.append(
                    {
                        "scenario_id": f"rollout_rus_{stem}_{row.get('test_id')}",
                        "source_dataset": "realusersim",
                        "domain": dm,
                        "instructions": _format_rus_scenario(row),
                        "assistant_system_prompt": (
                            f"You are a knowledgeable, helpful AI assistant helping a user in {dm}. "
                            "Answer clearly and ask clarifying questions if the user's request is underspecified."
                        ),
                    }
                )
    return scenarios


def run_option_a_counterfactuals(
    contexts: list[dict[str, Any]],
    out_jsonl: Path,
    *,
    max_workers: int = 12,
) -> dict[str, Any]:
    """Generate 5-model counterfactual continuations with resume support."""
    done_keys: set[str] = set()
    if out_jsonl.exists():
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_keys.add(f"{rec['context_id']}::{rec['model_short']}")

    write_lock = threading.Lock()
    cost_stats: dict[str, dict[str, Any]] = {
        m["short"]: {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "errors": 0,
        }
        for m in MODELS_5
    }

    # Write human reference records if not already present
    with open(out_jsonl, "a", encoding="utf-8") as f_out:
        for ctx in contexts:
            h_key = f"{ctx['context_id']}::human"
            if h_key not in done_keys:
                rec = {
                    "context_id": ctx["context_id"],
                    "source_dataset": ctx["source_dataset"],
                    "domain": ctx["domain"],
                    "subflow": ctx["subflow"],
                    "turn_index": ctx["turn_index"],
                    "model_short": "human",
                    "model_family": "human",
                    "prev_agent_text": ctx["prev_agent_text"],
                    "response_text": ctx["human_turn_text"],
                    "cleaned_text": strip_control_tokens(ctx["human_turn_text"]),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                }
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_keys.add(h_key)

    jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for ctx in contexts:
        for m in MODELS_5:
            if f"{ctx['context_id']}::{m['short']}" not in done_keys:
                jobs.append((ctx, m))

    print(
        f"[Option A] Pending LLM counterfactual calls: {len(jobs)} (already done keys: {len(done_keys)})"
    )

    def _run_one(ctx: dict[str, Any], m: dict[str, Any]) -> None:
        sys_prompt = _build_user_sys_prompt(ctx["instructions"])
        msgs = _prefix_to_sim_messages(sys_prompt, ctx["prefix_turns"])
        try:
            text, p_tok, c_tok = _call_llm(
                m["id"], msgs, max_tokens=m["max_tokens"], temperature=0.7
            )
            cost = (p_tok * m["in_per_m"] + c_tok * m["out_per_m"]) / 1_000_000.0
            rec = {
                "context_id": ctx["context_id"],
                "source_dataset": ctx["source_dataset"],
                "domain": ctx["domain"],
                "subflow": ctx["subflow"],
                "turn_index": ctx["turn_index"],
                "model_short": m["short"],
                "model_family": m["family"],
                "prev_agent_text": ctx["prev_agent_text"],
                "response_text": text,
                "cleaned_text": strip_control_tokens(text),
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "cost_usd": round(cost, 6),
            }
            with write_lock:
                with open(out_jsonl, "a", encoding="utf-8") as f_out:
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                st = cost_stats[m["short"]]
                st["calls"] += 1
                st["prompt_tokens"] += p_tok
                st["completion_tokens"] += c_tok
                st["cost_usd"] += cost
        except Exception as exc:
            with write_lock:
                cost_stats[m["short"]]["errors"] += 1
            print(f"[Option A warn] {ctx['context_id']} / {m['short']}: {exc}")

    t0 = time.time()
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, ctx, m) for ctx, m in jobs]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            completed += 1
            if completed % 500 == 0 or completed == len(jobs):
                tot_cost = sum(v["cost_usd"] for v in cost_stats.values())
                print(
                    f"[Option A] {completed}/{len(jobs)} done in {time.time() - t0:.1f}s | est session cost=${tot_cost:.3f}"
                )

    return cost_stats


def run_option_b_rollouts(
    scenarios: list[dict[str, Any]],
    out_jsonl: Path,
    *,
    max_turns: int = 12,
    max_workers: int = 10,
) -> dict[str, Any]:
    """Run 200 x 5 full multi-turn rollouts against fixed Gemini 2.5 Flash assistant."""
    done_keys: set[str] = set()
    if out_jsonl.exists():
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_keys.add(f"{rec['scenario_id']}::{rec['user_model']}")

    write_lock = threading.Lock()
    cost_stats: dict[str, dict[str, Any]] = {
        m["short"]: {"rollouts": 0, "user_turns": 0, "cost_usd": 0.0, "errors": 0}
        for m in MODELS_5
    }

    jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sc in scenarios:
        for m in MODELS_5:
            if f"{sc['scenario_id']}::{m['short']}" not in done_keys:
                jobs.append((sc, m))

    print(
        f"[Option B] Pending full rollouts: {len(jobs)} (already done: {len(done_keys)})"
    )

    def _run_rollout(sc: dict[str, Any], m: dict[str, Any]) -> None:
        u_sys = _build_user_sys_prompt(sc["instructions"])
        a_sys = sc["assistant_system_prompt"]
        u_msgs: list[dict[str, str]] = [
            {"role": "system", "content": u_sys},
            {"role": "user", "content": "Hello! How can I help you today?"},
        ]
        a_msgs: list[dict[str, str]] = [
            {"role": "system", "content": a_sys},
            {"role": "assistant", "content": "Hello! How can I help you today?"},
        ]
        turns: list[dict[str, Any]] = [
            {"role": "agent", "content": "Hello! How can I help you today?"}
        ]
        total_cost = 0.0
        term_reason = "max_turns"
        u_turn_count = 0

        try:
            for _ in range(max_turns):
                u_txt, u_p, u_c = _call_llm(
                    m["id"], u_msgs, max_tokens=m["max_tokens"], temperature=0.7
                )
                total_cost += (u_p * m["in_per_m"] + u_c * m["out_per_m"]) / 1_000_000.0
                u_turn_count += 1
                turns.append({"role": "user", "content": u_txt})

                if STOP in u_txt or TRANSFER in u_txt or OUT_OF_SCOPE in u_txt:
                    term_reason = (
                        "transfer"
                        if TRANSFER in u_txt
                        else ("out_of_scope" if OUT_OF_SCOPE in u_txt else "stop")
                    )
                    break

                u_msgs.append({"role": "assistant", "content": u_txt})
                a_msgs.append(
                    {"role": "user", "content": strip_control_tokens(u_txt) or "..."}
                )

                a_txt, a_p, a_c = _call_llm(
                    ASSISTANT_MODEL, a_msgs, max_tokens=512, temperature=0.0
                )
                total_cost += (a_p * 0.30 + a_c * 2.50) / 1_000_000.0
                turns.append({"role": "agent", "content": a_txt})
                a_msgs.append({"role": "assistant", "content": a_txt})
                u_msgs.append({"role": "user", "content": a_txt})

            rec = {
                "scenario_id": sc["scenario_id"],
                "source_dataset": sc["source_dataset"],
                "domain": sc["domain"],
                "user_model": m["short"],
                "user_family": m["family"],
                "agent_model": "gemini-2.5-flash",
                "termination_reason": term_reason,
                "num_user_turns": u_turn_count,
                "cost_usd": round(total_cost, 6),
                "turns": turns,
            }
            with write_lock:
                with open(out_jsonl, "a", encoding="utf-8") as f_out:
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                st = cost_stats[m["short"]]
                st["rollouts"] += 1
                st["user_turns"] += u_turn_count
                st["cost_usd"] += total_cost
        except Exception as exc:
            with write_lock:
                cost_stats[m["short"]]["errors"] += 1
            print(f"[Option B warn] {sc['scenario_id']} / {m['short']}: {exc}")

    t0 = time.time()
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_rollout, sc, m) for sc, m in jobs]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            completed += 1
            if completed % 100 == 0 or completed == len(jobs):
                tot_cost = sum(v["cost_usd"] for v in cost_stats.values())
                print(
                    f"[Option B] {completed}/{len(jobs)} rollouts done in {time.time() - t0:.1f}s | est session cost=${tot_cost:.3f}"
                )
    return cost_stats


def build_unified_trajectory_bank(
    repo_root: Path,
    rollouts_jsonl: Path,
    out_gz: Path,
    live_sims_tmp: Path,
) -> dict[str, int]:
    """Package all ABCD + RealUserSim + tau2 final + live sweep + Option B rollouts."""
    counts: dict[str, int] = {}
    abcd_path = repo_root / "data/external_human/abcd/abcd_v1.1.json"
    rus_dir = repo_root / "data/external_human/realusersim/evaluation/test_sets"

    with gzip.open(out_gz, "wt", encoding="utf-8") as gz:
        # 1. ABCD (train/dev/test)
        for sp in ("train", "dev", "test"):
            calls = load_abcd_calls(abcd_path, split=sp)
            counts[f"abcd_{sp}"] = len(calls)
            for c in calls:
                gz.write(
                    json.dumps(
                        {
                            "call_id": c.call_id,
                            "dataset": f"abcd_{sp}",
                            "source_type": "human",
                            "domain": c.domain,
                            "user_llm": "human",
                            "agent_llm": "human_agent",
                            "reward": c.reward,
                            "turns": [
                                {"role": t.role, "text": t.text}
                                for t in c.turns
                                if t.text
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        # 2. RealUserSim
        rus_calls = load_realusersim_calls(rus_dir)
        counts["realusersim_test"] = len(rus_calls)
        for c in rus_calls:
            gz.write(
                json.dumps(
                    {
                        "call_id": c.call_id,
                        "dataset": "realusersim_test",
                        "source_type": "human",
                        "domain": c.domain,
                        "user_llm": "human",
                        "agent_llm": "wildchat_llm",
                        "reward": c.reward,
                        "turns": [
                            {"role": t.role, "text": t.text} for t in c.turns if t.text
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        # 3. Official tau2 final/*.json
        tau2_cnt = 0
        for p in sorted((repo_root / "data/tau2/results/final").glob("*.json")):
            _, calls = load_tau2_results_calls(p)
            tau2_cnt += len(calls)
            for c in calls:
                gz.write(
                    json.dumps(
                        {
                            "call_id": c.call_id,
                            "dataset": c.dataset,
                            "source_type": "sim_tau2_final",
                            "domain": c.domain,
                            "task_id": c.task_id,
                            "user_llm": c.user_llm,
                            "agent_llm": c.agent_llm,
                            "reward": c.reward,
                            "turns": [
                                {"role": t.role, "text": t.text}
                                for t in c.turns
                                if t.text
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        counts["tau2_final"] = tau2_cnt

        # 4. Day 1 live sims (synced from GCS if available)
        live_cnt = 0
        if live_sims_tmp.exists():
            for p in sorted(live_sims_tmp.iterdir()):
                if not p.is_dir() and p.suffix != ".json":
                    continue
                try:
                    _, calls = load_tau2_results_calls(p)
                    live_cnt += len(calls)
                    for c in calls:
                        gz.write(
                            json.dumps(
                                {
                                    "call_id": c.call_id,
                                    "dataset": p.name,
                                    "source_type": "sim_tau2_day1",
                                    "domain": c.domain,
                                    "task_id": c.task_id,
                                    "user_llm": c.user_llm,
                                    "agent_llm": c.agent_llm,
                                    "reward": c.reward,
                                    "turns": [
                                        {"role": t.role, "text": t.text}
                                        for t in c.turns
                                        if t.text
                                    ],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                except Exception:
                    pass
        counts["tau2_day1_live"] = live_cnt

        # 5. Option B full rollouts
        rb_cnt = 0
        if rollouts_jsonl.exists():
            with open(rollouts_jsonl, "r", encoding="utf-8") as rf:
                for line in rf:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    rb_cnt += 1
                    gz.write(
                        json.dumps(
                            {
                                "call_id": f"{r['scenario_id']}::{r['user_model']}",
                                "dataset": f"rollout_{r['source_dataset']}",
                                "source_type": "sim_option_b_rollout",
                                "domain": r["domain"],
                                "user_llm": r["user_model"],
                                "agent_llm": r["agent_model"],
                                "termination_reason": r["termination_reason"],
                                "turns": r["turns"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        counts["option_b_rollouts"] = rb_cnt

    return counts


def build_features_and_embeddings(
    cf_jsonl: Path,
    rollouts_jsonl: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Compute 112 candidate features + multi-embeddings on counterfactuals & rollouts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cf_rows: list[dict[str, Any]] = []
    with open(cf_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cf_rows.append(json.loads(line))

    # Load prefix turn counts for turn-dynamic features
    feat_names: Optional[list[str]] = None
    cf_matrix: list[list[float]] = []
    cf_meta: list[dict[str, Any]] = []
    cf_pair_texts: list[str] = []

    for row in cf_rows:
        feats = extract_110plus_features(
            row["response_text"],
            prev_agent_text=row["prev_agent_text"],
            turn_index=int(row["turn_index"]),
        )
        if feat_names is None:
            feat_names = sorted(feats.keys())
        cf_matrix.append([feats[k] for k in feat_names])
        cf_meta.append(
            {
                "context_id": row["context_id"],
                "source_dataset": row["source_dataset"],
                "domain": row["domain"],
                "model_short": row["model_short"],
                "model_family": row["model_family"],
                "turn_index": row["turn_index"],
            }
        )
        pa = delexicalize_text(row["prev_agent_text"])
        pu = delexicalize_text(row["response_text"])
        cf_pair_texts.append(f"Agent: {pa}\nUser: {pu}")

    np.savez_compressed(
        out_dir / "counterfactual_features_112.npz",
        X=np.asarray(cf_matrix, dtype=np.float32),
        feature_names=np.asarray(feat_names or []),
    )
    with gzip.open(
        out_dir / "counterfactual_meta.jsonl.gz", "wt", encoding="utf-8"
    ) as gz:
        for m in cf_meta:
            gz.write(json.dumps(m) + "\n")

    # Also extract 112 features on Option B rollout user turns
    rb_matrix: list[list[float]] = []
    rb_meta: list[dict[str, Any]] = []
    with open(rollouts_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            turns = r["turns"]
            for idx, t in enumerate(turns):
                if t["role"] != "user":
                    continue
                prev_a = next(
                    (
                        p["content"]
                        for p in reversed(turns[:idx])
                        if p["role"] == "agent"
                    ),
                    "",
                )
                feats = extract_110plus_features(
                    t["content"],
                    prev_agent_text=prev_a,
                    prefix_turns=turns[:idx],
                    turn_index=idx,
                )
                if feat_names is None:
                    feat_names = sorted(feats.keys())
                rb_matrix.append([feats[k] for k in feat_names])
                rb_meta.append(
                    {
                        "scenario_id": r["scenario_id"],
                        "source_dataset": r["source_dataset"],
                        "domain": r["domain"],
                        "user_model": r["user_model"],
                        "user_family": r["user_family"],
                        "turn_index": idx,
                    }
                )
    np.savez_compressed(
        out_dir / "rollout_user_features_112.npz",
        X=np.asarray(rb_matrix, dtype=np.float32),
        feature_names=np.asarray(feat_names or []),
    )
    with gzip.open(
        out_dir / "rollout_user_meta.jsonl.gz", "wt", encoding="utf-8"
    ) as gz:
        for m in rb_meta:
            gz.write(json.dumps(m) + "\n")

    # Embed unique counterfactual pairs across 3 embedding families
    uniq_texts = list(dict.fromkeys(cf_pair_texts))
    emb_models = [
        "gemini/text-embedding-004",
        "gemini/gemini-embedding-001",
        "local/char-ngram-256",
    ]
    emb_summary: dict[str, Any] = {}
    for em in emb_models:
        safe_em = em.replace("/", "_")
        prov = EmbeddingProvider(em)
        vecs = prov.embed(uniq_texts)
        np.savez_compressed(
            out_dir / f"cf_emb_{safe_em}.npz",
            texts=np.asarray(uniq_texts, dtype=object),
            vecs=vecs.astype(np.float32),
        )
        emb_summary[em] = {"num_unique": len(uniq_texts), "dim": int(vecs.shape[1])}

    return {
        "num_features": len(feat_names or []),
        "num_counterfactual_rows": len(cf_matrix),
        "num_rollout_user_turns": len(rb_matrix),
        "embeddings": emb_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Exhaustive Human-vs-Sim Dataset (Option A + B)"
    )
    parser.add_argument("--n-abcd-cf", type=int, default=600)
    parser.add_argument("--n-rus-cf", type=int, default=400)
    parser.add_argument("--n-abcd-rollout", type=int, default=100)
    parser.add_argument("--n-rus-rollout", type=int, default=100)
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument("--skip-gcs", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("LOGURU_LEVEL", "WARNING")
    register_vertex_bridge()

    repo_root = Path("/home/shreyaspatel/tau2-bench")
    abcd_path = repo_root / "data/external_human/abcd/abcd_v1.1.json"
    rus_dir = repo_root / "data/external_human/realusersim/evaluation/test_sets"

    work_dir = Path("/tmp/tau2_exhaustive_dataset_v1")
    work_dir.mkdir(parents=True, exist_ok=True)
    local_manifest_dir = (
        repo_root / "src/experiments/user_fidelity/results/exhaustive_dataset_v1"
    )
    local_manifest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Option A counterfactuals
    contexts = _sample_counterfactual_contexts(
        abcd_path, rus_dir, n_abcd=args.n_abcd_cf, n_rus=args.n_rus_cf
    )
    cf_jsonl = work_dir / "counterfactual_turns.jsonl"
    cf_costs = run_option_a_counterfactuals(
        contexts, cf_jsonl, max_workers=args.max_workers
    )

    # 2. Option B full rollouts
    scenarios = _sample_rollout_scenarios(
        abcd_path, rus_dir, n_abcd=args.n_abcd_rollout, n_rus=args.n_rus_rollout
    )
    rollouts_jsonl = work_dir / "full_rollouts.jsonl"
    rb_costs = run_option_b_rollouts(
        scenarios, rollouts_jsonl, max_workers=max(6, args.max_workers - 2)
    )

    # 3. Pull Day 1 live sims from GCS temporarily to include in unified bank
    live_sims_tmp = work_dir / "_day1_live_sims"
    if not args.skip_gcs:
        live_sims_tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                "-r",
                f"{DEFAULT_GCS_PREFIX}/day1_scratch/live_sims/*",
                str(live_sims_tmp),
            ],
            check=False,
        )

    unified_gz = work_dir / "unified_trajectories.jsonl.gz"
    bank_counts = build_unified_trajectory_bank(
        repo_root, rollouts_jsonl, unified_gz, live_sims_tmp
    )
    if live_sims_tmp.exists():
        shutil.rmtree(live_sims_tmp, ignore_errors=True)

    # 4. Features + Embeddings
    feat_summary = build_features_and_embeddings(
        cf_jsonl, rollouts_jsonl, work_dir / "features_and_embeddings"
    )

    # Compress raw jsonl files before GCS sync
    for raw_p in (cf_jsonl, rollouts_jsonl):
        gz_p = raw_p.with_suffix(".jsonl.gz")
        with open(raw_p, "rb") as src, gzip.open(gz_p, "wb") as dst:
            shutil.copyfileobj(src, dst)
        raw_p.unlink()

    manifest = {
        "gcs_uri": f"{DEFAULT_GCS_PREFIX}/exhaustive_dataset_v1/",
        "models": [m["short"] for m in MODELS_5],
        "option_a_counterfactuals": {
            "num_contexts": len(contexts),
            "cost_by_model": cf_costs,
            "total_cost_usd": round(sum(v["cost_usd"] for v in cf_costs.values()), 4),
        },
        "option_b_rollouts": {
            "num_scenarios": len(scenarios),
            "cost_by_model": rb_costs,
            "total_cost_usd": round(sum(v["cost_usd"] for v in rb_costs.values()), 4),
        },
        "unified_trajectory_bank": bank_counts,
        "features_and_embeddings": feat_summary,
    }
    (work_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (local_manifest_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    if not args.skip_gcs:
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                "-r",
                f"{work_dir}/*",
                f"{DEFAULT_GCS_PREFIX}/exhaustive_dataset_v1/",
            ],
            check=True,
        )
        shutil.rmtree(work_dir, ignore_errors=True)

    print("DONE! Manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
