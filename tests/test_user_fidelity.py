"""Offline unit tests for `tau2.metrics.user_fidelity` and `tau2 user-fidelity` CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from tau2.data_model.message import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import (
    AgentInfo,
    Info,
    Results,
    RewardInfo,
    SimulationRun,
    TerminationReason,
    UserInfo,
)
from tau2.data_model.tasks import Task, UserScenario
from tau2.environment.environment import EnvironmentInfo
from tau2.metrics.user_fidelity import (
    EmbeddingProvider,
    aggregate_behavioral_panel,
    compute_c2st_auroc,
    compute_cross_model_spread,
    compute_ece,
    compute_frechet_distance,
    compute_manifold_precision_recall,
    compute_rbf_mmd,
    compute_sorensen_dice,
    delexicalize_text,
    evaluate_simulation_fidelity,
    load_reference_bundle,
    load_tau_usi_calls,
    project_to_relative_anchors,
    simulation_to_normalized_call,
    strip_control_tokens,
)
from tau2.scripts.user_fidelity_cli import run_user_fidelity_cli


def _make_sample_sim(
    sim_id: str = "sim_1",
    task_id: str = "0",
    reward: float = 1.0,
) -> SimulationRun:
    messages = [
        AssistantMessage(
            role="assistant",
            content="Hi! How can I help you? Could you share your name and zip code?",
        ),
        UserMessage(
            role="user",
            content="hi, i need to return order #W2378156 — my zip is 19122",
        ),
        AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="tc1",
                    name="get_order_details",
                    arguments={"order_id": "#W2378156"},
                    requestor="assistant",
                )
            ],
        ),
        ToolMessage(
            id="tc1",
            role="tool",
            requestor="assistant",
            content="Error: Order not found",
        ),
        AssistantMessage(
            role="assistant",
            content="Unfortunately I cannot find that order. Could you check your device?",
        ),
        UserMessage(
            role="user",
            content="Seriously?! That is frustrating, why can't you find it? Let me check.",
        ),
        UserMessage(
            role="user",
            tool_calls=[
                ToolCall(
                    id="utc1",
                    name="check_status_bar",
                    arguments={},
                    requestor="user",
                )
            ],
        ),
        ToolMessage(
            id="utc1",
            role="tool",
            requestor="user",
            content="Status Bar: No Service | Battery 80%",
        ),
        UserMessage(
            role="user",
            content="I can only do one action at a time. Status Bar: No Service | Battery 80%.",
        ),
        UserMessage(
            role="user",
            tool_calls=[
                ToolCall(
                    id="utc2",
                    name="toggle_airplane_mode",
                    arguments={},
                    requestor="user",
                )
            ],
        ),
        ToolMessage(
            id="utc2",
            role="tool",
            requestor="user",
            content="Airplane mode toggled off.",
        ),
        UserMessage(
            role="user",
            content="ok thanks ###STOP###",
        ),
    ]
    return SimulationRun(
        id=sim_id,
        task_id=task_id,
        start_time="2026-11-26T00:00:00",
        end_time="2026-11-26T00:01:00",
        duration=60.0,
        termination_reason=TerminationReason.USER_STOP,
        reward_info=RewardInfo(reward=reward),
        messages=messages,
        trial=0,
    )


def test_strip_and_delexicalize():
    raw = (
        "Contact john.doe@example.com or 555-123-4567 for order #W9502127 "
        "on 2025-05-14 ($149.99) in 19122 ###STOP###"
    )
    stripped = strip_control_tokens(raw)
    assert "###STOP###" not in stripped

    delex = delexicalize_text(raw)
    assert "<EMAIL>" in delex
    assert "<PHONE>" in delex
    assert "<ID>" in delex
    assert "<DATE>" in delex
    assert "<AMOUNT>" in delex
    assert "<ZIP>" in delex
    assert "john.doe" not in delex
    assert "W9502127" not in delex


def test_d1_to_d5_behavioral_extraction():
    sim = _make_sample_sim()
    call = simulation_to_normalized_call(sim, domain="telecom", user_llm="mock-llm")
    panel = aggregate_behavioral_panel([call])
    m = panel["metrics"]

    assert panel["num_calls"] == 1
    assert panel["num_user_turns"] == 4
    assert panel["dual_control_calls"] == 1
    assert panel["post_error_opportunities"] == 1

    # D1 checks
    assert m["lowercase_start_pct"] == 50.0  # turns 1 and 4 start lowercase
    assert m["short_turn_pct"] == 25.0  # "ok thanks" has 2 words
    assert m["ack_only_pct"] == 0.0 or m["ack_only_pct"] <= 25.0
    assert m["dash_pct"] == 25.0
    assert m["polite_pct"] == 25.0

    # D2 checks
    assert m["ids_per_turn"] >= 0.5  # #W2378156 and 19122

    # D4 global and post-error checks
    assert m["emotion_pct"] >= 25.0
    assert m["pushback_pct"] >= 25.0
    assert m["post_error_emotion_pct"] == 100.0
    assert m["post_error_pushback_pct"] == 100.0

    # D5 dual-control checks
    assert m["user_tool_calls_per_task"] == 2.0
    assert m["multi_step_refusal_rate"] == 25.0
    assert m["tool_error_retry_rate"] == 100.0
    assert m["observation_verbatim_overlap"] > 30.0


def test_dice_ece_and_cross_model_spread():
    assert compute_sorensen_dice(20.0, 20.0) == 100.0
    assert compute_sorensen_dice(0.0, 0.0) == 100.0
    assert abs(compute_sorensen_dice(10.0, 30.0) - 50.0) < 1e-5

    sim_rates = {"retail:0": 1.0, "retail:1": 0.8, "retail:2": 0.5, "retail:3": 0.0}
    hum_rates = {"retail:0": 0.9, "retail:1": 0.7, "retail:2": 0.5, "retail:3": 0.2}
    ece = compute_ece(sim_rates, hum_rates, num_bins=5)
    assert ece is not None
    assert ece["num_paired_tasks"] == 4
    assert 0.0 <= ece["ece_pp"] <= 20.0

    ref = load_reference_bundle(human_data_dir=Path("/nonexistent_dir_for_fast_test"))
    call_a = simulation_to_normalized_call(
        _make_sample_sim("s1", reward=1.0), domain="retail", user_llm="llm_a"
    )
    call_b = simulation_to_normalized_call(
        _make_sample_sim("s2", reward=0.0), domain="retail", user_llm="llm_b"
    )
    rep_a = evaluate_simulation_fidelity(
        [call_a], run_name="a", domain="retail", user_llm="llm_a", reference_bundle=ref
    )
    rep_b = evaluate_simulation_fidelity(
        [call_b], run_name="b", domain="retail", user_llm="llm_b", reference_bundle=ref
    )
    spread = compute_cross_model_spread([rep_a, rep_b])
    assert spread is not None
    assert spread["sigma_pass1_pp"] > 0.0


def test_relative_anchor_projection_and_geometry(tmp_path: Path):
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(7)
    provider = EmbeddingProvider("local/char-ngram-256", cache_dir=tmp_path)

    anchors = [
        f"Agent: can you share id?\nUser: sure it is <ID> item {i}" for i in range(128)
    ]
    anchor_vecs = provider.embed(anchors)
    assert anchor_vecs.shape == (128, 256)

    sim_texts = [
        f"Agent: hello\nUser: thank you very much for helping me today — {i}"
        for i in range(40)
    ]
    hum_texts = [f"Agent: hello\nUser: idk wait what {i}" for i in range(40)]

    sim_proj = project_to_relative_anchors(provider.embed(sim_texts), anchor_vecs)
    hum_proj = project_to_relative_anchors(provider.embed(hum_texts), anchor_vecs)
    assert sim_proj.shape == (40, 128)
    assert hum_proj.shape == (40, 128)

    assert compute_rbf_mmd(sim_proj, sim_proj) < 1e-6
    assert compute_rbf_mmd(sim_proj, hum_proj) > 0.01
    assert compute_frechet_distance(sim_proj, hum_proj) > 0.01

    c2st = compute_c2st_auroc(sim_proj, hum_proj, seed=42)
    assert c2st["auroc"] > 0.80

    # Mode collapse check: collapsed simulator points inside one human cluster -> high P, low R
    human_cloud = rng.normal(0.0, 1.0, size=(60, 16))
    collapsed_sim = human_cloud[0:1] + rng.normal(0.0, 0.01, size=(60, 16))
    pr = compute_manifold_precision_recall(collapsed_sim, human_cloud, k=5)
    assert pr["precision"] >= 80.0
    assert pr["recall"] <= 35.0


def test_user_fidelity_cli_end_to_end(tmp_path: Path):
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    sim = _make_sample_sim()
    task = Task(
        id="0",
        user_scenario=UserScenario(instructions="Return order #W2378156"),
    )
    results = Results(
        info=Info(
            git_commit="deadbeef",
            num_trials=1,
            max_steps=50,
            max_errors=5,
            user_info=UserInfo(implementation="user_simulator", llm="mock-user-llm"),
            agent_info=AgentInfo(implementation="llm_agent", llm="mock-agent-llm"),
            environment_info=EnvironmentInfo(
                domain_name="retail", policy="test policy"
            ),
        ),
        tasks=[task],
        simulations=[sim],
    )
    sim_dir = tmp_path / "sample_run_dir"
    sim_dir.mkdir()
    sim_json = sim_dir / "results.json"
    results.save(sim_json, format="json")

    out_json = tmp_path / "fidelity_report.json"
    args = argparse.Namespace(
        paths=[str(sim_dir)],
        embedding_model=["local/char-ngram-256"],
        human_data_dir=tmp_path / "nonexistent_human_dir",
        max_embed_turns=100,
        cache_dir=tmp_path / "emb_cache",
        output=out_json,
        seed=42,
    )
    report = run_user_fidelity_cli(args)
    assert out_json.exists()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(saved["runs"]) == 1
    assert "tau_usi" in saved["runs"][0]["alignment"]
    assert "local/char-ngram-256" in saved["runs"][0]["embeddings"]
    assert report["runs"][0]["panel"]["num_calls"] == 1


def test_tau_usi_dict_and_tag_loader(tmp_path: Path):
    """Verify `load_tau_usi_calls` handles synthetic `{instance_id: rec}` + UI/tool tags."""
    mock_data = {
        "airline_0_ann2": {
            "task_id": 101,
            "instance_id": "airline_0_ann2",
            "quality_passed": True,
            "reward": 0.0,
            "conversation": [
                {
                    "role": "user",
                    "content": "\\tau task_index:airline-0 model:gpt-test",
                },
                {
                    "role": "assistant",
                    "content": "<|canvas|>Scenario hidden<|/canvas|>Hi! How can I help?",
                },
                {"role": "user", "content": "need to book a flight tomorrow"},
                {
                    "role": "assistant",
                    "content": "<|think|>checking tools<|/think|><|tool|>Error: not found<|/tool|>Could you share your user id?",
                },
                {"role": "user", "content": "sure its test_user_123"},
                {"role": "user", "content": "/stop"},
                {"role": "assistant", "content": "<|survey|>{}<|/survey|>"},
                {"role": "user", "content": "\\reward"},
            ],
        }
    }
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "mock_unified.json").write_text(
        json.dumps(mock_data), encoding="utf-8"
    )
    calls = load_tau_usi_calls(tmp_path)
    assert len(calls) == 1
    c = calls[0]
    assert c.domain == "airline"
    assert c.task_id == "airline:0"
    u_texts = [t.text for t in c.turns if t.role == "user"]
    a_texts = [t.text for t in c.turns if t.role == "agent"]
    obs_texts = [t.text for t in c.turns if t.role == "agent_tool_obs"]
    assert u_texts == ["need to book a flight tomorrow", "sure its test_user_123"]
    assert a_texts == ["Hi! How can I help?", "Could you share your user id?"]
    assert obs_texts == ["Error: not found"]
