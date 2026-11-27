"""Offline tests for `CalibratedUserSimulator` (all LLM calls are mocked)."""

from __future__ import annotations

import json

import pytest

import tau2.user.user_simulator_calibrated as cal
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.registry import registry
from tau2.user.user_simulator_calibrated import (
    CalibratedUserSimulator,
    CalibrationConfig,
    build_turn_directive,
    check_candidate,
    classify_dialogue_state,
    split_control_tokens,
)

SCENARIO = "You are Jane, order #W2378156, zip 19122. Return the blue shirt."


class FakeLLM:
    """Records calls and replays scripted replies by call_name."""

    def __init__(self, planner_replies, realizer_replies=()):
        self.planner = list(planner_replies)
        self.realizer = list(realizer_replies)
        self.calls: list[dict] = []

    def __call__(self, model, messages, tools=None, call_name=None, **kwargs):
        self.calls.append(
            {"call_name": call_name, "messages": messages, "kwargs": kwargs}
        )
        queue = (
            self.planner if call_name == "calibrated_user_planner" else self.realizer
        )
        reply = queue.pop(0)
        if isinstance(reply, AssistantMessage):
            return reply
        return AssistantMessage(role="assistant", content=reply, cost=0.001)


@pytest.fixture
def fake(monkeypatch):
    def install(planner, realizer=()):
        f = FakeLLM(planner, realizer)
        monkeypatch.setattr(cal, "generate", f)
        return f

    return install


def _user(**calibration) -> CalibratedUserSimulator:
    return CalibratedUserSimulator(
        llm="fake-model",
        instructions=SCENARIO,
        calibration={"embedding_model": "local/char-ngram-256", **calibration},
    )


def _agent(text: str) -> AssistantMessage:
    return AssistantMessage(role="assistant", content=text)


# -- controller ---------------------------------------------------------------


@pytest.mark.parametrize(
    "history,expected",
    [
        ([_agent("Hi! How can I help?")], "opening"),
        (
            [
                _agent("Hi"),
                UserMessage(role="user", content="return"),
                _agent("Done. Anything else I can help with?"),
            ],
            "floor_grant",
        ),
        (
            [
                _agent("Hi"),
                UserMessage(role="user", content="x"),
                _agent("Unfortunately I cannot refund that."),
            ],
            "agent_error",
        ),
        (
            [
                _agent("Hi"),
                UserMessage(role="user", content="x"),
                _agent("Shall I proceed with the return?"),
            ],
            "confirmation",
        ),
        (
            [
                _agent("Hi"),
                UserMessage(role="user", content="x"),
                _agent("What is your name? And your zip?"),
            ],
            "multi_question",
        ),
        (
            [
                _agent("Hi"),
                UserMessage(role="user", content="x"),
                _agent("What is your zip code?"),
            ],
            "single_question",
        ),
        (
            [
                _agent("Hi"),
                UserMessage(role="user", content="x"),
                ToolMessage(id="t", role="tool", content="ok", requestor="user"),
            ],
            "tool_result",
        ),
    ],
)
def test_classify_dialogue_state(history, expected):
    assert classify_dialogue_state(history) == expected


def test_tool_error_directive_mentions_failure():
    history = [
        _agent("Hi"),
        UserMessage(role="user", content="x"),
        ToolMessage(id="t", role="tool", content="Error: invalid", requestor="user"),
    ]
    assert "failed" in build_turn_directive(history).text


# -- guards -----------------------------------------------------------------------


def test_guard_rejects_dropped_and_invented_entities():
    draft = "my order is #W2378156 and zip 19122"
    assert check_candidate("order W2378156 zip 19122", draft, SCENARIO) is None
    assert check_candidate("order W2378156", draft, SCENARIO) == "dropped_entity"
    assert (
        check_candidate("order W2378156 zip 19122, phone 5551234", draft, SCENARIO)
        == "invented_entity"
    )
    assert (
        check_candidate("how can I help you today", "ok", SCENARIO) == "role_inversion"
    )
    assert check_candidate("ok ###STOP###", "ok", SCENARIO) == "control_token_in_body"


def test_split_control_tokens():
    assert split_control_tokens("thanks, bye ###STOP###") == (
        "thanks, bye",
        ["###STOP###"],
    )


# -- config -----------------------------------------------------------------------


def test_config_presets_and_env(monkeypatch):
    assert CalibrationConfig.resolve({"preset": "A"}).rerank_k == 1
    assert CalibrationConfig.resolve({"preset": "B"}).realizer is False
    monkeypatch.setenv(cal.CONFIG_ENV_VAR, json.dumps({"preset": "controller_only"}))
    cfg = CalibrationConfig.resolve()
    assert cfg.controller and not cfg.realizer
    with pytest.raises(ValueError):
        CalibrationConfig.resolve({"preset": "nope"})
    with pytest.raises(ValueError):
        CalibrationConfig.resolve({"bogus": 1})


def test_calibration_popped_from_llm_args():
    user = CalibratedUserSimulator(
        llm="fake",
        instructions=SCENARIO,
        llm_args={"temperature": 0, "calibration": {"preset": "A"}},
    )
    assert "calibration" not in user.llm_args
    assert user.calibration.preset == "A"


def test_registered():
    assert (
        registry.get_user_constructor("calibrated_user_simulator")
        is CalibratedUserSimulator
    )


# -- end-to-end turn behavior ------------------------------------------------------


def test_preset_c_realizes_and_keeps_stop_token(fake):
    f = fake(
        planner=["Thank you so much for your help — that is everything! ###STOP###"],
        realizer=[
            json.dumps(
                {
                    "variants": [
                        "thanks thats all",
                        "ok great thanks",
                        "how can I help you",
                    ]
                }
            )
        ],
    )
    user = _user(preset="C", rerank_k=3)
    state = user.get_init_state()
    msg, state = user.generate_next_message(
        _agent("Done! Anything else I can help with?"), state
    )
    assert msg.content.endswith("###STOP###")
    assert "—" not in msg.content
    assert user.is_stop(msg)
    trace = msg.raw_data["calibrated_user"]["turn"]
    assert trace["state"] == "opening" or trace["state"] == "floor_grant"
    assert trace["rejected"] == {"how can I help you": "role_inversion"}
    # Directive was sent to the planner but not stored in history.
    planner_msgs = f.calls[0]["messages"]
    assert "turn_guidance" in planner_msgs[-1].content
    assert all("turn_guidance" not in (m.content or "") for m in state.messages)
    # Realizer never sees the scenario.
    realizer_text = " ".join(m.content for m in f.calls[1]["messages"])
    assert "Jane" not in realizer_text and "blue shirt" not in realizer_text


def test_tool_calls_bypass_realizer(fake):
    tool_reply = AssistantMessage(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(id="c1", name="check_status_bar", arguments={})],
    )
    f = fake(planner=[tool_reply])
    user = _user(preset="C")
    msg, _ = user.generate_next_message(
        _agent("Please check your status bar."), user.get_init_state()
    )
    assert msg.tool_calls[0].requestor == "user"
    assert [c["call_name"] for c in f.calls] == ["calibrated_user_planner"]


def test_realizer_falls_back_to_draft_when_all_rejected(fake):
    fake(
        planner=["my zip is 19122"],
        realizer=[json.dumps({"variants": ["zip is 90210", "no idea"]})],
    )
    user = _user(preset="A")
    msg, _ = user.generate_next_message(
        _agent("What is your zip code?"), user.get_init_state()
    )
    assert msg.content == "my zip is 19122"
    assert msg.raw_data["calibrated_user"]["turn"]["fallback_to_draft"] is True


def test_unparseable_realizer_output_falls_back(fake):
    fake(planner=["yes please go ahead"], realizer=["not json at all"])
    user = _user(preset="A")
    msg, _ = user.generate_next_message(
        _agent("Shall I proceed?"), user.get_init_state()
    )
    assert msg.content == "yes please go ahead"


def test_preset_b_reranks_k_drafts(fake):
    f = fake(
        planner=[
            "Hello! How can I help you today?",
            "hi i want to return a shirt",
            "Hi, I'd like to return an item.",
        ]
    )
    user = _user(preset="B", rerank_k=3)
    msg, _ = user.generate_next_message(
        _agent("Hi! How can I help?"), user.get_init_state()
    )
    assert msg.content != "Hello! How can I help you today?"
    assert len(f.calls) == 3
    assert len(msg.raw_data["calibrated_user"]["turn"]["scores"]) == 2


def test_off_preset_matches_single_call(fake):
    f = fake(planner=["Hi, I need to return a shirt."])
    user = _user(preset="off")
    msg, _ = user.generate_next_message(
        _agent("Hi! How can I help?"), user.get_init_state()
    )
    assert msg.content == "Hi, I need to return a shirt."
    assert len(f.calls) == 1
    assert all("turn_guidance" not in (m.content or "") for m in f.calls[0]["messages"])
