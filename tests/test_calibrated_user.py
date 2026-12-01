"""Offline tests for `CalibratedUserSimulator` (all LLM calls are mocked)."""

from __future__ import annotations

import json
import random

import pytest

import tau2.user.user_simulator_calibrated as cal
from tau2.data_model.message import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.registry import registry
from tau2.user.user_simulator_calibrated import (
    CalibratedUserSimulator,
    CalibrationConfig,
    ConversationPersona,
    LedgerSlot,
    ScenarioSlotLedger,
    apply_persona_surface,
    check_candidate,
    slot_retention,
    split_control_tokens,
    value_in_text,
)

SCENARIO = (
    "Instructions:\n\tDomain: airline\n\tReason for call:\n\t\tYou want to change your "
    "flight to a window seat in economy with travel insurance.\n\tKnown info:\n\t\tYou are "
    "Anya Garcia. Your user id is anya_garcia_5901.\n\tUnknown info:\n\t\tYou do not know "
    "your reservation number."
)
LEDGER = {
    "domain": "airline",
    "opening_problem": "You want to change the seat on your flight.",
    "persona_notes": "",
    "goals": [
        {
            "id": "g1",
            "summary": "change to a window seat in economy with travel insurance",
        }
    ],
    "slots": [
        {
            "id": "s1",
            "name": "name",
            "value": "Anya Garcia",
            "kind": "identity",
            "goal": None,
        },
        {
            "id": "s2",
            "name": "user id",
            "value": "anya_garcia_5901",
            "kind": "identity",
            "goal": None,
        },
        {
            "id": "s3",
            "name": "seat",
            "value": "window seat",
            "kind": "constraint",
            "goal": "g1",
        },
        {
            "id": "s4",
            "name": "insurance",
            "value": "travel insurance",
            "kind": "constraint",
            "goal": "g1",
        },
    ],
    "unknown": ["reservation number"],
    "rules": [],
}


class FakeLLM:
    """Replays scripted replies by call_name and records every call."""

    def __init__(self, **scripts):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.calls: list[dict] = []

    def __call__(self, model, messages, tools=None, call_name=None, **kwargs):
        self.calls.append(
            {
                "call_name": call_name,
                "messages": messages,
                "tools": tools,
                "kwargs": kwargs,
            }
        )
        if call_name == "calibrated_user_verify" and not self.scripts.get(call_name):
            reply = {"follows": True}
        else:
            reply = self.scripts[call_name].pop(0)
        if isinstance(reply, AssistantMessage):
            return reply
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        return AssistantMessage(role="assistant", content=reply, cost=0.001)

    def names(self):
        return [c["call_name"] for c in self.calls]


@pytest.fixture
def fake(monkeypatch):
    cal._LEDGER_CACHE.clear()

    def install(**scripts):
        f = FakeLLM(**scripts)
        monkeypatch.setattr(cal, "generate", f)
        return f

    return install


def _agent(text):
    return AssistantMessage(role="assistant", content=text)


def _sim(**calibration):
    return CalibratedUserSimulator(
        llm="fake", instructions=SCENARIO, calibration=calibration
    )


# -- pure helpers ---------------------------------------------------------------


def test_value_in_text_semantic():
    assert value_in_text("travel insurance", "and i want Travel Insurance too")
    assert value_in_text("anya_garcia_5901", "it's anya_garcia_5901")
    assert not value_in_text("window seat", "an aisle seat please")


def test_check_candidate_semantic_slots():
    led = ScenarioSlotLedger(**LEDGER)
    draft = "I'd like a window seat and travel insurance please"
    assert (
        check_candidate("window seat + travel insurance pls", draft, led, set(), "")
        is None
    )
    # non-numeric constraints are guarded (the old regex-only guard missed these)
    assert (
        check_candidate("a window seat pls", draft, led, set(), "") == "dropped_slot:s4"
    )
    # hidden identity slot must not appear
    assert (
        check_candidate(
            "window seat, travel insurance, id anya_garcia_5901", draft, led, set(), ""
        )
        == "leaked_slot:s2"
    )
    assert (
        check_candidate("how can I help you", "ok", led, set(), "") == "role_inversion"
    )
    assert slot_retention(draft, "window seat only", led) == (1, 2)


def test_split_control_tokens():
    assert split_control_tokens("ok bye ###STOP###") == ("ok bye", ["###STOP###"])


def test_persona_surface_is_locked():
    p = ConversationPersona(starts_upper=0.0, ends_punct=0.0, cap_I=0.0)
    out = apply_persona_surface("Yes I think that works.", p, random.Random(0))
    assert out == "yes i think that works"
    p = ConversationPersona(starts_upper=1.0, ends_punct=1.0, cap_I=1.0)
    assert (
        apply_persona_surface("yes i think so", p, random.Random(0))
        == "Yes I think so."
    )


def test_config_presets():
    assert CalibrationConfig.resolve({"preset": "off"}).ledger is False
    c = CalibrationConfig.resolve({"preset": "style"})
    assert c.persona and not c.ledger
    c = CalibrationConfig.resolve({"preset": "ledger"})
    assert c.ledger and not c.persona
    with pytest.raises(ValueError):
        CalibrationConfig.resolve({"preset": "nope"})
    with pytest.raises(ValueError):
        CalibrationConfig.resolve({"bogus": 1})


def test_registered_and_llm_args_popped():
    assert (
        registry.get_user_constructor("calibrated_user_simulator")
        is CalibratedUserSimulator
    )
    u = CalibratedUserSimulator(
        llm="fake",
        instructions=SCENARIO,
        llm_args={"temperature": 0, "calibration": {"preset": "off"}},
    )
    assert "calibration" not in u.llm_args and u.calibration.preset == "off"


# -- preset off == stock ------------------------------------------------------------


def test_off_is_stock_single_call(fake):
    f = fake(user_simulator_response=["Hi, I need to change my seat."])
    u = _sim(preset="off")
    state = u.get_init_state()
    msg, state = u.generate_next_message(_agent("Hi! How can I help?"), state)
    assert msg.content == "Hi, I need to change my seat."
    assert f.names() == ["user_simulator_response"]
    msgs = f.calls[0]["messages"]
    assert msgs[0].content == u.system_prompt and len(msgs) == 2


# -- ledger behavior --------------------------------------------------------------------


def test_opening_hides_identity_and_constraints(fake):
    f = fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_draft=["hi i need to change my seat"],
    )
    u = _sim(preset="ledger", opening_over_answer_rate=0.0)
    state = u.get_init_state()
    msg, state = u.generate_next_message(_agent("Hi! How can I help?"), state)
    draft_call = f.calls[-1]
    sys_prompt = draft_call["messages"][0].content
    assert "change the seat on your flight" in sys_prompt
    assert "anya_garcia_5901" not in sys_prompt and "travel insurance" not in sys_prompt
    # per-turn state lives in the system prompt; nothing is appended after history
    assert isinstance(draft_call["messages"][0], SystemMessage)
    assert not any(isinstance(m, SystemMessage) for m in draft_call["messages"][1:])
    assert msg.raw_data["calibrated_user"]["turn"]["behavior"] == "opening"


def test_requested_slot_is_exposed_and_unknown_schedules_partial(fake):
    ctrl1 = {
        "agent_act": "ask_info",
        "requested": ["s2"],
        "requested_missing": False,
        "n_questions": 1,
        "goal_status": {"g1": "active"},
    }
    ctrl2 = {
        "agent_act": "ask_info",
        "requested": [],
        "requested_missing": True,
        "n_questions": 1,
        "goal_status": {"g1": "active"},
    }
    f = fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_controller=[ctrl1, ctrl2],
        calibrated_user_draft=[
            "hi i need to change my seat",
            "anya_garcia_5901",
            "i dont have it, name is Anya Garcia",
        ],
    )
    u = _sim(preset="ledger", opening_over_answer_rate=0.0, lookup_friction=0.0)
    state = u.get_init_state()
    _, state = u.generate_next_message(_agent("Hi! How can I help?"), state)
    msg, state = u.generate_next_message(_agent("Can I have your user id?"), state)
    sys_prompt = [c for c in f.calls if c["call_name"] == "calibrated_user_draft"][-1][
        "messages"
    ][0].content
    assert "anya_garcia_5901" in sys_prompt.split("in front of you right now:")[1]
    assert state.ledger.slot("s2").revealed
    msg, state = u.generate_next_message(_agent("And your reservation number?"), state)
    t = msg.raw_data["calibrated_user"]["turn"]
    assert t["behavior"] == "partial_or_unknown"
    assert t["exposed"] == ["s1"]  # at most one natural fallback


def test_multi_question_pacing_holds_some_slots(fake):
    ctrl = {
        "agent_act": "ask_info",
        "requested": ["s1", "s2"],
        "requested_missing": False,
        "n_questions": 2,
        "goal_status": {"g1": "active"},
    }
    fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_controller=[ctrl, ctrl],
        calibrated_user_draft=["hi", "one of them", "the other"],
    )
    u = _sim(
        preset="ledger",
        multi_q_full_rate=0.0,
        opening_over_answer_rate=0.0,
        lookup_friction=0.0,
    )
    state = u.get_init_state()
    _, state = u.generate_next_message(_agent("Hi!"), state)
    msg, state = u.generate_next_message(_agent("Name and user id?"), state)
    first = msg.raw_data["calibrated_user"]["turn"]["exposed"]
    assert len(first) == 1
    assert sum(s.held for s in state.ledger.slots) == 1
    msg, state = u.generate_next_message(
        _agent("I still need both: name and user id?"), state
    )
    assert set(msg.raw_data["calibrated_user"]["turn"]["exposed"]) == {"s1", "s2"}


def test_all_goals_resolved_closes_without_checklist(fake):
    ctrl = {
        "agent_act": "wrap_up",
        "requested": [],
        "requested_missing": False,
        "n_questions": 0,
        "goal_status": {"g1": "resolved"},
    }
    fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_controller=[ctrl],
        calibrated_user_draft=["hi", "thanks, bye ###STOP###"],
    )
    u = _sim(preset="ledger")
    state = u.get_init_state()
    _, state = u.generate_next_message(_agent("Hi!"), state)
    msg, _ = u.generate_next_message(_agent("Done. Anything else?"), state)
    assert msg.raw_data["calibrated_user"]["turn"]["behavior"] == "close"
    assert u.is_stop(msg)


# -- telecom tool path --------------------------------------------------------------------


def test_tool_calls_bypass_realizer_and_tool_result_is_verbalized(fake):
    tool_reply = AssistantMessage(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(id="c1", name="check_status_bar", arguments={})],
    )
    ctrl = {
        "agent_act": "ask_info",
        "requested": [],
        "requested_missing": False,
        "n_questions": 1,
        "goal_status": {"g1": "active"},
    }
    f = fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_controller=[ctrl],
        calibrated_user_draft=[
            "hi my data is not working",
            tool_reply,
            "it says airplane mode is on",
        ],
        calibrated_user_realizer=[
            "hi my data isnt working",
            "says airplane mode is on",
        ],
    )
    u = _sim(preset="full", opening_over_answer_rate=0.0)
    state = u.get_init_state()
    _, state = u.generate_next_message(_agent("Hi!"), state)
    msg, state = u.generate_next_message(_agent("Please check your status bar."), state)
    assert msg.tool_calls[0].requestor == "user"
    assert (
        f.names().count("calibrated_user_realizer") == 1
    )  # only the opening was realized
    obs = ToolMessage(
        id="c1", role="tool", content="Airplane mode: ON", requestor="user"
    )
    msg, state = u.generate_next_message(obs, state)
    t = msg.raw_data["calibrated_user"]["turn"]
    assert t["behavior"] == "tool_observation"
    assert "calibrated_user_controller" not in f.names()[-2:]


# -- style layer -----------------------------------------------------------------------------


def test_style_only_keeps_stock_prompt_and_guards_slots(fake):
    f = fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_draft=[
            "I would like a window seat and travel insurance, please."
        ],
        calibrated_user_realizer=[
            "window seat pls",
            "window seat and travel insurance pls",
        ],
    )
    u = _sim(preset="style")
    state = u.get_init_state()
    assert state.ledger is None and state.guard is not None
    assert state.persona is not None
    msg, _ = u.generate_next_message(_agent("What would you like?"), state)
    assert f.calls[1]["messages"][0].content == u.system_prompt
    assert "travel insurance" in msg.content.lower()


def test_teacher_forced_history_marks_revealed_slots(fake):
    fake(calibrated_user_ledger=[LEDGER])
    u = _sim(preset="ledger")
    hist = [
        _agent("Hi!"),
        UserMessage(role="user", content="hi, im Anya Garcia"),
        _agent("Thanks Anya."),
    ]
    state = u.get_init_state(message_history=hist[:-1])
    assert state.ledger.slot("s1").revealed and not state.ledger.slot("s2").revealed
    assert state.turn == 1


def test_realizer_rejects_then_falls_back_to_draft(fake):
    fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_draft=["my user id is anya_garcia_5901"],
        calibrated_user_realizer=["its anya", "id is 99999"],
    )
    u = _sim(preset="style", realize_tries=2)
    state = u.get_init_state()
    msg, _ = u.generate_next_message(_agent("User id?"), state)
    assert "anya_garcia_5901" in msg.content
    assert msg.raw_data["calibrated_user"]["turn"]["realized"] is False


def test_slot_model_roundtrip():
    s = LedgerSlot(id="s1", name="n", value="v")
    assert s.kind == "identity" and not s.revealed


def test_repair_when_gated_draft_claims_not_to_know(fake):
    ctrl = {
        "agent_act": "ask_info",
        "requested": [],
        "requested_missing": False,
        "n_questions": 1,
        "goal_status": {"g1": "active"},
    }
    f = fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_controller=[ctrl],
        calibrated_user_draft=["hi", "I don't have that", "it's anya_garcia_5901"],
    )
    u = _sim(preset="ledger", opening_over_answer_rate=0.0)
    state = u.get_init_state()
    _, state = u.generate_next_message(_agent("Hi!"), state)
    msg, _ = u.generate_next_message(_agent("What's your user id?"), state)
    assert "anya_garcia_5901" in msg.content
    assert msg.raw_data["calibrated_user"]["turn"]["repaired"] is True
    # the repair prompt lifts the gate
    assert "anya_garcia_5901" in f.calls[-1]["messages"][0].content


def test_structured_scenario_sections_are_kept_verbatim():
    sec = cal.split_scenario_sections(SCENARIO)
    assert "window seat in economy with travel insurance" in sec["Reason for call"]
    assert "reservation number" in sec["Unknown info"]


def test_parrot_detection():
    agent = "To confirm the changes to reservation HXDUBJ: outbound flight HAT123 on May 19 and return flight HAT456 on May 25 in business class."
    assert cal.parrots(
        "Okay so to confirm the changes to reservation HXDUBJ: outbound flight HAT123 on May 19 and return flight HAT456 on May 25",
        agent,
    )
    assert not cal.parrots(
        "yes that works for me, please go ahead and book it thanks a lot", agent
    )


def test_rewrite_must_keep_communicative_acts():
    assert cal.lost_act(
        "I think it was order W123, why can't you find it?", "order W123"
    ) in (
        "question",
        "hedge",
    )
    assert (
        cal.lost_act("this is ridiculous, I want a supervisor", "i want a supervisor")
        == "feeling"
    )
    assert (
        cal.lost_act(
            "ok what about the blue one instead?", "what about the blue one instead?"
        )
        is None
    )
    assert cal.lost_act("yes", "yep") is None


def test_verify_and_retry_when_draft_ignores_schedule(fake):
    ctrl = {
        "agent_act": "ask_info",
        "requested": ["s2"],
        "requested_missing": False,
        "n_questions": 1,
        "goal_status": {"g1": "active"},
    }
    f = fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_controller=[ctrl],
        calibrated_user_draft=[
            "hi",
            "anya_garcia_5901, also I want a window seat and travel insurance",
            "anya_garcia_5901",
        ],
        calibrated_user_verify=[{"kind": "over_answer"}, {"kind": "answer_exact"}],
    )
    u = _sim(preset="ledger", opening_over_answer_rate=0.0, lookup_friction=0.0)
    state = u.get_init_state()
    _, state = u.generate_next_message(_agent("Hi!"), state)
    msg, _ = u.generate_next_message(_agent("User id?"), state)
    t = msg.raw_data["calibrated_user"]["turn"]
    assert msg.content == "anya_garcia_5901"
    assert t["verified"] is True and t["verify_retries"] == 1
    assert "do exactly this and nothing else" in f.calls[-2]["messages"][0].content
    assert "added things nobody asked for" in f.calls[-2]["messages"][0].content


def test_options_turn_samples_behavior_instead_of_forcing_an_answer(fake):
    ctrl = {
        "agent_act": "offer_options",
        "requested": ["s2"],
        "requested_missing": False,
        "n_questions": 1,
        "goal_status": {"g1": "active"},
    }
    fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_controller=[ctrl],
        calibrated_user_draft=["hi", "the first one"],
    )
    u = _sim(preset="ledger", opening_over_answer_rate=0.0, lookup_friction=0.0)
    state = u.get_init_state()
    _, state = u.generate_next_message(_agent("Hi!"), state)
    msg, _ = u.generate_next_message(_agent("Option A or option B?"), state)
    t = msg.raw_data["calibrated_user"]["turn"]
    assert t["behavior"] not in ("answer_exact", "over_answer", "opening")
    assert "s2" in (t["exposed"] or [])


def test_offered_handoff_is_not_accepted_while_goals_are_open(fake):
    ctrl = {
        "agent_act": "offer_options",
        "requested": [],
        "requested_missing": False,
        "n_questions": 1,
        "goal_status": {"g1": "active"},
    }
    f = fake(
        calibrated_user_ledger=[LEDGER],
        calibrated_user_controller=[ctrl],
        calibrated_user_draft=["hi", "no, I still need the flight changed"],
    )
    u = _sim(preset="ledger", opening_over_answer_rate=0.0, lookup_friction=0.0)
    state = u.get_init_state()
    _, state = u.generate_next_message(_agent("Hi!"), state)
    msg, _ = u.generate_next_message(
        _agent("I can't do that. Would you like me to transfer you to a human agent?"),
        state,
    )
    t = msg.raw_data["calibrated_user"]["turn"]
    assert t["behavior"] not in ("terse_ack", "close")
    if t["note"] == "decline_handoff":
        assert any("Do not accept" in str(c["messages"][0].content) for c in f.calls)


def test_ledger_call_is_not_truncated_by_a_short_chat_token_limit(fake):
    f = fake(calibrated_user_ledger=[LEDGER], calibrated_user_draft=["hi"])
    u = _sim(preset="ledger")
    u.llm_args = {**u.llm_args, "max_tokens": 220}
    u.get_init_state()
    led_call = next(c for c in f.calls if c["call_name"] == "calibrated_user_ledger")
    assert led_call["kwargs"]["max_tokens"] >= 1500


def test_lora_preset_is_one_call_and_masks_lookup_ids_only_on_the_opening(fake):
    scen = (
        "Reason for call:\n\tYou want to cancel reservation EHGLP3.\n"
        "Known info:\n\tYou are mia_li_3668, email mia@example.com, "
        "reservation EHGLP3, order #W1234567.\n"
        "Task instructions:\n\tBe brief."
    )
    masked = cal.mask_lookup_ids(scen)
    assert "mia_li_3668" not in masked and "mia@example.com" not in masked
    assert "#W1234567" not in masked
    assert "cancel reservation EHGLP3" in masked  # reason for call is untouched
    assert "Be brief." in masked

    f = fake(user_simulator_response=["hi i need to cancel a flight", "its EHGLP3"])
    u = CalibratedUserSimulator(
        llm="fake",
        instructions=scen,
        calibration={"preset": "lora", "opening_over_answer_rate": 0.0},
    )
    state = u.get_init_state()
    msg, state = u.generate_next_message(_agent("Hi!"), state)
    assert f.names() == ["user_simulator_response"]
    assert "mia_li_3668" not in f.calls[0]["messages"][0].content
    msg, state = u.generate_next_message(_agent("Reservation code?"), state)
    assert f.names() == ["user_simulator_response"] * 2
    assert "mia_li_3668" in f.calls[1]["messages"][0].content


def test_humanize_preset_uses_learned_realizer_without_a_ledger_call(fake):
    f = fake(
        user_simulator_response=[],
        calibrated_user_draft=["Hello, my user id is anya_garcia_5901. Thank you."],
        calibrated_user_humanizer=["hi its anya_garcia_5901"],
    )
    u = _sim(
        preset="humanize",
        humanizer_llm="fake-humanizer",
        humanizer_llm_args={"max_tokens": 80},
    )
    state = u.get_init_state()
    msg, _ = u.generate_next_message(_agent("Hi! What is your user id?"), state)
    assert "calibrated_user_ledger" not in f.names()
    assert f.names()[-1] == "calibrated_user_humanizer"
    assert msg.content == "hi its anya_garcia_5901"
    hum = f.calls[-1]
    assert hum["messages"][0].content == cal.HUMANIZER_SYSTEM
    assert "Draft: Hello, my user id is anya_garcia_5901" in hum["messages"][1].content
    assert "Scenario" not in hum["messages"][1].content  # scenario-blind


def test_humanizer_that_drops_an_id_falls_back_to_the_draft(fake):
    fake(
        calibrated_user_draft=["My user id is anya_garcia_5901."],
        calibrated_user_humanizer=["its anya", "my id is anya"],
    )
    u = _sim(preset="humanize", humanizer_llm="fake-humanizer")
    state = u.get_init_state()
    msg, _ = u.generate_next_message(_agent("Hi! What is your user id?"), state)
    assert "anya_garcia_5901" in msg.content
    assert msg.raw_data["calibrated_user"]["turn"]["realized"] is False
