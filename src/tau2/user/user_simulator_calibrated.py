"""Human-calibrated half-duplex user simulator for tau2 (all three domains).

`CalibratedUserSimulator` keeps the stock `UserSimulator` contract (same
guideline scaffold, tools, and control tokens) and adds two independent layers,
which together form the 2x2 (Behavior x Style) design:

**Behavior: `ScenarioSlotLedger`** (`ledger=True`)
  The scenario is parsed once per conversation into goals, identity/lookup
  slots, constraints, unknowns and conditional rules. Each turn a small
  controller call reads the agent's message (act, which slots it asked for,
  goal status) and *code* decides what the user does and which slots the
  drafting LLM is allowed to see:
    * opening: only the opening problem (no IDs unless over-answer is sampled)
    * multi-question pacing: all requested slots with probability
      `multi_q_full_rate`, otherwise a strict subset (the rest are held until
      re-asked)
    * asked for something the scenario does not provide -> partial/unknown
    * all goals resolved (or refused after one pushback) -> close, no
      checklist hunting
  Slots that are not exposed are simply absent from the prompt (information
  gating instead of prompt pleading). Per-turn state lives in the system
  prompt; no message is appended after the flipped history, so user tool
  calling (telecom) is untouched.

**Style: `ConversationPersona`** (`persona=True`)
  One real customer conversation is sampled per simulated conversation from the
  matching domain of the permissive 3-domain calibration bank
  (`data/calibration_3domain`, 0% TAU-USI). Its capitalization, terminal
  punctuation, I/i and warmth are held for the whole conversation. Drafts are
  re-realized with phrasing exemplars retrieved by `(domain, agent act,
  scheduled behavior)` and behavior-specific length bounds, then checked:
  every exposed slot value used by the draft must survive, hidden slot values
  and new identifiers must not appear.

Tool calls bypass realization. After a user tool result (telecom) the reply is
a short first-person status report (`tool_observation`).

Presets (`--user-llm-args '{"calibration": {"preset": "full"}}'` or the
`TAU2_CALIBRATED_USER_CONFIG` env var):
  off     stock behavior (identical prompt and single call)
  style   persona realization only        ("human-adjacent" control arm)
  ledger  slot-ledger behavior only       (unstyled behavior arm)
  full    ledger + persona                (default)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import threading
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from loguru import logger
from pydantic import BaseModel, Field

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.persona import PersonaConfig
from tau2.environment.tool import Tool
from tau2.user.user_simulator import UserSimulator, build_user_system_prompt
from tau2.user.user_simulator_base import (
    OUT_OF_SCOPE,
    STOP,
    TRANSFER,
    UserState,
    ValidUserInputMessage,
    is_valid_user_history_message,
)
from tau2.utils.llm_utils import generate
from tau2.utils.utils import DATA_DIR

CONFIG_ENV_VAR = "TAU2_CALIBRATED_USER_CONFIG"
CONTROL_TOKENS = (STOP, TRANSFER, OUT_OF_SCOPE)
BANK_PATH = DATA_DIR / "calibration_3domain" / "bank.jsonl.gz"

AGENT_ACTS = (
    "greeting",
    "ask_info",
    "offer_options",
    "confirm",
    "inform",
    "problem",
    "wrap_up",
    "other",
)

BEHAVIORS: dict[str, str] = {
    "opening": "Say what you need in one natural message, naming the concrete thing it is about. Do not give IDs, account details or secondary requirements yet.",
    "answer_exact": "Answer only what the agent asked in their last message, in one short message. Do not add anything they did not ask for.",
    "over_answer": "Answer what was asked and also add one related detail in the same message.",
    "partial_or_unknown": "You cannot give what the agent asked for: say plainly that you don't have / don't know / don't remember it. If a detail is listed as in front of you, you may offer that instead.",
    "lookup_friction": "Say you need a moment to find that (you don't have it in front of you). Do not give it yet.",
    "question_back": "Ask the agent one question about what they just said, the options, or what happens next.",
    "pushback": "Push back once: say you disagree or are not satisfied, or ask them to check again.",
    "terse_ack": "Reply with a very short acknowledgement, yes/no, or a one-word choice.",
    "new_request": "Bring up the next thing you want (see 'Focus now on').",
    "close": "Everything you needed has been dealt with. End the conversation now, briefly, the way your guidelines say to end it.",
    "tool_observation": "You just did something on your device. Tell the agent in your own words, briefly and casually, what you now see. Do not paste the raw result.",
}

# Fallback P(behavior | agent act) if the calibration bank is unavailable.
_FALLBACK_BEHAVIOR = {
    "ask_info": {
        "answer_exact": 6,
        "over_answer": 2,
        "terse_ack": 1,
        "question_back": 1,
    },
    "offer_options": {"terse_ack": 5, "answer_exact": 3, "question_back": 2},
    "confirm": {"terse_ack": 7, "answer_exact": 2, "question_back": 1},
    "inform": {"terse_ack": 5, "new_request": 3, "question_back": 2},
    "problem": {"pushback": 3, "question_back": 3, "terse_ack": 3, "new_request": 1},
    "wrap_up": {"close": 6, "new_request": 4},
    "greeting": {"opening": 1},
    "other": {"terse_ack": 5, "answer_exact": 3, "question_back": 2},
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict[str, Any]] = {
    "off": {"ledger": False, "persona": False},
    "style": {"ledger": False, "persona": True},
    "ledger": {"ledger": True, "persona": False},
    "full": {"ledger": True, "persona": True},
    # Single-pass preset for a fine-tuned open model: one LLM call per turn and
    # no auxiliary calls; only a deterministic opening-turn lookup-ID mask.
    "lora": {"ledger": False, "persona": False, "lookup_mask": True},
    # Stock brain + learned realizer: the planning model writes the turn from
    # the full scenario, a LoRA humanizer (`humanizer_llm`) rewrites the wording,
    # and the entity guard keeps the facts. No ledger call.
    "humanize": {"ledger": False, "persona": True, "guard_ledger": False},
}


@dataclass
class CalibrationConfig:
    preset: str = "full"
    ledger: bool = True
    persona: bool = True
    # Probability of answering all k>=2 questions asked at once. Human rate; an
    # aggregate statistic only (no text), configurable.
    multi_q_full_rate: float = 0.63
    # Probability of one "let me find it" turn before giving a long code.
    lookup_friction: float = 0.08
    # Hide lookup identifiers in "Known info" on the opening turn (no LLM call).
    lookup_mask: bool = False
    # Learned realizer: model (and its llm args) that rewrites the draft. When
    # unset the prompt-based realizer with a style donor is used.
    humanizer_llm: Optional[str] = None
    humanizer_llm_args: Optional[dict] = None
    # Build a slot ledger for the style-only guard (one LLM call per scenario).
    guard_ledger: bool = True
    # Cap on how often an opening volunteers one identity slot.
    opening_over_answer_rate: float = 0.09
    # Open-weight models served by gpu/qwen_server.py: decode-only activation
    # steering toward the scheduled behavior (0 = off).
    steer_alpha: float = 0.0
    # Extra llm_args for the auxiliary calls (scenario parsing, controller,
    # realizer), e.g. {"thinking_budget": 0} to turn provider "thinking" off
    # there. The reply draft always uses the user's own llm_args.
    aux_llm_args: Optional[dict] = None
    # Model for the auxiliary calls (scenario parsing, controller, behaviour
    # check, prompt realizer). Unset: the user's own model. Set: that model with
    # `aux_llm_args` only, so the reply itself can come from a different model
    # (for example a fine-tuned open model behind a closed-model planner).
    aux_llm: Optional[str] = None
    # After drafting, check that the reply did the scheduled behavior and
    # retry (strict directive) up to `verify_tries` times if it did not.
    verify_behavior: bool = True
    verify_tries: int = 2
    realize_tries: int = 2
    # "slots": every ledger slot the draft uses must survive the rewrite.
    # "atomic": only identifiers / numbers / emails, yes-no polarity and
    # questions must survive; unasked wording and detail may be dropped.
    guard_mode: str = "slots"
    # "style": copy a donor's style at the donor's length. "compress": say only
    # what was asked, the way people type in chat (bare values, no framing).
    realize_mode: str = "style"
    # Name of a surface-habit profile applied after realization (None = off).
    surface_profile: Optional[str] = None
    # Single-pass (cloned) user: resample a turn that repeats one of the user's
    # own earlier messages, or that ends the conversation while the agent is
    # waiting for an answer. No extra model, at most two extra calls per turn.
    clone_guards: bool = False
    # resample attempts for the single-pass guards; the lowest-overlap candidate is kept
    clone_guard_tries: int = 2
    seed: int = 0
    record_trace: bool = True

    @classmethod
    def resolve(cls, overrides: Optional[dict[str, Any]] = None) -> "CalibrationConfig":
        merged: dict[str, Any] = {}
        env_raw = os.getenv(CONFIG_ENV_VAR)
        if env_raw:
            try:
                merged.update(json.loads(env_raw))
            except json.JSONDecodeError as e:
                raise ValueError(f"{CONFIG_ENV_VAR} is not valid JSON: {e}") from e
        merged.update(overrides or {})
        preset = str(merged.get("preset", cls.preset))
        if preset not in PRESETS:
            raise ValueError(
                f"Unknown calibration preset {preset!r}: {sorted(PRESETS)}"
            )
        values: dict[str, Any] = {"preset": preset, **PRESETS[preset]}
        values.update({k: v for k, v in merged.items() if k != "preset"})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown calibration options: {sorted(unknown)}")
        return cls(**values)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class LedgerSlot(BaseModel):
    id: str
    name: str
    value: str
    kind: str = "identity"  # identity | constraint
    goal: Optional[str] = None
    revealed: bool = False
    held: bool = False
    friction_done: bool = False


class LedgerGoal(BaseModel):
    id: str
    summary: str
    status: str = "pending"  # pending | active | resolved | refused
    pushed_back: bool = False


class ScenarioSlotLedger(BaseModel):
    domain: str = "retail"
    opening_problem: str = ""
    persona_notes: str = ""
    goals: list[LedgerGoal] = Field(default_factory=list)
    slots: list[LedgerSlot] = Field(default_factory=list)
    unknown: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    # Verbatim sections of a structured tau2 scenario (empty for free text).
    raw_persona: str = ""
    raw_reason: str = ""
    raw_unknown: str = ""
    raw_task_instructions: str = ""

    def slot(self, sid: str) -> Optional[LedgerSlot]:
        return next((s for s in self.slots if s.id == sid), None)

    def active_goal(self) -> Optional[LedgerGoal]:
        for g in self.goals:
            if g.status == "active":
                return g
        return next((g for g in self.goals if g.status == "pending"), None)

    def all_done(self) -> bool:
        return bool(self.goals) and all(
            g.status in ("resolved", "refused") for g in self.goals
        )


class ConversationPersona(BaseModel):
    source_conv: str = ""
    starts_upper: float = 0.7
    ends_punct: float = 0.35
    cap_I: float = 0.85
    polite: float = 0.2
    median_words: int = 7


class CalibratedUserState(UserState):
    ledger: Optional[ScenarioSlotLedger] = None
    # Style-only arm: scenario parsed only to guard slot retention (no gating).
    guard: Optional[ScenarioSlotLedger] = None
    persona: Optional[ConversationPersona] = None
    turn: int = 0
    seed: int = 0


class TurnPlan(BaseModel):
    agent_act: str = "other"
    behavior: str = "answer_exact"
    expose: list[str] = Field(default_factory=list)
    n_requested: int = 0
    note: str = ""
    feedback: str = ""


# ---------------------------------------------------------------------------
# Calibration bank (permissive corpora only)
# ---------------------------------------------------------------------------


class CalibrationBank:
    """Train split of `data/calibration_3domain` indexed for the simulator."""

    def __init__(self, path: Path = BANK_PATH):
        self.rows: list[dict] = []
        self.cells: dict[tuple[str, str, str], list[int]] = defaultdict(list)
        self.by_domain_behavior: dict[tuple[str, str], list[int]] = defaultdict(list)
        self.behavior_counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.personas: dict[str, list[dict]] = defaultdict(list)
        if not path.exists():
            logger.warning(f"Calibration bank not found at {path}; using fallbacks")
            return
        seen_conv: set[str] = set()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("split") != "train":
                    continue
                i = len(self.rows)
                row = {
                    "domain": r["domain"],
                    "act": r.get("agent_act", "other"),
                    "behavior": r.get("behavior", "answer_exact"),
                    "agent": r["agent"][:240],
                    "human": r["human"],
                    "words": len(r["human"].split()),
                }
                self.rows.append(row)
                self.cells[(row["domain"], row["act"], row["behavior"])].append(i)
                self.by_domain_behavior[(row["domain"], row["behavior"])].append(i)
                self.behavior_counts[(row["domain"], row["act"])][row["behavior"]] += 1
                p = r.get("persona") or {}
                if r["conv_id"] not in seen_conv and p.get("n_turns", 0) >= 3:
                    seen_conv.add(r["conv_id"])
                    self.personas[r["domain"]].append(
                        {"source_conv": r["conv_id"], **p}
                    )

    def behavior_dist(self, domain: str, act: str) -> dict[str, int]:
        c = self.behavior_counts.get((domain, act))
        if c and sum(c.values()) >= 20:
            return dict(c)
        return dict(_FALLBACK_BEHAVIOR.get(act, _FALLBACK_BEHAVIOR["other"]))

    def sample_persona(self, domain: str, rng: random.Random) -> ConversationPersona:
        pool = self.personas.get(domain) or [
            p for v in self.personas.values() for p in v
        ]
        if not pool:
            return ConversationPersona()
        p = rng.choice(pool)
        return ConversationPersona(
            source_conv=p["source_conv"],
            starts_upper=p.get("starts_upper", 0.7),
            ends_punct=p.get("ends_punct", 0.35),
            cap_I=p.get("cap_I", 0.85),
            polite=p.get("polite", 0.2),
            median_words=int(p.get("median_words", 7)),
        )

    def exemplars(
        self,
        domain: str,
        act: str,
        behavior: str,
        agent_text: str,
        k: int,
        rng: random.Random,
    ) -> list[dict]:
        idx = self.cells.get((domain, act, behavior)) or self.by_domain_behavior.get(
            (domain, behavior), []
        )
        if not idx:
            return []
        q = set(re.findall(r"[a-z']+", agent_text.lower()))
        scored = []
        for i in idx if len(idx) <= 400 else rng.sample(idx, 400):
            t = set(re.findall(r"[a-z']+", self.rows[i]["agent"].lower()))
            scored.append((len(q & t) / (len(q | t) or 1), i))
        scored.sort(reverse=True)
        top = [i for _, i in scored[: k * 3]]
        return [self.rows[i] for i in rng.sample(top, min(k, len(top)))]

    def length_bounds(self, domain: str, behavior: str) -> tuple[int, int]:
        idx = self.by_domain_behavior.get((domain, behavior), [])
        if len(idx) < 20:
            return (1, 30)
        w = sorted(self.rows[i]["words"] for i in idx)
        return (max(1, w[int(0.1 * len(w))]), max(3, w[int(0.9 * len(w))]))


_BANK: Optional[CalibrationBank] = None
_BANK_LOCK = threading.Lock()


def get_bank() -> CalibrationBank:
    global _BANK
    with _BANK_LOCK:
        if _BANK is None:
            _BANK = CalibrationBank()
        return _BANK


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

LEDGER_PROMPT = """Turn a customer role-play scenario into a structured ledger.

<scenario>
{scenario}
</scenario>

Return JSON with these keys:
- "domain": "airline", "retail" or "telecom" (best guess)
- "opening_problem": one sentence in second person saying what the customer
  wants first, naming the concrete thing (e.g. "You want to change your flight
  from BOS to SFO"). No names, IDs, emails or secondary requirements.
- "persona_notes": personality or manner notes from the scenario ("" if none)
- "goals": ordered list of {{"id": "g1", "summary": "..."}}, one per distinct
  thing the customer wants done or wants to find out
- "slots": list of {{"id": "s1", "name": "...", "value": "...", "kind":
  "identity"|"constraint", "goal": "g1"|null}}
  * identity: facts the agent may ask for to look things up or verify the
    customer (name, user id, email, zip, address, phone, order / reservation /
    confirmation numbers, payment method)
  * constraint: requirements or preferences attached to a goal (dates, cabin,
    item options, limits, what to do if X is not possible)
  Copy every value exactly as written in the scenario. One fact per slot.
- "unknown": list of things the scenario says the customer does not know or
  does not remember
- "rules": list of conditional behavior instructions ("If the agent says X,
  do Y", things to insist on, when to ask for a transfer, when to stop)
Every fact in the scenario must end up in exactly one of these fields."""

CONTROLLER_PROMPT = """You track a customer-service chat for the customer side.

Customer's goals:
{goals}

Facts the customer has (id: name [kind]):
{slots}

Things the customer does NOT know: {unknown}

Recent conversation (most recent last):
{history}

Agent's latest message:
<agent>{agent}</agent>

Return JSON:
- "agent_act": one of greeting (opens / asks how to help), ask_info (asks the
  customer for specific information), offer_options (lists choices for the
  customer to pick from), confirm (lays out an action or details and asks the customer
  to confirm / approve, yes or no), inform (gives information or a result, no
  question), problem (reports an error, refusal or limitation), wrap_up (asks
  if there is anything else / says goodbye), other
- "requested": ids of the facts above that the agent is asking the customer to
  provide right now, including requirement facts when the agent asks what the
  customer wants ([] if none, and [] for a plain yes/no confirmation)
- "requested_missing": true ONLY if the agent explicitly asks for a specific
  piece of information that is not in the facts list and is not something the
  goals already state (for example an ID or email the customer was never
  given). false when the agent asks what the customer wants, asks for a
  confirmation, asks for facts that are in the list, or offers alternative
  ways to identify the customer and the customer can satisfy at least one.
- "n_questions": how many separate things the agent asks for in this message
- "goal_status": {{"<goal id>": "pending"|"active"|"resolved"|"refused"}} for
  every goal, judged from the whole conversation (resolved = the agent
  completed it or answered it; refused = the agent said it cannot be done)"""

VERIFY_PROMPT = """Classify one customer message in a customer-service chat.

Agent's last message: <agent>{agent}</agent>
Customer's message: <reply>{reply}</reply>

What does the customer's message mainly do? One of:
- answer_exact: answers what was asked, nothing more
- over_answer: answers and adds unrequested details or requests
- partial_or_unknown: gives only part of what was asked, or says they don't
  know / don't remember / don't have it
- question_back: asks the agent a question
- pushback: disagrees, complains, insists, shows impatience
- terse_ack: a very short ok / yes / no / pick of an option
- new_request: raises a new goal
- close: ends the conversation
Return JSON: {{"kind": "..."}}"""

# Learned realizer ("humanizer"): a LoRA adapter trained on
# (agent turn, stiff draft) -> real typed customer turn. It never sees the
# scenario; the draft comes from the planning model and is checked afterwards.
HUMANIZER_SYSTEM = (
    "Rewrite the customer's draft chat message the way a real customer would "
    "type it in a support chat. Keep every fact, name, number and ID, keep the "
    "meaning, and keep a question a question. Output only the message."
)


# Compressive variant: trained on (padded LLM-style draft) -> real turn, so it
# learns to drop greetings, framing and unasked explanation, not facts.
HUMANIZER_SYSTEM_C = (
    "Rewrite the customer's draft chat message the way a real customer would "
    "type it in a support chat: say only what matters, drop greetings, framing "
    "and explanations nobody asked for. Keep every number, ID, email and name "
    "the draft gives, keep yes or no, and keep a question a question. Output "
    "only the message."
)


def humanizer_user_prompt(agent_text: str, draft: str) -> str:
    return f"Agent: {(agent_text or '')[-400:]}\nDraft: {draft}"


_HANDOFF_OFFER_RE = re.compile(
    r"\b(transfer|hand (you )?(off|over)|escalat\w*|human (agent|representative)"
    r"|another (agent|department|team)|specialist)\b",
    re.I,
)

# Realized kinds that count as doing the scheduled behavior.
_VERIFY_OK = {
    "lookup_friction": {"partial_or_unknown"},
    "answer_exact": {"answer_exact"},
}
_KIND_WORDS = {
    "answer_exact": "answered exactly what was asked",
    "over_answer": "answered and added things nobody asked for",
    "partial_or_unknown": "gave only part of the answer or said you don't know",
    "question_back": "asked the agent a question",
    "pushback": "pushed back or complained",
    "terse_ack": "gave a very short acknowledgement",
    "new_request": "raised a new request",
    "close": "ended the conversation",
}

REALIZE_PROMPT = """Rewrite a customer's chat message so it reads exactly the way a
specific real customer types. You only see the agent's last message and the
draft.

How this customer writes: {persona}

STYLE DONOR - a real customer's message at a similar moment:
<donor>{donor}</donor>
Copy the donor's phrasing habits, level of care or sloppiness, and length
({n_words} words). Do NOT copy the donor's content.

More real customers at similar moments (the normal range):
{examples}

Agent's last message:
<agent>{agent}</agent>

Draft (this is WHAT to say; keep its meaning, keep it {behavior_hint}, and keep
every name, number, ID, email and specific requirement exactly. If the draft
asks a question, hedges ("I think", "not sure"), objects, shows a feeling, or
changes plan ("instead", "what about"), your version must do the same):
<draft>{draft}</draft>

Write the message in about {n_words} words ({lo}-{hi} allowed; longer only if
needed to keep the facts). Output only the message."""

COMPRESS_PROMPT = """Rewrite a customer's chat message the way real people type to
support chat: short, plain, only what matters right now.

How this customer writes: {persona}

Real customers at similar moments (note how little they write):
<donor>{donor}</donor>
{examples}

Agent's last message:
<agent>{agent}</agent>

Draft of what the customer means:
<draft>{draft}</draft>

Rules:
- Answer what the agent asked with the bare values. No framing such as "My
  first name is", "The order ID is", "I would like to inform you".
- Drop greetings, explanations, justifications and feelings the agent did not
  ask for, unless the draft's whole point is a complaint or a question.
- Keep every ID, number, email, code and name that the draft gives, exactly.
- Keep yes as yes and no as no. Keep a question a question.
- Fragments, lowercase and missing punctuation are fine when the examples
  show them. Do not add anything that is not in the draft.
- About {n_words} words; fewer is fine, never more than {hi}.
It should stay {behavior_hint}. Output only the message."""

_POLARITY_RE = re.compile(
    r"^\W*(yes|yeah|yep|yup|sure|ok|okay|correct|right|no|nope|nah)\b", re.I
)


def _polarity(text: str) -> Optional[str]:
    m = _POLARITY_RE.search(text or "")
    if not m:
        return None
    return "no" if m.group(1).lower() in ("no", "nope", "nah") else "yes"


_BEHAVIOR_HINT = {
    "question_back": "a question",
    "pushback": "a disagreement or complaint",
    "partial_or_unknown": "an admission that you don't have or know something",
    "lookup_friction": "a request for a moment to find something",
    "terse_ack": "very short",
    "close": "a brief ending",
    "tool_observation": "a casual first-person report of what you see",
}

_DONT_KNOW_RE = re.compile(
    r"\b(i (do not|don'?t|dont) (have|know|remember|recall)|not sure (what|which|of)"
    r"|i'?m not sure|(can'?t|cannot) (find|remember|recall)|no idea"
    r"|would have to check|don'?t have (it|that|them))\b",
    re.I,
)
_STEER_ALIAS = {"lookup_friction": "partial_or_unknown"}

_ROLE_INVERSION_RE = re.compile(
    r"\b(how (can|may) i (help|assist) you|is there anything else i can"
    r"|let me know if you need (any(thing)? )?(further|more|other) (help|assistance)"
    r"|i'?m here to help|happy to assist you|anything else i can (help|assist)"
    r"|let me (check|look into) that for you|thank you for contacting)\b",
    re.I,
)
_ENTITY_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|#?[A-Za-z]*\d[A-Za-z0-9_]{2,}|\d{3,}"
)
_LOOKUP_ID_RES = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),  # email
    re.compile(r"\(?\b\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}\b"),  # phone
    re.compile(r"#\w{3,}"),  # #order ids
    re.compile(r"\b[a-z]+(?:_[a-z]+)+_\d{2,}\b"),  # user ids like mia_li_3668
    re.compile(r"\b(?=[A-Z0-9]{6}\b)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6}\b"),  # 6-char codes
    re.compile(r"\b\d{7,}\b"),  # long numeric ids
)
LOOKUP_MASK_TEXT = "(not in front of you yet)"


def mask_lookup_ids(scenario: str) -> str:
    """Hide lookup identifiers in the scenario's "Known info" section.

    Used only for the opening turn of the single-pass preset: people state why
    they are calling before they read out IDs. Pure Python, no LLM call. If the
    scenario has no "Known info" section the text is returned unchanged.
    """
    m = re.search(r"(?im)^\s*Known info\s*:", scenario or "")
    if not m:
        return scenario
    end = re.search(
        r"(?im)^\s*(Unknown info|Task instructions)\s*:", scenario[m.end() :]
    )
    stop = m.end() + end.start() if end else len(scenario)
    body = scenario[m.end() : stop]
    for rx in _LOOKUP_ID_RES:
        body = rx.sub(LOOKUP_MASK_TEXT, body)
    return scenario[: m.end()] + body + scenario[stop:]


_ID_LIKE_RE = re.compile(r"@|#\w|\b[A-Za-z_]*\d[A-Za-z0-9_]{3,}\b|\b\d{4,}\b")
_STOPWORDS = set(
    "the a an to of and or in on for with is are was be i you my your it this that at as by from "
    "not no yes do does did have has had want need would like can could will if then than".split()
)


def _json_obj(text: Optional[str]) -> dict:
    if not text:
        return {}
    try:
        return json.loads(text[text.index("{") : text.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return {}


def split_control_tokens(text: str) -> tuple[str, list[str]]:
    tokens = [t for t in CONTROL_TOKENS if t in (text or "")]
    body = text or ""
    for t in tokens:
        body = body.replace(t, " ")
    return re.sub(r"\s+", " ", body).strip(), tokens


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9@._]+", " ", s.lower()).strip()


def value_in_text(value: str, text: str) -> bool:
    """True if a slot value is (semantically) present in text.

    Exact normalized containment, or every significant token of the value
    (digits, or words of 4+ letters that are not stopwords) present.
    """
    v, t = _norm(value), _norm(text)
    if not v:
        return False
    if v in t:
        return True
    toks = [
        w
        for w in v.split()
        if (any(c.isdigit() for c in w) or len(w) >= 4) and w not in _STOPWORDS
    ]
    if not toks:
        return False
    tset = set(t.split())
    return all(w in tset for w in toks)


def parrots(reply: str, agent_text: str, n: int = 4, thresh: float = 0.5) -> bool:
    """True if most of a (long) reply's word n-grams are copied from the agent."""
    r = _norm(reply).split()
    a = _norm(agent_text).split()
    if len(r) < 12 or len(a) < n:
        return False
    grams = {tuple(a[i : i + n]) for i in range(len(a) - n + 1)}
    hits = sum(tuple(r[i : i + n]) in grams for i in range(len(r) - n + 1))
    return hits / max(1, len(r) - n + 1) >= thresh


# Communicative acts a rewrite must not strip from the draft (the style layer
# changes HOW something is said, never WHETHER a question, doubt, objection,
# feeling or change of plan is expressed).
_ACT_RES: dict[str, re.Pattern] = {
    "question": re.compile(r"\?"),
    "hedge": re.compile(
        r"\b(i think|not sure|maybe|probably|i believe|i guess|might be|"
        r"(do not|don'?t|dont|can'?t|cannot) (know|remember|recall)|forgot)\b",
        re.I,
    ),
    "feeling": re.compile(
        r"\b(frustrat\w*|annoy\w*|upset|ridiculous|unacceptable|terrible|awful|"
        r"worried|stressed|disappoint\w*|seriously|fed up|angry|ugh)\b",
        re.I,
    ),
    "objection": re.compile(
        r"(can'?t you|exception|waive|not (fair|acceptable|right|good enough)|"
        r"(do not|don'?t) want|supervisor|manager|still (not|no)|already (told|gave|said)|"
        r"(doesn'?t|does not) make sense|that'?s wrong|you'?re wrong)",
        re.I,
    ),
    "pivot": re.compile(
        r"\b(instead|what about|how about|in that case|never ?mind|otherwise|"
        r"let'?s (go with|try|do)|if not)\b",
        re.I,
    ),
}


def lost_act(draft: str, candidate: str) -> Optional[str]:
    """Name of a communicative act present in the draft but gone from candidate."""
    for name, rx in _ACT_RES.items():
        if rx.search(draft) and not rx.search(candidate):
            return name
    return None


def extract_entities(text: str) -> set[str]:
    return {m.lower().lstrip("#").rstrip(".") for m in _ENTITY_RE.findall(text or "")}


def check_candidate(
    candidate: str,
    draft: str,
    ledger: Optional[ScenarioSlotLedger],
    exposed: set[str],
    context_text: str,
    gated: bool = True,
    atomic: bool = False,
) -> Optional[str]:
    """Return a rejection reason, or None if the realization is acceptable.

    Semantic slot retention: every ledger slot (identity or constraint) whose
    value the draft uses must still be present. Hidden slot values and
    identifiers that appear in neither the draft nor the conversation are
    rejected.
    """
    if not candidate.strip():
        return "empty"
    if any(t in candidate for t in CONTROL_TOKENS):
        return "control_token_in_body"
    if _ROLE_INVERSION_RE.search(candidate):
        return "role_inversion"
    if ledger is not None:
        for s in ledger.slots:
            in_draft = value_in_text(s.value, draft)
            if in_draft and not atomic and not value_in_text(s.value, candidate):
                return f"dropped_slot:{s.id}"
            if (
                gated
                and not in_draft
                and s.id not in exposed
                and not s.revealed
                and s.kind == "identity"
                and value_in_text(s.value, candidate)
            ):
                return f"leaked_slot:{s.id}"
    if atomic:
        dp, cp = _polarity(draft), _polarity(candidate)
        if dp and cp and dp != cp:
            return "flipped_polarity"
        if dp == "no" and cp is None and len(draft.split()) <= 3:
            return "flipped_polarity"
    d_ents = extract_entities(draft)
    c_ents = extract_entities(candidate)
    if d_ents - c_ents:
        return "dropped_entity"
    if c_ents - d_ents - extract_entities(context_text):
        return "invented_entity"
    return None


def slot_retention(
    draft: str, final: str, ledger: Optional[ScenarioSlotLedger]
) -> tuple[int, int]:
    """(#slot values used by the draft that survive in final, #used by draft)."""
    if ledger is None:
        return (0, 0)
    used = [s for s in ledger.slots if value_in_text(s.value, draft)]
    return (sum(value_in_text(s.value, final) for s in used), len(used))


def apply_persona_surface(
    text: str, persona: ConversationPersona, rng: random.Random
) -> str:
    """Deterministic surface habits held for the whole conversation."""
    if not text:
        return text

    def lock(p: float) -> bool:
        p = 0.0 if p < 0.2 else 1.0 if p > 0.8 else p
        return rng.random() < p

    out = text
    first = out.split()[0] if out.split() else ""
    if first.isalpha() and not (first.isupper() and len(first) > 1) and first != "I":
        out = (out[0].upper() if lock(persona.starts_upper) else out[0].lower()) + out[
            1:
        ]
    if lock(persona.cap_I):
        out = re.sub(r"\bi\b(?=[ '’]|$)", "I", out)
    else:
        out = re.sub(r"\bI\b(?=[ '’]|$)", "i", out)
    if out[-1:] in ".":
        if not lock(persona.ends_punct):
            out = out.rstrip(".")
    elif out[-1:] not in ".!?" and lock(persona.ends_punct):
        out += "."
    return out


# Surface-habit profiles. Each number is the probability of applying one
# deterministic edit, set so that the simulator's turn-level rate of that habit
# moves to the human rate. "tauusi_calib" is fitted on the TAU-USI calibration
# half only: it uses eleven scalar rates (no text) and is evaluated on the
# other half. It is the second disclosed use of TAU-USI aggregates.
SURFACE_PROFILES: dict[str, dict[str, float]] = {
    "tauusi_calib": {
        "open_greet": 0.69,  # opening turn starts with a greeting: 78% human, 30% sim
        "strip_final_period": 0.40,  # ends with ".": 26% human, 44% sim
        "all_lower": 0.18,  # no capital letters: 27% human, 11% sim
        "start_lower": 0.05,  # lowercase first letter: 33% human, 16% sim
        "strip_commas": 0.15,  # no punctuation at all: 40% human, 27% sim
        "drop_thanks": 0.35,  # thanks: 3.7% human, 8.6% sim (ruler); rollouts need less
        "dash": 0.035,  # turn has a dash: 1.1% human; the edit applies to about a third of turns
        "pushback_scale": 0.55,  # pushback turns in rollouts: 1.5% human, 2.9% sim
        "question_scale": 0.8,  # clarifying questions: 0.45% human, 0.86% sim
        "bare_ack": 0.7,  # "yes please" -> "yes": bare acknowledgements 14.5% human, 7.6% sim
        "bare_ack_terse": 0.35,
        "drop_ok_lead": 0.60,  # starts with ok/okay: 3.7% human, 9.4% sim
        "drop_yes_comma": 0.58,  # "Yes," / "No,": 4.2% human, 10.1% sim
        "expand_contraction": 0.24,  # contractions: 19% human, 27% sim
        "drop_apostrophe": 0.07,
        "curly_apostrophe": 0.25,  # typographic apostrophe: 4.8% of turns human, 0.1% sim
    },
    # The cloned user never writes a dash (0% vs 1.1% of human turns); nothing else is edited.
    "clone_dash": {"dash": 0.035},
}
_EXPAND = {
    "i'm": "I am",
    "i'll": "I will",
    "i'd": "I would",
    "i've": "I have",
    "don't": "do not",
    "can't": "cannot",
    "didn't": "did not",
    "doesn't": "does not",
    "it's": "it is",
    "that's": "that is",
    "won't": "will not",
    "isn't": "is not",
    "wasn't": "was not",
    "haven't": "have not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "what's": "what is",
    "there's": "there is",
}
_CODE_RE = re.compile(r"\d|^[A-Z]{2,}$|@|_")


def apply_surface_profile(
    text: str,
    profile: dict[str, float],
    key: str,
    opening: bool,
    rng: random.Random,
    terse: bool = False,
) -> str:
    """Deterministic surface edits. Conversation-level habits are drawn from
    `key` (stable within a conversation); turn-level ones from `rng`."""
    if not text or not profile:
        return text
    conv = random.Random("surface:" + key)
    trait = {
        k: conv.random() < profile.get(k, 0.0)
        for k in (
            "strip_final_period",
            "all_lower",
            "start_lower",
            "strip_commas",
            "expand_contraction",
            "drop_apostrophe",
            "curly_apostrophe",
        )
    }
    out = text.strip()
    words = out.split()
    m = re.match(r"(?i)^(yes|yeah|yep|no|nope|ok|okay|sure)\b[,.! ]", out + " ")
    if m and not re.search(r"\d|@", out) and "?" not in out:
        if (len(words) <= 4 and rng.random() < profile.get("bare_ack", 0.0)) or (
            terse
            and len(words) <= 7
            and rng.random() < profile.get("bare_ack_terse", 0.0)
        ):
            rest = " ".join(words[1:]).lower()
            # never collapse a turn that negates or redirects after the first word
            if not re.search(
                r"\b(not|but|instead|only|just|except|other|different|second|first|third)\b",
                rest,
            ):
                out = m.group(1)
    if len(out.split()) >= 8 and rng.random() < profile.get("dash", 0.0):
        d = rng.choice([" – ", " — ", " -- "])
        new = re.sub(
            r"(?<=[a-z]),\s+(?=[a-z])|(?<=[a-z])\.\s+(?=[A-Z])", d, out, count=1
        )
        out = new
    if rng.random() < profile.get("drop_thanks", 0.0):
        new = re.sub(
            r"(?i)(^|(?<=[.!?,])\s*|\s+)(thanks|thank you)( so much| very much| a lot)?[.! ]*$",
            "",
            out,
        ).strip()
        new = re.sub(r"(?i)^(thanks|thank you)[.!,]\s+", "", new).strip()
        if len(new.split()) >= 1 and new:
            out = new
    if rng.random() < profile.get("drop_ok_lead", 0.0):
        new = re.sub(r"(?i)^(ok|okay)[,.!]?\s+(?=\S)", "", out)
        if new and new != out:
            out = new[0].upper() + new[1:] if out[0].isupper() else new
    if rng.random() < profile.get("drop_yes_comma", 0.0):
        out = re.sub(r"(?i)^(yes|no),\s+", lambda m: m.group(1) + " ", out)
    if trait["expand_contraction"]:

        def _ex(m):
            w = _EXPAND.get(m.group(0).lower().replace("’", "'"))
            if not w:
                return m.group(0)
            return w[0].upper() + w[1:] if m.group(0)[0].isupper() else w

        out = re.sub(r"\b[A-Za-z]+['’](?:m|ll|d|ve|t|s)\b", _ex, out)
    elif trait["drop_apostrophe"]:
        out = re.sub(r"(?<=[A-Za-z])['’](?=(?:m|ll|d|ve|t|s)\b)", "", out)
    elif trait["curly_apostrophe"]:
        out = out.replace("'", "’")
    if opening and rng.random() < profile.get("open_greet", 0.0):
        if not re.match(
            r"(?i)\W*(hi|hello|hey|good (morning|afternoon|evening))\b", out
        ):
            g = rng.choices(
                ["Hi, ", "Hello, ", "Hi ", "Hi there, ", "Hello. ", "Hey, "],
                [42, 16, 14, 6, 14, 8],
            )[0]
            body = out if out[:2] in ("I ", "I'", "I’") else out[0].lower() + out[1:]
            if g.endswith(". "):
                body = out
            out = g + body
    if trait["strip_commas"]:
        out = re.sub(r",(?=\s)", "", out)
    if trait["strip_final_period"] or trait["strip_commas"]:
        out = re.sub(r"\.\s*$", "", out)
    if trait["all_lower"]:
        out = " ".join(w if _CODE_RE.search(w) else w.lower() for w in out.split(" "))
    elif trait["start_lower"] and out[:2] not in ("I ", "I'", "I’"):
        first = out.split(" ")[0]
        if not _CODE_RE.search(first):
            out = out[0].lower() + out[1:]
    return out or text


_AGENT_WAITING_RE = re.compile(
    r"(would you like|do you want|shall i|should i|can you (please )?(confirm|provide)"
    r"|could you (please )?(confirm|provide)|please (confirm|provide|let me know)"
    r"|\(yes/no\)|\byes or no\b|which (one|option)|to proceed)[^?]*\?",
    re.I,
)
_ANYTHING_ELSE_RE = re.compile(
    r"anything else|further assistance|have a (great|good|nice)", re.I
)


def _trigrams(text: str) -> list[tuple[str, ...]]:
    w = re.findall(r"[a-z0-9']+", (text or "").lower())
    return [tuple(w[i : i + 3]) for i in range(len(w) - 2)]


def clone_guard_reason(
    candidate: str, previous: list[str], agent_text: str
) -> Optional[str]:
    """Why a single-pass turn should be resampled, or None."""
    body, tokens = split_control_tokens(candidate or "")
    if "###STOP###" in tokens:
        tail = (agent_text or "")[-400:]
        if _AGENT_WAITING_RE.search(tail) and not _ANYTHING_ELSE_RE.search(tail):
            return "stop_while_asked"
        return None
    grams = _trigrams(body)
    if len(grams) >= 4:
        seen = {g for p in previous for g in _trigrams(p)}
        if sum(g in seen for g in grams) / len(grams) > 0.6:
            return "repeat"
    return None


def describe_persona(p: ConversationPersona) -> str:
    bits = [
        "usually starts messages with a capital letter"
        if p.starts_upper > 0.6
        else "usually starts messages in lowercase",
        "ends messages with punctuation"
        if p.ends_punct > 0.6
        else "usually leaves off the final period",
        "writes 'I' capitalized" if p.cap_I > 0.6 else "writes 'i' in lowercase",
        "is polite and says thanks"
        if p.polite > 0.4
        else "is matter-of-fact and rarely adds pleasantries",
        f"typical message is about {max(1, p.median_words)} words",
    ]
    return "; ".join(bits) + "."


# ---------------------------------------------------------------------------
# Ledger construction (cached per scenario text)
# ---------------------------------------------------------------------------

_SECTION_RE = re.compile(
    r"^\s*(Persona|Reason for call|Known info|Unknown info|Task instructions):\s*$",
    re.M,
)


def split_scenario_sections(text: str) -> dict[str, str]:
    """Verbatim sections of `str(UserScenario)`; {} for free-text scenarios."""
    out: dict[str, str] = {}
    marks = list(_SECTION_RE.finditer(text or ""))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end() : end]
        body = re.sub(r"^\s*Instructions:\s*$|^\s*Domain:.*$", "", body, flags=re.M)
        out[m.group(1)] = re.sub(r"\n\s*\n+", "\n", body).strip()
    return out


_LEDGER_CACHE: dict[str, dict] = {}
_LEDGER_LOCK = threading.Lock()


def _guess_domain(text: str) -> str:
    m = re.search(r"Domain:\s*(\w+)", text or "")
    if m and m.group(1).lower() in ("airline", "retail", "telecom"):
        return m.group(1).lower()
    low = (text or "").lower()
    if any(w in low for w in ("flight", "reservation", "airline", "cabin")):
        return "airline"
    if any(
        w in low
        for w in ("mobile data", "roaming", "sim card", "mms", "phone plan", "apn")
    ):
        return "telecom"
    return "retail"


def build_ledger(
    scenario: str, llm: str, llm_args: dict, aux: Optional[dict] = None
) -> ScenarioSlotLedger:
    key = hashlib.md5((llm + "\n" + (scenario or "")).encode()).hexdigest()
    with _LEDGER_LOCK:
        cached = _LEDGER_CACHE.get(key)
    if cached is None:
        args = {k: v for k, v in llm_args.items() if k not in ("temperature",)}
        args.update(aux or {})
        # The ledger is long JSON: a short reply limit meant for chat turns
        # would truncate it and silently disable planning.
        if args.get("max_tokens") is not None:
            args["max_tokens"] = max(int(args["max_tokens"]), 1500)
        reply = generate(
            model=llm,
            messages=[
                UserMessage(
                    role="user", content=LEDGER_PROMPT.format(scenario=scenario)
                )
            ],
            call_name="calibrated_user_ledger",
            temperature=0.0,
            **args,
        )
        cached = _json_obj(reply.content)
        if cached.get("goals") or cached.get("slots"):
            with _LEDGER_LOCK:
                _LEDGER_CACHE[key] = cached
        else:
            logger.warning("Ledger parse returned no goals or slots; not cached")
    try:
        goals = [
            LedgerGoal(id=str(g["id"]), summary=str(g["summary"]))
            for g in cached.get("goals", [])
        ]
        slots = [
            LedgerSlot(
                id=str(s["id"]),
                name=str(s["name"]),
                value=str(s["value"]),
                kind=(
                    "constraint"
                    if s.get("kind") == "constraint"
                    and not _ID_LIKE_RE.search(str(s["value"]))
                    else "identity"
                ),
                goal=s.get("goal"),
            )
            for s in cached.get("slots", [])
            if str(s.get("value", "")).strip()
        ]
        dom = cached.get("domain")
        sec = split_scenario_sections(scenario)
        return ScenarioSlotLedger(
            domain=dom
            if dom in ("airline", "retail", "telecom")
            else _guess_domain(scenario),
            opening_problem=str(cached.get("opening_problem", "")),
            persona_notes=str(cached.get("persona_notes", "")),
            goals=goals,
            slots=slots,
            unknown=[str(u) for u in cached.get("unknown", [])],
            rules=[str(r) for r in cached.get("rules", [])],
            raw_persona=sec.get("Persona", ""),
            raw_reason=sec.get("Reason for call", ""),
            raw_unknown=sec.get("Unknown info", ""),
            raw_task_instructions=sec.get("Task instructions", ""),
        )
    except (KeyError, TypeError, ValueError) as e:
        logger.warning(f"Ledger parse failed ({e}); falling back to ungated scenario")
        return ScenarioSlotLedger(domain=_guess_domain(scenario))


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


@dataclass
class TurnTrace:
    turn: int = 0
    agent_act: Optional[str] = None
    behavior: Optional[str] = None
    exposed: Optional[list] = None
    n_requested: int = 0
    draft: Optional[str] = None
    final: Optional[str] = None
    realized: bool = False
    repaired: bool = False
    note: str = ""
    verified: Optional[bool] = None  # did the draft do the scheduled behavior
    verify_retries: int = 0
    reject_reasons: Optional[list] = None
    slots_used: int = 0
    slots_kept: int = 0
    persona: Optional[str] = None


def _sum_cost(*costs: Optional[float]) -> Optional[float]:
    vals = [c for c in costs if c is not None]
    return sum(vals) if vals else None


class CalibratedUserSimulator(UserSimulator[CalibratedUserState]):
    """`UserSimulator` with slot-ledger behavior gating and a persistent persona."""

    def __init__(
        self,
        llm: str,
        instructions: Optional[str] = None,
        tools: Optional[list[Tool]] = None,
        llm_args: Optional[dict] = None,
        persona_config: Optional[PersonaConfig] = None,
        global_guidelines_override: Optional[str] = None,
        calibration: Optional[dict[str, Any] | CalibrationConfig] = None,
    ):
        llm_args = dict(llm_args or {})
        overrides = llm_args.pop("calibration", None)
        if isinstance(calibration, CalibrationConfig):
            self.calibration = calibration
        else:
            merged = dict(overrides or {})
            merged.update(calibration or {})
            self.calibration = CalibrationConfig.resolve(merged)
        super().__init__(
            llm=llm,
            instructions=instructions,
            tools=tools,
            llm_args=llm_args,
            persona_config=persona_config,
            global_guidelines_override=global_guidelines_override,
        )

    # -- state ---------------------------------------------------------------

    def get_init_state(
        self, message_history: Optional[list[Message]] = None
    ) -> CalibratedUserState:
        message_history = list(message_history or [])
        assert all(is_valid_user_history_message(m) for m in message_history), (
            "Invalid user message history. User messages must be of type UserMessage, AssistantMessage, or ToolMessage to User."
        )
        cfg = self.calibration
        seed = cfg.seed + int(self.llm_args.get("seed") or 0)
        conv_seed = int(
            hashlib.md5(f"{seed}:{self.instructions}".encode()).hexdigest()[:8], 16
        )
        state = CalibratedUserState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=message_history,
            seed=conv_seed,
        )
        rng = random.Random(conv_seed)
        domain = _guess_domain(self.instructions or "")
        if cfg.ledger:
            state.ledger = build_ledger(
                self.instructions or "",
                cfg.aux_llm or self.llm,
                {} if cfg.aux_llm else self.llm_args,
                cfg.aux_llm_args,
            )
            domain = state.ledger.domain
            # Teacher-forced histories: mark what earlier user turns already gave.
            prior = " ".join(
                m.content or "" for m in message_history if isinstance(m, UserMessage)
            )
            for s in state.ledger.slots:
                if prior and value_in_text(s.value, prior):
                    s.revealed = True
        if cfg.persona:
            if state.ledger is None and not cfg.guard_ledger:
                state.guard = ScenarioSlotLedger(domain=domain)
            elif state.ledger is None:
                state.guard = build_ledger(
                    self.instructions or "",
                    cfg.aux_llm or self.llm,
                    {} if cfg.aux_llm else self.llm_args,
                    cfg.aux_llm_args,
                )
                domain = state.guard.domain
            state.persona = get_bank().sample_persona(domain, rng)
        state.turn = sum(isinstance(m, UserMessage) for m in message_history)
        return state

    @staticmethod
    def _ingest(message: ValidUserInputMessage, state: UserState) -> None:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        elif isinstance(message, ToolMessage):
            state.messages.append(message)
        elif message.has_content() or message.is_tool_call():
            state.messages.append(message)

    @staticmethod
    def _last_agent_text(state: UserState) -> str:
        for m in reversed(state.messages):
            if isinstance(m, AssistantMessage) and m.content:
                return m.content
            if isinstance(m, UserMessage):
                break
        return ""

    @staticmethod
    def _history_text(state: UserState, n: int = 8) -> str:
        lines = []
        for m in state.messages[-n:]:
            if isinstance(m, UserMessage) and m.content:
                lines.append(f"Customer: {m.content[:300]}")
            elif isinstance(m, AssistantMessage) and m.content:
                lines.append(f"Agent: {m.content[:300]}")
            elif isinstance(m, ToolMessage):
                lines.append(f"(customer's device shows: {(m.content or '')[:200]})")
        return "\n".join(lines) or "(start of conversation)"

    def _llm(self, messages: list, call_name: str, **overrides) -> AssistantMessage:
        cfg = self.calibration
        base = {} if cfg.aux_llm else self.llm_args
        args = {**base, **(cfg.aux_llm_args or {}), **overrides}
        return generate(
            model=cfg.aux_llm or self.llm,
            messages=messages,
            call_name=call_name,
            **args,
        )

    # -- behavior layer ------------------------------------------------------

    def _control(
        self, state: CalibratedUserState, agent_text: str
    ) -> tuple[dict, Optional[float]]:
        led = state.ledger
        reply = self._llm(
            [
                UserMessage(
                    role="user",
                    content=CONTROLLER_PROMPT.format(
                        goals="\n".join(f"- {g.id}: {g.summary}" for g in led.goals)
                        or "(none listed)",
                        slots="\n".join(
                            f"- {s.id}: {s.name} [{s.kind}]" for s in led.slots
                        )
                        or "(none)",
                        unknown="; ".join(led.unknown) or "(nothing listed)",
                        history=self._history_text(state),
                        agent=agent_text[:1500],
                    ),
                )
            ],
            "calibrated_user_controller",
            temperature=0.0,
        )
        return _json_obj(reply.content), reply.cost

    def _plan(
        self, state: CalibratedUserState, ctrl: dict, rng: random.Random
    ) -> TurnPlan:
        cfg, led = self.calibration, state.ledger
        last = state.messages[-1] if state.messages else None
        act = ctrl.get("agent_act") if ctrl.get("agent_act") in AGENT_ACTS else "other"
        for gid, st in (ctrl.get("goal_status") or {}).items():
            g = next((g for g in led.goals if g.id == gid), None)
            if g and st in ("pending", "active", "resolved", "refused"):
                g.status = st

        if isinstance(last, ToolMessage):
            return TurnPlan(agent_act="tool_result", behavior="tool_observation")

        if state.turn == 0 and not any(
            isinstance(m, UserMessage) for m in state.messages
        ):
            plan = TurnPlan(agent_act="greeting", behavior="opening")
            ident = [s for s in led.slots if s.kind == "identity"]
            if ident and rng.random() < cfg.opening_over_answer_rate:
                plan.behavior, plan.expose = "over_answer", [rng.choice(ident).id]
            g = led.active_goal()
            if g:
                g.status = "active"
            return plan

        requested = [s for s in (led.slot(i) for i in ctrl.get("requested") or []) if s]
        missing = bool(ctrl.get("requested_missing"))
        plan = TurnPlan(agent_act=act, n_requested=len(requested) + int(missing))

        if (requested or missing) and act not in ("ask_info", "greeting", "other"):
            # Options / confirmations / results: people mostly pick or
            # acknowledge. Keep the facts available, sample the behavior below.
            plan.expose = [s.id for s in requested]
            requested, missing = [], False
        if requested or missing:
            # Slots held from an earlier multi-question turn come out when re-asked.
            if len(requested) >= 2 and not any(s.held for s in requested):
                if rng.random() >= cfg.multi_q_full_rate:
                    keep = rng.randint(1, len(requested) - 1)
                    rng.shuffle(requested)
                    for s in requested[keep:]:
                        s.held = True
                    requested = requested[:keep]
                    plan.note = "partial_multi_question"
            long_code = [
                s
                for s in requested
                if not s.friction_done
                and not s.revealed
                and len(re.sub(r"\W", "", s.value)) >= 8
                and any(c.isdigit() for c in s.value)
            ]
            if long_code and rng.random() < cfg.lookup_friction:
                long_code[0].friction_done = True
                plan.behavior = "lookup_friction"
                return plan
            plan.expose = [s.id for s in requested]
            if missing and not requested:
                plan.behavior = "partial_or_unknown"
                if True:
                    fallback = [
                        s for s in led.slots if s.kind == "identity" and not s.revealed
                    ]
                    if fallback:
                        plan.expose = [fallback[0].id]
            else:
                plan.behavior = (
                    "over_answer"
                    if plan.note == "" and rng.random() < 0.1
                    else "answer_exact"
                )
            for s in requested:
                s.held = False
            return plan

        # No information requested: sample what a person does at this moment.
        dist = dict(get_bank().behavior_dist(led.domain, act))
        pending = [g for g in led.goals if g.status in ("pending", "active")]
        nxt = next((g for g in led.goals if g.status == "pending"), None)
        refused = [g for g in led.goals if g.status == "refused" and not g.pushed_back]
        for b in (
            "opening",
            "partial_or_unknown",
            "lookup_friction",
            "tool_observation",
            "over_answer",
            "answer_exact",
        ):
            dist.pop(b, None)
        if act == "ask_info":
            dist = {"answer_exact": 6, "question_back": 1, "terse_ack": 1}
        if not nxt:
            dist.pop("new_request", None)
        if not refused:
            dist.pop("pushback", None)
        if pending:
            dist.pop("close", None)
        if led.all_done() or (not led.goals and act == "wrap_up"):
            plan.behavior = "pushback" if refused and rng.random() < 0.5 else "close"
        elif act == "wrap_up" and nxt:
            plan.behavior = "new_request"
        elif not dist:
            plan.behavior = "terse_ack"
        else:
            prof = SURFACE_PROFILES.get(self.calibration.surface_profile or "") or {}
            for b, key in (
                ("pushback", "pushback_scale"),
                ("question_back", "question_scale"),
            ):
                if b in dist and key in prof:
                    dist[b] = dist[b] * prof[key]
            plan.behavior = rng.choices(list(dist), weights=list(dist.values()))[0]
        # A terse "yes" to an offered hand-off ends the chat with goals undone;
        # people with open requests say what they still need instead.
        agent_text = getattr(last, "content", None) or ""
        if (
            plan.behavior in ("terse_ack", "close")
            and pending
            and _HANDOFF_OFFER_RE.search(agent_text)
        ):
            plan.behavior, plan.note = "pushback", "decline_handoff"
        if plan.behavior == "pushback":
            for g in refused:
                g.pushed_back = True
        if plan.behavior == "new_request" and nxt:
            nxt.status = "active"
        return plan

    def _scenario_view(
        self,
        state: CalibratedUserState,
        plan: TurnPlan,
        open_all: bool = False,
        strict: bool = False,
    ) -> str:
        """The gated scenario the drafting LLM sees this turn.

        What the customer WANTS (goals, requirements, task instructions) is
        shown verbatim after the opening; what the customer HAS on file
        (identity / lookup facts) is gated by `plan.expose`. `open_all` lifts
        the gate (used to repair a draft that wrongly claimed not to know).
        """
        led = state.ledger
        exposed = set(plan.expose)
        opening = plan.behavior == "opening"
        lines = ["You are the customer in this chat. You are never the agent."]
        if led.raw_persona or led.persona_notes:
            lines.append(f"About you:\n{led.raw_persona or led.persona_notes}")
        active = led.active_goal()
        if opening:
            lines.append(f"What you want: {led.opening_problem}")
        elif led.raw_reason:
            lines.append(f"Why you are contacting support:\n{led.raw_reason}")
        else:
            for g in led.goals:
                tag = {
                    "resolved": " (done)",
                    "refused": " (agent could not do it)",
                }.get(g.status, "")
                lines.append(f"You want: {g.summary}{tag}")
            cons = [s for s in led.slots if s.kind == "constraint"]
            if cons:
                lines.append(
                    "Your requirements:\n"
                    + "\n".join(f"\t- {s.name}: {s.value}" for s in cons)
                )
        if not opening and active is not None and len(led.goals) > 1:
            lines.append(f"Focus now on: {active.summary}")
        ident = [s for s in led.slots if s.kind == "identity"]
        told = [s for s in ident if s.revealed and s.id not in exposed]
        if told:
            lines.append(
                "You already told the agent:\n"
                + "\n".join(f"\t- {s.name}: {s.value}" for s in told)
            )
        if open_all:
            share = [s for s in ident if not s.revealed]
        else:
            share = [s for s in ident if s.id in exposed]
        lines.append(
            "Details you have in front of you right now:\n"
            + (
                "\n".join(f"\t- {s.name}: {s.value}" for s in share)
                if share
                else "\t(none)"
            )
        )
        unknown = led.raw_unknown or "; ".join(led.unknown)
        if unknown:
            lines.append(f"You do not know / remember:\n{unknown}")
        if led.raw_task_instructions:
            lines.append(f"Instructions you follow:\n{led.raw_task_instructions}")
        elif led.rules:
            lines.append(
                "Instructions you follow:\n" + "\n".join(f"\t- {r}" for r in led.rules)
            )
        if not open_all:
            lines.append("Any other account detail is not in front of you right now.")
        head = "THIS TURN (do exactly this and nothing else)" if strict else "THIS TURN"
        if strict and plan.feedback:
            head = f"{plan.feedback}\n{head}"
        directive = BEHAVIORS[plan.behavior]
        if plan.note == "decline_handoff":
            directive = (
                "The agent is offering to hand you off or stop. Do not accept "
                "yet (unless your instructions say to): say briefly what you "
                "still need them to do."
            )
        lines.append(f"\n{head}: {directive}")
        return "\n".join(lines)

    def _draft_system_prompt(
        self,
        state: CalibratedUserState,
        plan: Optional[TurnPlan],
        open_all: bool = False,
        strict: bool = False,
    ) -> str:
        if (
            plan is None
            or state.ledger is None
            or not (state.ledger.goals or state.ledger.slots)
        ):
            return self.system_prompt  # ungated (style-only arm or ledger fallback)
        return build_user_system_prompt(
            self._scenario_view(state, plan, open_all=open_all, strict=strict),
            persona_config=self.persona_config,
            mode=self.simulation_mode,
            guidelines=self.global_simulation_guidelines,
        )

    def _verify(
        self, plan: TurnPlan, agent_text: str, content: str
    ) -> tuple[bool, Optional[float]]:
        body, tokens = split_control_tokens(content)
        if plan.behavior == "close":
            return (bool(tokens), None)
        if plan.behavior in ("opening", "tool_observation") or not body:
            return (True, None)
        reply = self._llm(
            [
                UserMessage(
                    role="user",
                    content=VERIFY_PROMPT.format(
                        agent=agent_text[:800],
                        reply=body[:600],
                    ),
                )
            ],
            "calibrated_user_verify",
            temperature=0.0,
        )
        j = _json_obj(reply.content)
        kind = j.get("kind")
        if kind not in _KIND_WORDS:  # unparseable: fall back to a yes/no field
            return (bool(j.get("follows", True)), reply.cost)
        ok = kind == plan.behavior or kind in _VERIFY_OK.get(plan.behavior, set())
        if plan.behavior == "answer_exact" and plan.note == "partial_multi_question":
            ok = kind in ("answer_exact", "partial_or_unknown")
        if not ok:
            plan.feedback = (
                f"Your last attempt {_KIND_WORDS[kind]}. That is wrong for this "
                "turn. Do only what THIS TURN says."
            )
        return (ok, reply.cost)

    # -- style layer ---------------------------------------------------------

    def _realize(
        self,
        state: CalibratedUserState,
        plan: Optional[TurnPlan],
        agent_text: str,
        draft_body: str,
        rng: random.Random,
        trace: TurnTrace,
    ) -> tuple[str, list[Optional[float]]]:
        persona, bank = state.persona, get_bank()
        led_any = state.ledger or state.guard
        domain = led_any.domain if led_any else _guess_domain(self.instructions or "")
        behavior = plan.behavior if plan else "answer_exact"
        act = plan.agent_act if plan else "other"
        lo, hi = bank.length_bounds(
            domain,
            behavior
            if behavior
            in ("question_back", "pushback", "partial_or_unknown", "terse_ack", "close")
            else "answer_exact",
        )
        n_draft = len(draft_body.split())
        hi = (
            max(hi, min(n_draft, hi * 2))
            if behavior in ("answer_exact", "over_answer", "opening", "new_request")
            else hi
        )
        exposed = set(plan.expose) if plan else set()
        context = (
            (self.instructions or "")
            + " "
            + " ".join(getattr(m, "content", None) or "" for m in state.messages)
        )
        costs: list[Optional[float]] = []
        reasons: list[str] = []
        keep_hint = ""
        backup: Optional[str] = None
        fit = self.calibration.realize_mode == "fit"
        for _ in range(self.calibration.realize_tries + (1 if fit else 0)):
            ex = bank.exemplars(
                domain,
                act,
                behavior if behavior in BEHAVIORS else "answer_exact",
                agent_text,
                5,
                rng,
            )
            donor = ex[0]["human"] if ex else draft_body
            n_words = min(max(lo, len(donor.split())), max(hi, lo + 1))
            if self.calibration.realize_mode == "fit":
                # a long draft carries several facts: do not squeeze it into a
                # short donor's length (that drops slots and forces a fallback)
                n_words = max(n_words, min(max(hi, lo + 1), round(0.6 * n_draft)))
            examples = (
                "\n".join(f"- {e['human'][:200]!r}" for e in ex[1:]) or "- (none)"
            )
            cfg = self.calibration
            if cfg.humanizer_llm:
                reply = generate(
                    model=cfg.humanizer_llm,
                    messages=[
                        SystemMessage(
                            role="system",
                            content=HUMANIZER_SYSTEM_C
                            if cfg.realize_mode == "compress"
                            else HUMANIZER_SYSTEM,
                        ),
                        UserMessage(
                            role="user",
                            content=humanizer_user_prompt(agent_text, draft_body),
                        ),
                    ],
                    call_name="calibrated_user_humanizer",
                    **{"temperature": 0.7, **(cfg.humanizer_llm_args or {})},
                )
            else:
                reply = self._prompt_realize(
                    persona,
                    donor,
                    n_words,
                    examples,
                    agent_text,
                    draft_body + keep_hint,
                    behavior,
                    lo,
                    hi,
                )
            costs.append(reply.cost)
            cand = re.sub(r"\s+", " ", (reply.content or "")).strip().strip("\"'")
            reason = check_candidate(
                cand,
                draft_body,
                state.ledger or state.guard,
                exposed,
                context,
                gated=state.ledger is not None,
                atomic=cfg.guard_mode == "atomic",
            )
            if reason is None:
                lost = lost_act(draft_body, cand)
                if lost and cfg.guard_mode == "atomic" and lost != "question":
                    lost = None
                if lost:
                    reason = f"lost_{lost}"
            if reason is None and len(cand.split()) > 2 * max(hi, n_draft) + 4:
                reason = "too_long"
            if reason is None:
                trace.realized = True
                trace.reject_reasons = reasons or None
                if self.calibration.humanizer_llm:
                    return self._surface(cand, state, behavior, rng), costs
                return (
                    self._surface(
                        apply_persona_surface(cand, persona, rng), state, behavior, rng
                    ),
                    costs,
                )
            reasons.append(reason)
            if fit:
                led = state.ledger or state.guard
                if reason.startswith("dropped_slot:") and led is not None:
                    sl = led.slot(reason.split(":", 1)[1])
                    if sl is not None:
                        keep_hint += f"\n(must still mention: {sl.value})"
                elif reason == "lost_question":
                    keep_hint = keep_hint or "\n(this must stay a question)"
                # a rewrite that keeps every identifier and the question is a
                # better last resort than the unrewritten draft
                if (
                    backup is None
                    and check_candidate(
                        cand,
                        draft_body,
                        led,
                        exposed,
                        context,
                        gated=state.ledger is not None,
                        atomic=True,
                    )
                    is None
                    and lost_act(draft_body, cand) != "question"
                ):
                    backup = cand
        trace.reject_reasons = reasons
        if backup is not None:
            trace.realized = True
            if self.calibration.humanizer_llm:
                return self._surface(backup, state, behavior, rng), costs
            return (
                self._surface(
                    apply_persona_surface(backup, persona, rng), state, behavior, rng
                ),
                costs,
            )
        if self.calibration.humanizer_llm:
            return self._surface(draft_body, state, behavior, rng), costs
        return (
            self._surface(
                apply_persona_surface(draft_body, persona, rng), state, behavior, rng
            ),
            costs,
        )

    def _surface(self, text: str, state, behavior: str, rng: random.Random) -> str:
        prof = SURFACE_PROFILES.get(self.calibration.surface_profile or "")
        if not prof:
            return text
        key = f"{self.calibration.seed}:{(self.instructions or '')[:400]}"
        return apply_surface_profile(
            text, prof, key, behavior == "opening", rng, terse=behavior == "terse_ack"
        )

    def _prompt_realize(
        self,
        persona,
        donor,
        n_words,
        examples,
        agent_text,
        draft_body,
        behavior,
        lo,
        hi,
    ) -> AssistantMessage:
        """Prompt-based realizer: rewrite the draft in a sampled donor's style."""
        return self._llm(
            [
                UserMessage(
                    role="user",
                    content=(
                        COMPRESS_PROMPT
                        if self.calibration.realize_mode == "compress"
                        else REALIZE_PROMPT
                    ).format(
                        persona=describe_persona(persona),
                        donor=donor[:300],
                        n_words=n_words,
                        examples=examples,
                        agent=agent_text[:600] or "(conversation start)",
                        draft=draft_body[:900],
                        behavior_hint=_BEHAVIOR_HINT.get(
                            behavior, "the same kind of reply"
                        ),
                        lo=lo,
                        hi=max(lo + 1, hi),
                    ),
                )
            ],
            "calibrated_user_realizer",
            temperature=0.9,
        )

    # -- main entry ----------------------------------------------------------

    def _generate_next_message(
        self, message: ValidUserInputMessage, state: CalibratedUserState
    ) -> UserMessage:
        if isinstance(message, AssistantMessage) and message.is_audio:
            raise ValueError("CalibratedUserSimulator is text-only.")
        self._ingest(message, state)
        cfg = self.calibration
        if not (cfg.ledger or cfg.persona):
            return self._stock_turn(state)

        rng = random.Random(f"{state.seed}:{state.turn}")
        trace = TurnTrace(turn=state.turn)
        agent_text = self._last_agent_text(state)
        costs: list[Optional[float]] = []

        plan: Optional[TurnPlan] = None
        if (
            cfg.ledger
            and state.ledger is not None
            and (state.ledger.goals or state.ledger.slots)
        ):
            ctrl: dict = {}
            first = state.turn == 0 and not any(
                isinstance(m, UserMessage) for m in state.messages
            )
            if not first and not isinstance(state.messages[-1], ToolMessage):
                ctrl, c = self._control(state, agent_text)
                costs.append(c)
            plan = self._plan(state, ctrl, rng)
            trace.agent_act, trace.behavior = plan.agent_act, plan.behavior
            trace.exposed, trace.n_requested = list(plan.expose), plan.n_requested
            trace.note = plan.note
        elif isinstance(state.messages[-1], ToolMessage):
            plan = TurnPlan(agent_act="tool_result", behavior="tool_observation")
            trace.behavior = plan.behavior

        gated = (
            plan is not None
            and state.ledger is not None
            and bool(state.ledger.goals or state.ledger.slots)
        )
        # Per-turn state goes in the system prompt; nothing follows the history.
        sys_msg = SystemMessage(
            role="system", content=self._draft_system_prompt(state, plan)
        )
        draft_args = dict(self.llm_args)
        if cfg.steer_alpha and plan is not None:
            draft_args["extra_body"] = {
                **(draft_args.get("extra_body") or {}),
                "steer": {
                    "behavior": _STEER_ALIAS.get(plan.behavior, plan.behavior),
                    "alpha": cfg.steer_alpha,
                },
            }
        planned = generate(
            model=self.llm,
            messages=[sys_msg] + state.flip_roles(),
            tools=self.tools,
            call_name="calibrated_user_draft",
            **draft_args,
        )
        costs.append(planned.cost)
        content = planned.content
        # Repair 1: a gated draft that claims not to have something, when the
        # plan was not "don't know", is redone once with every detail on hand.
        # Repair 2: a draft that parrots the agent's message (role confusion) is
        # redone once from the stock prompt.
        if gated and content and not planned.tool_calls:
            redo_prompt = None
            if plan.behavior not in (
                "partial_or_unknown",
                "lookup_friction",
            ) and _DONT_KNOW_RE.search(content):
                redo_prompt = self._draft_system_prompt(state, plan, open_all=True)
            elif parrots(content, agent_text):
                redo_prompt = self.system_prompt
            elif _ROLE_INVERSION_RE.search(content or ""):
                # the draft speaks as the agent: redo with the role anchor
                redo_prompt = (
                    self.system_prompt
                    + "\n\nYou are the customer in this chat. Never speak as the"
                    " agent or offer help."
                )
            if redo_prompt is not None:
                planned = generate(
                    model=self.llm,
                    messages=[SystemMessage(role="system", content=redo_prompt)]
                    + state.flip_roles(),
                    tools=self.tools,
                    call_name="calibrated_user_draft",
                    **draft_args,
                )
                costs.append(planned.cost)
                content = planned.content
                trace.repaired = True
        # Verify-and-retry: check the draft did the scheduled behavior; if not,
        # redo it (up to `verify_tries`) with the directive marked as strict.
        if gated and cfg.verify_behavior and content and not planned.tool_calls:
            for _ in range(cfg.verify_tries + 1):
                ok, vcost = self._verify(plan, agent_text, content)
                costs.append(vcost)
                trace.verified = ok
                if ok or trace.verify_retries >= cfg.verify_tries:
                    break
                trace.verify_retries += 1
                planned2 = generate(
                    model=self.llm,
                    messages=[
                        SystemMessage(
                            role="system",
                            content=self._draft_system_prompt(state, plan, strict=True),
                        )
                    ]
                    + state.flip_roles(),
                    tools=self.tools,
                    call_name="calibrated_user_draft",
                    **draft_args,
                )
                costs.append(planned2.cost)
                if planned2.tool_calls or not planned2.content:
                    break
                planned, content = planned2, planned2.content
        trace.draft = content

        if state.ledger is not None and plan is not None and content:
            for s in state.ledger.slots:
                if value_in_text(s.value, content):
                    s.revealed = True

        if (
            cfg.persona
            and state.persona is not None
            and not planned.tool_calls
            and content
        ):
            body, tokens = split_control_tokens(content)
            if body:
                final, rcosts = self._realize(state, plan, agent_text, body, rng, trace)
                costs.extend(rcosts)
                kept, used = slot_retention(body, final, state.ledger or state.guard)
                trace.slots_used, trace.slots_kept = used, kept
                content = " ".join([final, *tokens]).strip()
            trace.persona = state.persona.source_conv

        if cfg.surface_profile and content and _ROLE_INVERSION_RE.search(content):
            # last line of defence: the customer never offers help to the agent
            body, tokens = split_control_tokens(content)
            keep = [
                x
                for x in re.split(r"(?<=[.!?])\s+", body)
                if not _ROLE_INVERSION_RE.search(x)
            ]
            content = " ".join([" ".join(keep).strip() or "Okay", *tokens]).strip()
            trace.note = (
                trace.note + " " if trace.note else ""
            ) + "role_inversion_scrubbed"
        trace.final = content
        state.turn += 1
        raw = dict(planned.raw_data or {}) if planned.raw_data else {}
        if cfg.record_trace:
            raw["calibrated_user"] = {"preset": cfg.preset, "turn": asdict(trace)}
        user_message = UserMessage(
            role="user",
            content=content,
            cost=_sum_cost(*costs),
            usage=planned.usage,
            raw_data=raw or None,
        )
        if planned.tool_calls is not None:
            user_message.tool_calls = [
                ToolCall(
                    id=tc.id, name=tc.name, arguments=tc.arguments, requestor="user"
                )
                for tc in planned.tool_calls
            ]
        return user_message

    def _stock_turn(self, state: CalibratedUserState) -> UserMessage:
        """Preset `off`: byte-identical prompt and call to `UserSimulator`."""
        system_messages = state.system_messages
        cfg = self.calibration
        opening = not any(isinstance(m, UserMessage) for m in state.messages)
        if cfg.lookup_mask and opening:
            rng = random.Random(state.seed)
            if rng.random() >= cfg.opening_over_answer_rate:
                system_messages = [
                    SystemMessage(
                        role="system",
                        content=build_user_system_prompt(
                            mask_lookup_ids(self.instructions or ""),
                            persona_config=self.persona_config,
                            mode=self.simulation_mode,
                            guidelines=self.global_simulation_guidelines,
                        ),
                    )
                ]
        reply = generate(
            model=self.llm,
            messages=system_messages + state.flip_roles(),
            tools=self.tools,
            call_name="user_simulator_response",
            **self.llm_args,
        )
        if cfg.clone_guards and reply.tool_calls is None:
            prev = [
                m.content
                for m in state.messages
                if isinstance(m, UserMessage) and m.content
            ]
            agent_text = self._last_agent_text(state)
            seen = {g for t in prev for g in _trigrams(t)}

            def _overlap(text: str) -> float:
                grams = _trigrams(split_control_tokens(text or "")[0])
                return sum(g in seen for g in grams) / max(1, len(grams))

            best = None
            for attempt in range(max(1, cfg.clone_guard_tries)):
                why = clone_guard_reason(reply.content or "", prev, agent_text)
                if why is None:
                    best = None
                    break
                if why == "repeat":
                    ov = _overlap(reply.content or "")
                    if best is None or ov < best[0]:
                        best = (ov, reply)
                args = dict(self.llm_args or {})
                args["temperature"] = min(
                    1.2, float(args.get("temperature", 0.7)) + 0.3
                )
                reply = generate(
                    model=self.llm,
                    messages=system_messages + state.flip_roles(),
                    tools=self.tools,
                    call_name=f"user_simulator_response_retry_{why}",
                    **args,
                )
            if best is not None:
                if (
                    clone_guard_reason(reply.content or "", prev, agent_text)
                    == "repeat"
                ):
                    if best[0] < _overlap(reply.content or ""):
                        reply = best[1]
        if (
            cfg.surface_profile
            and reply.tool_calls is None
            and reply.content
            and "###" not in reply.content
        ):
            n_user = sum(isinstance(m, UserMessage) for m in state.messages)
            reply.content = self._surface(
                reply.content,
                state,
                "opening" if opening else "",
                random.Random(f"{cfg.seed}:{n_user}:{(self.instructions or '')[:200]}"),
            )
        msg = UserMessage(
            role="user",
            content=reply.content,
            cost=reply.cost,
            usage=reply.usage,
            raw_data=reply.raw_data,
        )
        if reply.tool_calls is not None:
            msg.tool_calls = [
                ToolCall(
                    id=tc.id, name=tc.name, arguments=tc.arguments, requestor="user"
                )
                for tc in reply.tool_calls
            ]
        return msg


@lru_cache(maxsize=1)
def bank_summary() -> dict:
    """Small summary of the loaded calibration bank (for diagnostics)."""
    b = get_bank()
    return {
        "rows": len(b.rows),
        "personas": {d: len(v) for d, v in b.personas.items()},
        "cells": len(b.cells),
    }
