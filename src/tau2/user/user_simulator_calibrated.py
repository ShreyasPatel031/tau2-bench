"""Calibrated, model-invariant half-duplex user simulator.

`CalibratedUserSimulator` keeps the stock `UserSimulator` contract (same prompt,
same scenario, same tools, same control tokens) and adds three optional layers
that target the state-conditional Human-vs-Sim gaps measured in
`src/experiments/user_fidelity/`:

1. **Dialogue-State Controller** (`controller`): classifies the latest agent
   turn (opening, single/multi question, confirmation, tool result, agent error
   or refusal, floor grant) and injects a short, ephemeral turn directive into
   the scenario-aware generation. Directives are never stored in the history.
2. **Scenario-Blind Realizer** (`realizer`): rewrites the scenario-aware draft
   into human surface style *without* seeing the scenario, so style priors can
   not leak unrevealed scenario details. Tool calls and control tokens bypass
   the realizer untouched.
3. **Best-of-k Anchor Reranker** (`rerank_k`): proposes `k` candidates and
   keeps the one closest to delexicalized human anchor turns (and farthest from
   default-simulator anchors) under any configured embedding model. Guards
   reject candidates that drop or invent entities, change control tokens, or
   slip into the assistant role; the draft is the fallback.

Configuration is passed through `--user-llm-args` under the `calibration` key,
e.g. `--user-llm-args '{"calibration": {"preset": "A"}}'`, or through the
`TAU2_CALIBRATED_USER_CONFIG` environment variable (JSON). Presets:

* ``A``: controller + realizer, ``k=1``
* ``B``: no controller, no realizer, ``k`` sampled full drafts reranked
* ``C``: controller + realizer, ``k`` realizations reranked (default)
* ``controller_only``: controller alone (cheapest; one LLM call per turn)
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Literal, Optional, Sequence

from loguru import logger

from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.persona import PersonaConfig
from tau2.environment.tool import Tool
from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_base import (
    OUT_OF_SCOPE,
    STOP,
    TRANSFER,
    UserState,
    ValidUserInputMessage,
)
from tau2.utils.llm_utils import generate

CONFIG_ENV_VAR = "TAU2_CALIBRATED_USER_CONFIG"
CONTROL_TOKENS = (STOP, TRANSFER, OUT_OF_SCOPE)

DialogueStateLabel = Literal[
    "opening",
    "tool_result",
    "agent_error",
    "floor_grant",
    "confirmation",
    "multi_question",
    "single_question",
    "statement",
]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict[str, Any]] = {
    "A": {"controller": True, "realizer": True, "rerank_k": 1},
    "B": {"controller": False, "realizer": False, "rerank_k": 4},
    "C": {"controller": True, "realizer": True, "rerank_k": 4},
    "controller_only": {"controller": True, "realizer": False, "rerank_k": 1},
    "off": {"controller": False, "realizer": False, "rerank_k": 1},
}


@dataclass
class CalibrationConfig:
    """Knobs for the three calibration layers."""

    preset: str = "C"
    controller: bool = True
    realizer: bool = True
    rerank_k: int = 4
    embedding_model: str = "local/char-ngram-256"
    realizer_llm: Optional[str] = None
    realizer_temperature: float = 0.9
    anchor_top_n: int = 5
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
        cfg = cls(**values)
        cfg.rerank_k = max(1, int(cfg.rerank_k))
        return cfg


# ---------------------------------------------------------------------------
# Layer 1: Dialogue-State Controller
# ---------------------------------------------------------------------------

_FLOOR_GRANT_RE = re.compile(
    r"\b(anything else|is there (anything|something) else|something else i can"
    r"|else (can|may) i (help|assist)|other (questions|requests|concerns)"
    r"|help you with (anything|something) (else|more)|all set\?)",
    re.I,
)
_ERROR_RE = re.compile(
    r"\b(unable to|not able to|i can(no|')t|cannot|could not|couldn't|not allowed"
    r"|not eligible|against (our )?policy|unfortunately|i'?m sorry, but|error"
    r"|not found|doesn't (exist|match)|does not (exist|match)|failed)\b",
    re.I,
)
_CONFIRM_RE = re.compile(
    r"\b(confirm|shall i|should i|do you want me to|would you like me to|proceed"
    r"|is that (correct|right|ok)|are you sure|yes or no|go ahead)\b",
    re.I,
)
_TOOL_ERROR_RE = re.compile(r"\b(error|exception|invalid|not found|failed)\b", re.I)
_ROLE_INVERSION_RE = re.compile(
    r"\b(how (can|may) i (help|assist) you|is there anything else i can"
    r"|let me know if you need (any(thing)? )?(further|more|other) (help|assistance)"
    r"|i'?m here to help|happy to assist you)\b",
    re.I,
)

_DIRECTIVES: dict[str, str] = {
    "opening": (
        "This is your first message. Say what you need in one or two short "
        "sentences, the way a real customer starts a chat. Do not list every "
        "detail from your instructions up front; give details when asked."
    ),
    "tool_result": (
        "You just saw the result of an action you took. Tell the agent what you "
        "see in your own words, briefly. Do not paste the raw output."
    ),
    "agent_error": (
        "The agent hit a problem or refused. React like a real person: keep it "
        "short, and either ask what your options are, push back once if your "
        "instructions support it, or move to your next goal. Do not invent new "
        "facts to get around the problem."
    ),
    "floor_grant": (
        "The agent is offering to wrap up. If everything your instructions ask "
        "for has been handled (or cannot be), end the conversation now as your "
        "instructions describe. Do not invent extra requests, re-verify details "
        "already confirmed, or ask for summaries. If a goal is still open, raise "
        "only that goal."
    ),
    "confirmation": (
        "The agent wants a yes/no or a confirmation. Answer it directly and "
        "briefly, consistent with your instructions. Do not restate details the "
        "agent already has."
    ),
    "multi_question": (
        "The agent asked several things at once. Answer the ones you can from "
        "your instructions, briefly; real customers often answer only the main "
        "ones. Never make up information you were not given."
    ),
    "single_question": (
        "Answer only what the agent asked, briefly. Do not volunteer other "
        "details from your instructions until they are needed."
    ),
    "statement": (
        "Reply briefly and naturally. Only say something changed if a result you "
        "actually observed shows it."
    ),
}

_ALWAYS_DIRECTIVE = (
    "You are the customer, not the agent: never offer help or speak like a "
    "support representative."
)


@dataclass
class TurnDirective:
    state: DialogueStateLabel
    text: str
    num_agent_questions: int = 0


def _count_questions(text: str) -> int:
    return len(re.findall(r"\?", text or ""))


def classify_dialogue_state(messages: Sequence[Any]) -> DialogueStateLabel:
    """Classify the conversation state from the latest non-user message."""
    has_user_turn = any(isinstance(m, UserMessage) for m in messages)
    if not has_user_turn:
        return "opening"
    last = messages[-1] if messages else None
    if isinstance(last, ToolMessage):
        return "tool_result"
    if not isinstance(last, AssistantMessage) or not last.content:
        return "statement"
    text = last.content
    if _FLOOR_GRANT_RE.search(text):
        return "floor_grant"
    if _ERROR_RE.search(text):
        return "agent_error"
    n_q = _count_questions(text)
    if _CONFIRM_RE.search(text) and n_q <= 1:
        return "confirmation"
    if n_q >= 2:
        return "multi_question"
    if n_q == 1:
        return "single_question"
    return "statement"


def build_turn_directive(messages: Sequence[Any]) -> TurnDirective:
    state = classify_dialogue_state(messages)
    last = messages[-1] if messages else None
    n_q = (
        _count_questions(last.content)
        if isinstance(last, AssistantMessage) and last.content
        else 0
    )
    text = f"{_DIRECTIVES[state]} {_ALWAYS_DIRECTIVE}"
    if state == "tool_result" and isinstance(last, ToolMessage):
        if _TOOL_ERROR_RE.search(last.content or ""):
            text += " The action seems to have failed; say so plainly."
    return TurnDirective(state=state, text=text, num_agent_questions=n_q)


# ---------------------------------------------------------------------------
# Layer 2: Scenario-Blind Realizer
# ---------------------------------------------------------------------------

REALIZER_SYSTEM_PROMPT = """
You rewrite a customer's chat message so it reads like a real person typed it
to a customer-service chat. You do not know anything about the customer beyond
the draft.

Rules:
- Keep the meaning, every fact, name, number, ID, email, date and amount exactly
  as written in the draft. Do not add any new fact, request, or detail.
- Keep the same intent: if the draft answers, answer; if it asks, ask.
- Real customers usually type short messages (often under 15 words), often skip
  greetings and sign-offs, rarely say "thank you" on every turn, rarely use em
  dashes, sometimes start in lowercase or skip final punctuation.
- Never sound like a support agent and never offer help.
- Write the way people chat, in casual sentences, not as notes, labels
  ("user ID: ...") or bullet points.
- Vary the wording between versions.

Return only JSON: {{"variants": ["...", "..."]}} with exactly {k} variant(s).
""".strip()

REALIZER_USER_TEMPLATE = """
Agent's last message:
<agent>{agent}</agent>

Customer draft reply:
<draft>{draft}</draft>
""".strip()


def split_control_tokens(text: str) -> tuple[str, list[str]]:
    tokens = [t for t in CONTROL_TOKENS if t in (text or "")]
    body = text or ""
    for t in tokens:
        body = body.replace(t, " ")
    return re.sub(r"\s+", " ", body).strip(), tokens


def _parse_variants(raw: Optional[str], k: int) -> list[str]:
    if not raw:
        return []
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            variants = data.get("variants") if isinstance(data, dict) else None
            if isinstance(variants, list):
                return [str(v).strip() for v in variants if str(v).strip()][:k]
        except json.JSONDecodeError:
            pass
    return []


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

_ENTITY_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"  # emails
    r"|#?[A-Z0-9]*\d[A-Z0-9]{2,}"  # IDs / codes / numbers with letters
    r"|\$?\d[\d,]*(?:\.\d+)?"  # numbers / amounts
)


def extract_entities(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _ENTITY_RE.findall(text or ""):
        norm = tok.lower().lstrip("#$").replace(",", "").rstrip(".")
        if norm:
            out.add(norm)
    return out


def check_candidate(
    candidate: str,
    draft_body: str,
    context_text: str,
) -> Optional[str]:
    """Return a rejection reason, or `None` if the candidate is acceptable."""
    if not candidate.strip():
        return "empty"
    if any(t in candidate for t in CONTROL_TOKENS):
        return "control_token_in_body"
    if _ROLE_INVERSION_RE.search(candidate):
        return "role_inversion"
    draft_ents = extract_entities(draft_body)
    cand_ents = extract_entities(candidate)
    if draft_ents - cand_ents:
        return "dropped_entity"
    allowed = draft_ents | extract_entities(context_text)
    if cand_ents - allowed:
        return "invented_entity"
    return None


# ---------------------------------------------------------------------------
# Layer 3: Best-of-k Anchor Reranker
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_anchor_texts() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(human_anchor_pairs, sim_anchor_pairs)` from the shipped bundle.

    `anchors_128` holds 64 human turns (ABCD train + RealUserSim non-test
    profiles) followed by 64 default-simulator turns; `reference_turn_pairs`
    adds more license-clean human pairs. No TAU-USI text is used.
    """
    from tau2.metrics.user_fidelity import REFERENCE_FILE_PATH

    with open(REFERENCE_FILE_PATH, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    anchors = list(bundle.get("anchors_128", []))
    half = len(anchors) // 2
    human = anchors[:half]
    for pairs in bundle.get("reference_turn_pairs", {}).values():
        human.extend(pairs)
    return tuple(human), tuple(anchors[half:])


class AnchorReranker:
    """Score candidate turns by human-anchor density in any embedding space."""

    def __init__(self, embedding_model: str, top_n: int = 5):
        from tau2.metrics.user_fidelity import EmbeddingProvider

        self.provider = EmbeddingProvider(embedding_model)
        self.top_n = top_n
        self._lock = threading.Lock()
        human, sim = _load_anchor_texts()
        self._human = self.provider.embed(list(human))
        self._sim = self.provider.embed(list(sim))

    @staticmethod
    def format_pair(agent_text: str, user_text: str) -> str:
        from tau2.metrics.user_fidelity import delexicalize_text

        agent = delexicalize_text(agent_text) or "<START>"
        return f"Agent: {agent}\nUser: {delexicalize_text(user_text)}"

    def _density(self, vecs, bank) -> list[float]:
        import numpy as np

        sims = vecs @ bank.T
        n = min(self.top_n, bank.shape[0])
        return np.sort(sims, axis=1)[:, -n:].mean(axis=1).tolist()

    def score(self, agent_text: str, candidates: Sequence[str]) -> list[float]:
        pairs = [self.format_pair(agent_text, c) for c in candidates]
        with self._lock:
            vecs = self.provider.embed(pairs)
        human = self._density(vecs, self._human)
        sim = self._density(vecs, self._sim)
        return [h - s for h, s in zip(human, sim)]


_RERANKERS: dict[tuple[str, int], AnchorReranker] = {}
_RERANKERS_LOCK = threading.Lock()


def get_reranker(embedding_model: str, top_n: int) -> AnchorReranker:
    """One shared reranker per embedding model (anchors are embedded once)."""
    key = (embedding_model, top_n)
    with _RERANKERS_LOCK:
        if key not in _RERANKERS:
            _RERANKERS[key] = AnchorReranker(embedding_model, top_n=top_n)
        return _RERANKERS[key]


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


@dataclass
class TurnTrace:
    state: Optional[str] = None
    directive: Optional[str] = None
    draft: Optional[str] = None
    candidates: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)
    scores: list[float] = field(default_factory=list)
    chosen: Optional[str] = None
    fallback_to_draft: bool = False


def _sum_cost(*costs: Optional[float]) -> Optional[float]:
    vals = [c for c in costs if c is not None]
    return sum(vals) if vals else None


class CalibratedUserSimulator(UserSimulator[UserState]):
    """`UserSimulator` with state control, blind realization and anchor reranking."""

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
        self._reranker: Optional[AnchorReranker] = None

    # -- helpers -----------------------------------------------------------

    @property
    def reranker(self) -> AnchorReranker:
        if self._reranker is None:
            self._reranker = get_reranker(
                self.calibration.embedding_model, self.calibration.anchor_top_n
            )
        return self._reranker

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
    def _context_text(state: UserState, instructions: Optional[str]) -> str:
        parts = [instructions or ""]
        parts.extend(getattr(m, "content", None) or "" for m in state.messages)
        return "\n".join(parts)

    def _planner_messages(
        self, state: UserState, directive: Optional[TurnDirective]
    ) -> list:
        messages = state.system_messages + state.flip_roles()
        if directive is not None:
            messages = messages + [
                SystemMessage(
                    role="system",
                    content=f"<turn_guidance>{directive.text}</turn_guidance>",
                )
            ]
        return messages

    def _plan(self, state: UserState, directive, **extra) -> AssistantMessage:
        return generate(
            model=self.llm,
            messages=self._planner_messages(state, directive),
            tools=self.tools,
            call_name="calibrated_user_planner",
            **{**self.llm_args, **extra},
        )

    def _realize(self, agent_text: str, draft_body: str, k: int):
        llm = self.calibration.realizer_llm or self.llm
        args = {
            key: v for key, v in self.llm_args.items() if key not in {"temperature"}
        }
        args["temperature"] = self.calibration.realizer_temperature
        reply = generate(
            model=llm,
            messages=[
                SystemMessage(
                    role="system", content=REALIZER_SYSTEM_PROMPT.format(k=k)
                ),
                UserMessage(
                    role="user",
                    content=REALIZER_USER_TEMPLATE.format(
                        agent=agent_text or "(conversation start)", draft=draft_body
                    ),
                ),
            ],
            call_name="calibrated_user_realizer",
            **args,
        )
        return _parse_variants(reply.content, k), reply

    def _select(
        self,
        agent_text: str,
        draft_body: str,
        candidates: list[str],
        context: str,
        trace: TurnTrace,
    ) -> str:
        valid: list[str] = []
        for c in candidates:
            reason = check_candidate(c, draft_body, context)
            if reason:
                trace.rejected[c] = reason
            else:
                valid.append(c)
        if not valid:
            trace.fallback_to_draft = True
            return draft_body
        if len(valid) == 1:
            return valid[0]
        try:
            scores = self.reranker.score(agent_text, valid)
        except Exception as e:  # embedding backend unavailable: keep first valid
            logger.warning(f"Anchor reranker unavailable ({e}); using first candidate")
            return valid[0]
        trace.scores = scores
        return valid[max(range(len(valid)), key=lambda i: scores[i])]

    # -- main entry ----------------------------------------------------------

    def _generate_next_message(
        self, message: ValidUserInputMessage, state: UserState
    ) -> UserMessage:
        if isinstance(message, AssistantMessage) and message.is_audio:
            raise ValueError("CalibratedUserSimulator is text-only.")
        self._ingest(message, state)
        cfg = self.calibration
        trace = TurnTrace()

        directive = build_turn_directive(state.messages) if cfg.controller else None
        if directive is not None:
            trace.state, trace.directive = directive.state, directive.text

        agent_text = self._last_agent_text(state)
        context = self._context_text(state, self.instructions)
        costs: list[Optional[float]] = []

        if not cfg.realizer and cfg.rerank_k > 1:
            # Preset B: sample k full drafts; rerank text-only ones.
            drafts = [self._plan(state, directive) for _ in range(cfg.rerank_k)]
            costs.extend(d.cost for d in drafts)
            tool_drafts = [d for d in drafts if d.tool_calls]
            text_drafts = [d for d in drafts if not d.tool_calls and d.content]
            if tool_drafts or not text_drafts:
                planned = (tool_drafts or drafts)[0]
            else:
                bodies = [split_control_tokens(d.content)[0] for d in text_drafts]
                trace.candidates = bodies
                valid_idx = [
                    i
                    for i, b in enumerate(bodies)
                    if not _ROLE_INVERSION_RE.search(b) and b
                ]
                pick = valid_idx[0] if valid_idx else 0
                if len(valid_idx) > 1:
                    try:
                        scores = self.reranker.score(
                            agent_text, [bodies[i] for i in valid_idx]
                        )
                        trace.scores = scores
                        pick = valid_idx[
                            max(range(len(scores)), key=scores.__getitem__)
                        ]
                    except Exception as e:
                        logger.warning(f"Anchor reranker unavailable ({e})")
                planned = text_drafts[pick]
            content = planned.content
            trace.draft = content
        else:
            planned = self._plan(state, directive)
            costs.append(planned.cost)
            content = planned.content
            trace.draft = content
            if cfg.realizer and not planned.tool_calls and content:
                body, tokens = split_control_tokens(content)
                if body:
                    variants, reply = self._realize(agent_text, body, cfg.rerank_k)
                    costs.append(reply.cost)
                    trace.candidates = variants
                    chosen = self._select(agent_text, body, variants, context, trace)
                    content = " ".join([chosen, *tokens]).strip()

        trace.chosen = content
        raw = dict(planned.raw_data or {}) if planned.raw_data else {}
        if cfg.record_trace:
            raw["calibrated_user"] = {"config": asdict(cfg), "turn": asdict(trace)}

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
