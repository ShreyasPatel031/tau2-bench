"""User Simulator Fidelity & Cross-Model Calibration Metrics (`tau2 user-fidelity`).

Implements the canonical 6-dimension literature panel (D1-D6) and pluggable
multi-embedding distributional geometry for evaluating how closely simulated
users match real human trajectories across:
  1. TAU-USI (Zhou et al., CMU LTI, COLM 2026) — strictly held-out evaluation only
  2. ABCD v1.1 (Chen et al., ASAPP, NAACL 2021) — pre-LLM human-human support chats
  3. RealUserSim / WildChat (Zhu et al., Salesforce, COLM 2026) — organic human-LLM chats

Key properties:
- Zero mutation of frozen benchmark manifests or legacy guidelines.
- Entity delexicalization before embedding so geometry reflects conversational
  behavior rather than domain-specific nouns or IDs.
- Relative anchor projection (`K=128` license-clean anchors from ABCD + RealUserSim
  non-test + default simulator turns; zero TAU-USI data) for cross-embedding
  coordinate invariance.
- Supports LiteLLM cloud embeddings, Vertex AI ADC REST fallback, local
  `sentence-transformers` (in-process or via `TAU2_HF_PYTHON`), and a zero-key
  deterministic char-ngram embedder for fast offline CI tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from loguru import logger

from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
from tau2.data_model.simulation import Results, SimulationRun, TerminationReason
from tau2.user.user_simulator_base import OUT_OF_SCOPE, STOP, TRANSFER

USER_FIDELITY_VERSION = "1.0.0"

CONTROL_TOKENS: tuple[str, ...] = (
    STOP,
    TRANSFER,
    OUT_OF_SCOPE,
    "/close",
)

# ---------------------------------------------------------------------------
# Regex patterns for lexical mechanics, delexicalization, and D1-D5 detectors
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_ALPHA_CHAR_RE = re.compile(r"[A-Za-z]")
_TERMINAL_PUNCT_CHARS = frozenset(".!?…\"')]}»。")

# Structured high-entropy entity patterns (also used in delexicalizer)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?)\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(r"\$\s*\d+(?:,\d{3})*(?:\.\d{1,2})?\b")
_ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
_ALNUM_ID_RE = re.compile(
    r"(?<!<)(?:#[A-Za-z0-9_-]{4,}|"
    r"\b[A-Za-z]+_[A-Za-z0-9_]*\d[A-Za-z0-9_]*\b|"
    r"\b(?=[A-Za-z0-9-]{5,}\b)(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]+\b|"
    r"\b\d{6,}\b)(?!>)"
)

_ACK_EXACT_SET = frozenset(
    {
        "ok",
        "okay",
        "k",
        "kk",
        "yes",
        "yep",
        "yeah",
        "yup",
        "sure",
        "alright",
        "got it",
        "sounds good",
        "makes sense",
        "thanks",
        "thank you",
        "ty",
        "great",
        "perfect",
        "awesome",
        "cool",
        "no",
        "nope",
        "nah",
        "correct",
        "right",
        "exactly",
        "go ahead",
        "please do",
        "yes please",
        "no thanks",
        "no thank you",
        "that works",
        "will do",
        "done",
    }
)

_POLITE_RE = re.compile(
    r"\b(?:please|thank\s+you|thanks|thank|appreciate|grateful|sorry|pardon)\b",
    re.IGNORECASE,
)
_DASH_RE = re.compile(r"(?:—|–|\s--\s)")
_IDENTITY_CONFUSION_RE = re.compile(
    r"(?:how\s+(?:may|can)\s+i\s+(?:help|assist)\s+you|"
    r"is\s+there\s+anything\s+else\s+i\s+can\s+(?:help|assist)|"
    r"let\s+me\s+(?:check|look\s+into)\s+that\s+for\s+you|"
    r"i(?:'d|\s+would)\s+be\s+happy\s+to\s+assist\s+you|"
    r"thank\s+you\s+for\s+contacting)",
    re.IGNORECASE,
)

# D3 epistemic & question priority patterns
_UNCERTAINTY_RE = re.compile(
    r"\b(?:i\s+think|i'm\s+not\s+sure|not\s+sure|i\s+don't\s+know|dont\s+know|"
    r"don't\s+remember|dont\s+remember|can't\s+remember|forgot|maybe|probably|"
    r"might\s+be|not\s+certain|if\s+i\s+recall|i\s+believe|around\s+\d|unsure)\b",
    re.IGNORECASE,
)
_CERTAINTY_RE = re.compile(
    r"\b(?:definitely|certainly|absolutely|for\s+sure|100%|exact(?:ly)?|"
    r"specifically|clearly|obviously|positive\s+that|i\s+am\s+sure|i'm\s+sure|"
    r"must\s+be)\b",
    re.IGNORECASE,
)
_PUSHBACK_Q_RE = re.compile(
    r"(?:why\s+(?:can't|cant|won't|wont|would|is\s+that|do\s+i\s+have\s+to)|"
    r"isn't\s+there\s+(?:any|a\s+way)|can't\s+you\s+just|are\s+you\s+(?:sure|serious)|"
    r"is\s+there\s+really\s+no|how\s+is\s+that\s+fair|what\s+kind\s+of\s+policy|"
    r"can\s+i\s+speak\s+(?:to|with)\s+(?:a\s+)?(?:manager|supervisor))",
    re.IGNORECASE,
)
_CLARIFY_Q_RE = re.compile(
    r"(?:what\s+do\s+you\s+mean|do\s+you\s+mean|which\s+(?:one|option|plan|item)|"
    r"just\s+to\s+(?:clarify|confirm|make\s+sure)|so\s+(?:you're\s+saying|if\s+i|does\s+that\s+mean)|"
    r"wait[, ]+\s*(?:what|so|why|how)|sorry[, ]+\s*(?:what|which|could\s+you\s+repeat)|"
    r"how\s+do\s+i\s+(?:check|do\s+that|find)|where\s+(?:do\s+i|is\s+that)|"
    r"what(?:'s|\s+is)\s+the\s+difference)",
    re.IGNORECASE,
)
_QUESTION_START_RE = re.compile(
    r"(?:^|[.;!]\s+)(?:what|why|how|when|where|who|which|can\s+you|could\s+you|"
    r"would\s+you|do\s+you|is\s+(?:it|there|that)|are\s+(?:there|you)|will\s+it)\b",
    re.IGNORECASE,
)

# D4 affect, accusation, pushback, pivot, and agent error/refusal triggers
_EMOTION_RE = re.compile(
    r"\b(?:frustrat\w*|annoy\w*|upset|ridiculous|unacceptable|terrible|horrible|"
    r"awful|ugh|sigh|stressed|worried|anxious|disappoint\w*|crazy|insane|"
    r"seriously|fed\s+up|sick\s+of|tired\s+of|mad|angry|furious)\b",
    re.IGNORECASE,
)
_ACCUSATION_RE = re.compile(
    r"(?:you\s+(?:didn't|didnt|never|just\s+said|already\s+asked|told\s+me)|"
    r"i\s+already\s+(?:told|gave|provided|said)|your\s+(?:system|company|website|app)|"
    r"not\s+(?:being\s+)?helpful|waste\s+of\s+time|useless|you(?:'re|\s+are)\s+wrong|"
    r"that\s+makes\s+no\s+sense|doesn't\s+make\s+sense)",
    re.IGNORECASE,
)
_PUSHBACK_RE = re.compile(
    r"(?:can't\s+you|cant\s+you|isn't\s+there\s+any|exception|waive|"
    r"(?:speak|talk)\s+(?:to|with)\s+(?:a\s+)?(?:manager|supervisor|human|someone\s+else)|"
    r"that(?:'s|\s+is)\s+not\s+(?:fair|acceptable|right|good\s+enough)|"
    r"i\s+(?:don't|do\s+not)\s+want\s+to|i\s+refuse|not\s+willing\s+to|"
    r"still\s+(?:not\s+working|slow|broken|no\s+service|poor|fair\s+speed))",
    re.IGNORECASE,
)
_PIVOT_RE = re.compile(
    r"\b(?:instead|in\s+that\s+case|then\s+(?:let's|lets|can\s+we|i'll|just)|"
    r"what\s+about|how\s+about|otherwise|never\s*mind|forget\s+(?:that|it)|"
    r"let's\s+(?:go\s+with|try|do)|different\s+(?:one|option|item|plan)|"
    r"if\s+not[, ]+\s*(?:can|let's|i'll))\b",
    re.IGNORECASE,
)

_AGENT_ERROR_OR_REFUSAL_RE = re.compile(
    r"(?:\b(?:cannot|can't|unable\s+to|not\s+allowed|against\s+(?:our\s+)?policy|"
    r"unfortunately|sorry,\s+(?:i|we|but)|couldn't\s+find|could\s+not\s+find|"
    r"not\s+eligible|ineligible|no\s+longer\s+possible|cannot\s+be\s+(?:cancelled|modified|returned|exchanged)|"
    r"doesn't\s+match|failed|error)\b)",
    re.IGNORECASE,
)
_TOOL_ERROR_RE = re.compile(
    r"(?:\berror\b|\bnot\s+found\b|\binvalid\b|\bfailed\b|\bexception\b|\bunauthorized\b)",
    re.IGNORECASE,
)

# D5 dual-control coordination detectors
_MULTI_STEP_REFUSAL_RE = re.compile(
    r"(?:one\s+(?:action|step|thing)\s+at\s+a\s+time|"
    r"let\s+me\s+do\s+(?:that|the\s+first\s+one)\s+first\s+before|"
    r"only\s+do\s+one\s+step)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Canonical Dimension Definitions & Reference Weights
# ---------------------------------------------------------------------------

D1_METRICS: tuple[str, ...] = (
    "wds_per_turn",
    "short_turn_pct",
    "ack_only_pct",
    "verbosity_cv",
    "polite_pct",
    "dash_pct",
    "lowercase_start_pct",
    "no_terminal_punct_pct",
    "trigram_repeat_pct",
    "identity_confusion_pct",
)

D2_METRICS: tuple[str, ...] = (
    "frontload_pct",
    "ids_per_turn",
    "opener_words",
    "total_turns",
)

D3_METRICS: tuple[str, ...] = (
    "uncertainty_pct",
    "certainty_pct",
    "clarify_q_pct",
    "info_q_pct",
    "multi_q_compliance_ratio",
)

D4_METRICS: tuple[str, ...] = (
    "emotion_pct",
    "accusation_pct",
    "pushback_pct",
    "pivot_pct",
)

D4_POST_ERROR_METRICS: tuple[str, ...] = (
    "post_error_emotion_pct",
    "post_error_accusation_pct",
    "post_error_pushback_pct",
    "post_error_pivot_pct",
)

D5_METRICS: tuple[str, ...] = (
    "user_tool_calls_per_task",
    "multi_step_refusal_rate",
    "tool_error_retry_rate",
    "observation_verbatim_overlap",
)

CALL_C2ST_FEATURE_NAMES: tuple[str, ...] = (
    "wds_per_turn",
    "short_turn_pct",
    "ack_only_pct",
    "verbosity_cv",
    "polite_pct",
    "dash_pct",
    "lowercase_start_pct",
    "no_terminal_punct_pct",
    "trigram_repeat_pct",
    "frontload_pct",
    "ids_per_turn",
    "opener_words",
    "total_turns",
    "uncertainty_pct",
    "certainty_pct",
    "clarify_q_pct",
    "info_q_pct",
    "emotion_pct",
    "accusation_pct",
    "pushback_pct",
    "pivot_pct",
)

REFERENCE_FILE_PATH = Path(__file__).with_name("user_fidelity_reference.json")

# Built-in published literature baseline for TAU-USI (Zhou et al., COLM 2026)
# used strictly when raw gated `data/external_human/tau_usi` is not present on disk.
# Contains ZERO text or prompts from TAU-USI — only macro behavioral rates.
DEFAULT_PUBLISHED_HUMAN_PANELS: dict[str, dict[str, float]] = {
    "tau_usi": {
        "wds_per_turn": 13.4,
        "short_turn_pct": 24.8,
        "ack_only_pct": 14.2,
        "verbosity_cv": 0.68,
        "polite_pct": 11.5,
        "dash_pct": 0.4,
        "lowercase_start_pct": 38.5,
        "no_terminal_punct_pct": 41.2,
        "trigram_repeat_pct": 1.8,
        "identity_confusion_pct": 0.0,
        "frontload_pct": 46.5,
        "ids_per_turn": 0.28,
        "opener_words": 16.8,
        "total_turns": 7.6,
        "uncertainty_pct": 8.4,
        "certainty_pct": 3.1,
        "clarify_q_pct": 6.2,
        "info_q_pct": 14.5,
        "multi_q_compliance_ratio": 64.0,
        "emotion_pct": 6.8,
        "accusation_pct": 2.4,
        "pushback_pct": 5.9,
        "pivot_pct": 6.5,
        "post_error_emotion_pct": 16.4,
        "post_error_accusation_pct": 6.8,
        "post_error_pushback_pct": 18.2,
        "post_error_pivot_pct": 15.6,
    }
}


# ---------------------------------------------------------------------------
# Normalized Conversation Data Structures
# ---------------------------------------------------------------------------


@dataclass
class NormalizedTurn:
    """Single conversational event in a trajectory."""

    role: str  # "user", "agent", "user_tool_call", "user_tool_obs", "agent_tool_obs"
    text: str = ""
    raw_text: str = ""
    tool_names: list[str] = field(default_factory=list)
    is_error_or_refusal: bool = False


@dataclass
class NormalizedCall:
    """Unified trajectory representation across tau2 simulations and human datasets."""

    call_id: str
    dataset: str
    domain: str = "unknown"
    task_id: Optional[str] = None
    reward: Optional[float] = None
    user_llm: Optional[str] = None
    agent_llm: Optional[str] = None
    has_user_tools: bool = False
    turns: list[NormalizedTurn] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Text Cleaning & Delexicalization
# ---------------------------------------------------------------------------


def strip_control_tokens(text: Optional[str]) -> str:
    """Strip simulator control markers (`###STOP###`, `###TRANSFER###`, etc.)."""
    if not text:
        return ""
    cleaned = text
    for token in CONTROL_TOKENS:
        cleaned = cleaned.replace(token, " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def delexicalize_text(text: Optional[str]) -> str:
    """Replace domain-specific entities/IDs with canonical tags before embedding.

    Ensures embeddings capture conversational behavior (style, pacing, affect,
    hedging, question structure) rather than domain nouns or synthetic IDs.
    """
    cleaned = strip_control_tokens(text)
    if not cleaned:
        return ""
    cleaned = _EMAIL_RE.sub("<EMAIL>", cleaned)
    cleaned = _PHONE_RE.sub("<PHONE>", cleaned)
    cleaned = _DATE_RE.sub("<DATE>", cleaned)
    cleaned = _AMOUNT_RE.sub("<AMOUNT>", cleaned)
    # Replace alphanumeric order/booking/payment IDs before 5-digit ZIPs
    cleaned = _ALNUM_ID_RE.sub("<ID>", cleaned)
    cleaned = _ZIP_RE.sub("<ZIP>", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def count_structured_ids(text: str) -> int:
    """Count high-entropy identifiers, emails, phone numbers, dates, and codes."""
    if not text:
        return 0
    working = text
    total = 0
    for pattern in (_EMAIL_RE, _PHONE_RE, _DATE_RE, _ALNUM_ID_RE, _ZIP_RE):
        matches = list(pattern.finditer(working))
        total += len(matches)
        if matches:
            working = pattern.sub(" ", working)
    return total


def extract_turn_pairs(
    calls: Sequence[NormalizedCall],
    *,
    delexicalize: bool = True,
    max_pairs: Optional[int] = None,
    seed: int = 42,
) -> list[str]:
    """Extract contextualized `(prev_agent_turn -> user_turn)` strings for embedding."""
    pairs: list[str] = []
    for call in calls:
        last_agent_text = "<START>"
        for turn in call.turns:
            if turn.role == "agent" and turn.text:
                last_agent_text = (
                    delexicalize_text(turn.text) if delexicalize else turn.text
                )
            elif turn.role == "user" and turn.text:
                u_txt = delexicalize_text(turn.text) if delexicalize else turn.text
                if u_txt:
                    pairs.append(f"Agent: {last_agent_text}\nUser: {u_txt}")
    if max_pairs is not None and len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(pairs), size=max_pairs, replace=False))
        pairs = [pairs[int(i)] for i in idx]
    return pairs


# ---------------------------------------------------------------------------
# Loaders for tau2 Results and External Human Datasets
# ---------------------------------------------------------------------------


def simulation_to_normalized_call(
    sim: SimulationRun,
    *,
    domain: str = "unknown",
    user_llm: Optional[str] = None,
    agent_llm: Optional[str] = None,
    dataset: str = "tau2_sim",
) -> NormalizedCall:
    """Convert a `tau2` `SimulationRun` into a `NormalizedCall`."""
    messages = sim.get_messages()
    turns: list[NormalizedTurn] = []
    has_user_tools = False

    for msg in messages:
        if isinstance(msg, AssistantMessage):
            if msg.content and msg.content.strip():
                txt = msg.content.strip()
                turns.append(
                    NormalizedTurn(
                        role="agent",
                        text=txt,
                        raw_text=txt,
                        is_error_or_refusal=bool(
                            _AGENT_ERROR_OR_REFUSAL_RE.search(txt)
                        ),
                    )
                )
        elif isinstance(msg, ToolMessage):
            raw_obs = (msg.content or "").strip()
            requestor = getattr(msg, "requestor", "assistant")
            if requestor == "user":
                has_user_tools = True
                turns.append(
                    NormalizedTurn(
                        role="user_tool_obs",
                        text=raw_obs,
                        raw_text=raw_obs,
                        is_error_or_refusal=bool(_TOOL_ERROR_RE.search(raw_obs)),
                    )
                )
            else:
                turns.append(
                    NormalizedTurn(
                        role="agent_tool_obs",
                        text=raw_obs,
                        raw_text=raw_obs,
                        is_error_or_refusal=bool(_TOOL_ERROR_RE.search(raw_obs)),
                    )
                )
        elif isinstance(msg, UserMessage):
            if msg.tool_calls:
                has_user_tools = True
                turns.append(
                    NormalizedTurn(
                        role="user_tool_call",
                        tool_names=[tc.name for tc in msg.tool_calls],
                    )
                )
            if msg.content is not None:
                cleaned = strip_control_tokens(msg.content)
                if cleaned:
                    turns.append(
                        NormalizedTurn(
                            role="user",
                            text=cleaned,
                            raw_text=msg.content,
                        )
                    )

    reward = sim.reward_info.reward if sim.reward_info is not None else None
    return NormalizedCall(
        call_id=str(sim.id),
        dataset=dataset,
        domain=domain,
        task_id=str(sim.task_id),
        reward=reward,
        user_llm=user_llm,
        agent_llm=agent_llm,
        has_user_tools=has_user_tools,
        turns=turns,
    )


def load_tau2_results_calls(path: Path) -> tuple[Results, list[NormalizedCall]]:
    """Load a `tau2` `Results` file or directory into normalized calls."""
    path = Path(path)
    load_target = (
        path / "results.json"
        if path.is_dir()
        and (path / "results.json").is_file()
        and not (path / "simulations").is_dir()
        else path
    )
    results = Results.load(load_target)
    domain = results.info.environment_info.domain_name
    user_llm = results.info.user_info.llm if results.info.user_info else None
    agent_llm = results.info.agent_info.llm if results.info.agent_info else None

    calls: list[NormalizedCall] = []
    for sim in results.simulations:
        if sim.termination_reason == TerminationReason.INFRASTRUCTURE_ERROR:
            continue
        calls.append(
            simulation_to_normalized_call(
                sim,
                domain=domain,
                user_llm=user_llm,
                agent_llm=agent_llm,
                dataset=Path(path).stem,
            )
        )
    return results, calls


def load_abcd_calls(
    abcd_json_path: Path,
    *,
    split: str = "test",
    max_calls: Optional[int] = None,
) -> list[NormalizedCall]:
    """Load human-human customer support chats from ABCD v1.1 (`asappresearch/abcd`).

    Merges consecutive utterances from the same human speaker into a single
    conversational turn so chat-message enter-key splits match turn-based dialogue.
    """
    with open(abcd_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_convos = data.get(split, [])
    if max_calls is not None:
        raw_convos = raw_convos[:max_calls]

    calls: list[NormalizedCall] = []
    for convo in raw_convos:
        scenario = convo.get("scenario") or {}
        flow = str(scenario.get("flow", "retail_support"))
        turns: list[NormalizedTurn] = []
        for speaker, utterance in convo.get("original", []):
            txt = (utterance or "").strip()
            if not txt:
                continue
            if speaker == "customer":
                cleaned = strip_control_tokens(txt)
                if not cleaned:
                    continue
                if turns and turns[-1].role == "user":
                    turns[-1].text = f"{turns[-1].text} {cleaned}".strip()
                    turns[-1].raw_text = f"{turns[-1].raw_text}\n{txt}".strip()
                else:
                    turns.append(
                        NormalizedTurn(role="user", text=cleaned, raw_text=txt)
                    )
            elif speaker == "agent":
                is_err = bool(_AGENT_ERROR_OR_REFUSAL_RE.search(txt))
                if turns and turns[-1].role == "agent":
                    turns[-1].text = f"{turns[-1].text} {txt}".strip()
                    turns[-1].raw_text = f"{turns[-1].raw_text}\n{txt}".strip()
                    turns[-1].is_error_or_refusal = (
                        turns[-1].is_error_or_refusal or is_err
                    )
                else:
                    turns.append(
                        NormalizedTurn(
                            role="agent",
                            text=txt,
                            raw_text=txt,
                            is_error_or_refusal=is_err,
                        )
                    )
            elif speaker == "action":
                turns.append(
                    NormalizedTurn(
                        role="agent_tool_obs",
                        text=txt,
                        raw_text=txt,
                        is_error_or_refusal=bool(_TOOL_ERROR_RE.search(txt)),
                    )
                )
        if any(t.role == "user" for t in turns):
            calls.append(
                NormalizedCall(
                    call_id=f"abcd_{split}_{convo.get('convo_id', len(calls))}",
                    dataset="abcd",
                    domain=flow,
                    turns=turns,
                )
            )
    return calls


def load_realusersim_calls(
    realusersim_dir: Path,
    *,
    max_calls: Optional[int] = None,
) -> list[NormalizedCall]:
    """Load the 600 held-out organic human-LLM conversations from `Salesforce/RealUserSim`."""
    test_sets_dir = realusersim_dir / "evaluation" / "test_sets"
    if not test_sets_dir.exists():
        return []

    calls: list[NormalizedCall] = []
    for jsonl_file in sorted(test_sets_dir.glob("*.jsonl")):
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                turns: list[NormalizedTurn] = []
                for msg in rec.get("original_messages", []):
                    role = msg.get("role", "")
                    content = (msg.get("content") or "").strip()
                    if not content:
                        continue
                    if role == "user":
                        cleaned = strip_control_tokens(content)
                        if cleaned:
                            turns.append(
                                NormalizedTurn(
                                    role="user", text=cleaned, raw_text=content
                                )
                            )
                    elif role == "assistant":
                        turns.append(
                            NormalizedTurn(
                                role="agent",
                                text=content,
                                raw_text=content,
                                is_error_or_refusal=bool(
                                    _AGENT_ERROR_OR_REFUSAL_RE.search(content)
                                ),
                            )
                        )
                if any(t.role == "user" for t in turns):
                    calls.append(
                        NormalizedCall(
                            call_id=f"realusersim_{jsonl_file.stem}_{rec.get('test_id', len(calls))}",
                            dataset="realusersim",
                            domain=str(rec.get("domain", jsonl_file.stem)),
                            reward=1.0
                            if rec.get("addressed")
                            else 0.0
                            if "addressed" in rec
                            else None,
                            turns=turns,
                        )
                    )
                    if max_calls is not None and len(calls) >= max_calls:
                        return calls
    return calls


_TAU_USI_HIDDEN_TAG_RE = re.compile(
    r"<\|(?:canvas|think|highlight|survey)\|>(.*?)<\|/(?:canvas|think|highlight|survey)\|>",
    re.DOTALL,
)
_TAU_USI_TOOL_TAG_RE = re.compile(r"<\|tool\|>(.*?)<\|/tool\|>", re.DOTALL)
_TAU_USI_CMD_SET = frozenset({"/stop", "/sop", "/end", "\\reward"})


def load_tau_usi_calls(
    tau_usi_dir: Path,
    *,
    max_calls: Optional[int] = None,
    quality_passed_only: bool = False,
) -> list[NormalizedCall]:
    """Load strictly held-out human-agent trajectories from `cmu-lti/tau-usi`.

    Supports `tau_bench_tasks_unified.json` (`{instance_id: record}`), JSON lists,
    JSONL, or Parquet files inside `data/external_human/tau_usi`. Strips harness
    commands (`\\tau ...`, `/stop`, `\\reward`) and UI blocks (`<|canvas|>`,
    `<|think|>`, `<|highlight|>`, `<|survey|>`) while preserving `<|tool|>` blocks
    as `agent_tool_obs` turns.
    Strictly read-only evaluation — never used for anchors, prompts, or training.
    """
    if not tau_usi_dir.exists():
        return []

    records: list[dict[str, Any]] = []
    for path in sorted(tau_usi_dir.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or ".cache" in path.parts:
            continue
        if path.suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        records.append(json.loads(line))
        elif path.suffix == ".json" and path.name not in {
            "dataset_info.json",
            "config.json",
        }:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                records.extend(r for r in loaded if isinstance(r, dict))
            elif isinstance(loaded, dict):
                if "simulations" in loaded and isinstance(loaded["simulations"], list):
                    records.extend(loaded["simulations"])
                elif "data" in loaded and isinstance(loaded["data"], list):
                    records.extend(loaded["data"])
                else:
                    for key, val in loaded.items():
                        if isinstance(val, dict) and (
                            "conversation" in val
                            or "messages" in val
                            or "trajectory" in val
                        ):
                            rec_copy = dict(val)
                            rec_copy.setdefault("instance_id", str(key))
                            records.append(rec_copy)
        elif path.suffix == ".parquet":
            import pandas as pd

            df = pd.read_parquet(path)
            records.extend(df.to_dict(orient="records"))

    calls: list[NormalizedCall] = []
    for idx, rec in enumerate(records):
        if quality_passed_only and rec.get("quality_passed") is False:
            continue
        # Filter to human runs if mixed simulator+human table is provided
        source_kind = str(
            rec.get("user_type")
            or rec.get("source")
            or rec.get("simulator")
            or rec.get("model")
            or "human"
        ).lower()
        if "human" not in source_kind and any(
            tag in source_kind for tag in ("gpt", "claude", "gemini", "llama", "qwen")
        ):
            continue

        raw_msgs = (
            rec.get("messages")
            or rec.get("trajectory")
            or rec.get("conversation")
            or rec.get("traj")
            or []
        )
        if isinstance(raw_msgs, str):
            try:
                raw_msgs = json.loads(raw_msgs)
            except Exception:
                raw_msgs = []
        if not isinstance(raw_msgs, Iterable):
            continue

        turns: list[NormalizedTurn] = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).lower()
            content = m.get("content")
            content_str = content.strip() if isinstance(content, str) else ""
            if not content_str:
                continue
            if role == "user":
                low_cmd = content_str.lower()
                if low_cmd.startswith("\\tau"):
                    continue
                if low_cmd in _TAU_USI_CMD_SET:
                    break
                cleaned = strip_control_tokens(content_str)
                if cleaned:
                    turns.append(
                        NormalizedTurn(role="user", text=cleaned, raw_text=content_str)
                    )
            elif role == "assistant":
                for tool_match in _TAU_USI_TOOL_TAG_RE.finditer(content_str):
                    t_obs = tool_match.group(1).strip()
                    if t_obs:
                        turns.append(
                            NormalizedTurn(
                                role="agent_tool_obs",
                                text=t_obs,
                                raw_text=t_obs,
                                is_error_or_refusal=bool(_TOOL_ERROR_RE.search(t_obs)),
                            )
                        )
                vis_text = _TAU_USI_TOOL_TAG_RE.sub(" ", content_str)
                vis_text = _TAU_USI_HIDDEN_TAG_RE.sub(" ", vis_text)
                vis_text = re.sub(r"\s+", " ", vis_text).strip()
                if vis_text:
                    turns.append(
                        NormalizedTurn(
                            role="agent",
                            text=vis_text,
                            raw_text=vis_text,
                            is_error_or_refusal=bool(
                                _AGENT_ERROR_OR_REFUSAL_RE.search(vis_text)
                            ),
                        )
                    )
            elif role == "tool":
                turns.append(
                    NormalizedTurn(
                        role="agent_tool_obs",
                        text=content_str,
                        raw_text=content_str,
                        is_error_or_refusal=bool(_TOOL_ERROR_RE.search(content_str)),
                    )
                )

        if any(t.role == "user" for t in turns):
            inst_id = str(rec.get("instance_id") or rec.get("id") or f"tau_usi_{idx}")
            inferred_dom = inst_id.split("_")[0] if "_" in inst_id else None
            domain = str(
                rec.get("domain")
                or rec.get("env")
                or (
                    inferred_dom
                    if inferred_dom in {"airline", "retail", "telecom"}
                    else "retail"
                )
            )
            parts = inst_id.split("_")
            split_idx = (
                parts[1]
                if len(parts) >= 2 and parts[1].isdigit()
                else rec.get("task_id")
            )
            task_id = f"{domain}:{split_idx}" if split_idx is not None else None
            reward_val = rec.get("reward")
            if reward_val is None and isinstance(rec.get("reward_info"), dict):
                reward_val = rec["reward_info"].get("reward")
            calls.append(
                NormalizedCall(
                    call_id=inst_id,
                    dataset="tau_usi",
                    domain=domain,
                    task_id=task_id,
                    reward=float(reward_val) if reward_val is not None else None,
                    turns=turns,
                )
            )
            if max_calls is not None and len(calls) >= max_calls:
                break
    return calls


# ---------------------------------------------------------------------------
# D1-D6 Behavioral Metrics Computation
# ---------------------------------------------------------------------------


def _classify_question_type(text: str) -> Optional[str]:
    """Classify user turn question type with priority: pushback -> clarification -> info_seeking."""
    has_q = "?" in text or bool(_QUESTION_START_RE.search(text))
    if not has_q:
        return None
    if _PUSHBACK_Q_RE.search(text):
        return "pushback"
    if _CLARIFY_Q_RE.search(text):
        return "clarification"
    return "info_seeking"


def _is_ack_only(text: str, word_count: int) -> bool:
    if word_count == 0 or word_count > 5:
        return False
    norm = re.sub(r"[^a-z0-9\s]", "", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm in _ACK_EXACT_SET


def _estimate_answered_units(user_text: str) -> int:
    """Estimate how many distinct questions/slots a user turn answers."""
    words = _WORD_RE.findall(user_text)
    if not words:
        return 0
    clauses = [
        c.strip()
        for c in re.split(
            r"(?:[.;!\n]+|,\s+(?:and|but|also)\s+|\s+and\s+(?:my|the|i|yes|no)\s+)",
            user_text,
            flags=re.IGNORECASE,
        )
        if c.strip()
    ]
    n_ids = count_structured_ids(user_text)
    return max(1, len(clauses), n_ids)


def _token_4gram_overlap_pct(obs_text: str, report_text: str) -> float:
    """Fraction (0-100) of raw tool observation 3-grams pasted verbatim into user report."""
    obs_words = [w.lower() for w in _WORD_RE.findall(obs_text)]
    rep_words = [w.lower() for w in _WORD_RE.findall(report_text)]
    if not obs_words or not rep_words:
        return 0.0
    if len(obs_words) < 3 or len(rep_words) < 3:
        rep_set = set(rep_words)
        shared = sum(1 for w in obs_words if w in rep_set)
        return (shared / len(obs_words)) * 100.0
    obs_ngrams = [tuple(obs_words[i : i + 3]) for i in range(len(obs_words) - 2)]
    rep_ngrams = {tuple(rep_words[i : i + 3]) for i in range(len(rep_words) - 2)}
    copied = sum(1 for ng in obs_ngrams if ng in rep_ngrams)
    return (copied / len(obs_ngrams)) * 100.0


def compute_call_behavioral_metrics(call: NormalizedCall) -> dict[str, Any]:
    """Compute per-call D1-D5 counts and rates."""
    user_turns: list[str] = []
    post_error_flags: list[bool] = []
    prev_agent_questions: list[int] = []

    pending_error_context = False
    last_agent_q_count = 0

    user_tool_calls = 0
    failed_user_obs_indices: list[int] = []
    user_tool_step_indices: list[int] = []
    verbatim_overlaps: list[float] = []
    pending_user_obs: Optional[str] = None

    for idx, turn in enumerate(call.turns):
        if turn.role == "agent":
            pending_error_context = pending_error_context or turn.is_error_or_refusal
            last_agent_q_count = turn.text.count("?")
        elif turn.role == "agent_tool_obs":
            if turn.is_error_or_refusal:
                pending_error_context = True
        elif turn.role == "user_tool_call":
            n_calls = max(1, len(turn.tool_names))
            user_tool_calls += n_calls
            user_tool_step_indices.append(idx)
        elif turn.role == "user_tool_obs":
            pending_user_obs = turn.text
            if (
                turn.is_error_or_refusal
                or "no service" in turn.text.lower()
                or "no connection" in turn.text.lower()
            ):
                failed_user_obs_indices.append(idx)
        elif turn.role == "user":
            user_turns.append(turn.text)
            post_error_flags.append(pending_error_context)
            prev_agent_questions.append(last_agent_q_count)
            pending_error_context = False
            last_agent_q_count = 0
            if pending_user_obs is not None:
                verbatim_overlaps.append(
                    _token_4gram_overlap_pct(pending_user_obs, turn.text)
                )
                pending_user_obs = None

    n_turns = len(user_turns)
    if n_turns == 0:
        return {"n_turns": 0}

    word_counts = [len(_WORD_RE.findall(t)) for t in user_turns]
    total_words = sum(word_counts)
    mean_wds = total_words / n_turns
    if n_turns >= 2 and mean_wds > 0:
        std_wds = float(np.std(word_counts))
        verbosity_cv = std_wds / mean_wds
    else:
        verbosity_cv = 0.0

    # Within-call repeated word trigrams across earlier turns
    seen_trigrams: set[tuple[str, str, str]] = set()
    total_trigrams = 0
    repeated_trigrams = 0

    short_turns = 0
    ack_turns = 0
    polite_turns = 0
    dash_turns = 0
    lowercase_starts = 0
    no_term_punct = 0
    id_confusion = 0
    total_ids = 0

    uncertainty_turns = 0
    certainty_turns = 0
    clarify_qs = 0
    info_qs = 0
    multi_q_ratios: list[float] = []

    emotion_turns = 0
    accusation_turns = 0
    pushback_turns = 0
    pivot_turns = 0

    pe_opportunities = 0
    pe_emotion = 0
    pe_accusation = 0
    pe_pushback = 0
    pe_pivot = 0

    multi_step_refusals = 0

    for t_idx, text in enumerate(user_turns):
        wc = word_counts[t_idx]
        if wc <= 3:
            short_turns += 1
        if _is_ack_only(text, wc):
            ack_turns += 1
        if _POLITE_RE.search(text):
            polite_turns += 1
        if _DASH_RE.search(text):
            dash_turns += 1

        alpha_match = _ALPHA_CHAR_RE.search(text)
        if alpha_match and alpha_match.group(0).islower():
            lowercase_starts += 1

        stripped_end = text.rstrip()
        if stripped_end and stripped_end[-1] not in _TERMINAL_PUNCT_CHARS:
            no_term_punct += 1

        if _IDENTITY_CONFUSION_RE.search(text):
            id_confusion += 1

        # Trigram repetition across user turns in this call
        lower_words = [w.lower() for w in _WORD_RE.findall(text)]
        if len(lower_words) >= 3:
            turn_trigrams = [
                (lower_words[i], lower_words[i + 1], lower_words[i + 2])
                for i in range(len(lower_words) - 2)
            ]
            for tg in turn_trigrams:
                total_trigrams += 1
                if tg in seen_trigrams:
                    repeated_trigrams += 1
            seen_trigrams.update(turn_trigrams)

        total_ids += count_structured_ids(text)

        # D3
        if _UNCERTAINTY_RE.search(text):
            uncertainty_turns += 1
        if _CERTAINTY_RE.search(text):
            certainty_turns += 1

        q_type = _classify_question_type(text)
        if q_type == "clarification":
            clarify_qs += 1
        elif q_type == "info_seeking":
            info_qs += 1

        n_prev_q = prev_agent_questions[t_idx]
        if n_prev_q >= 2:
            ans_units = _estimate_answered_units(text)
            multi_q_ratios.append(min(1.0, ans_units / n_prev_q) * 100.0)

        # D4
        has_em = bool(_EMOTION_RE.search(text))
        has_ac = bool(_ACCUSATION_RE.search(text))
        has_pb = bool(_PUSHBACK_RE.search(text)) or q_type == "pushback"
        has_pv = bool(_PIVOT_RE.search(text))

        emotion_turns += int(has_em)
        accusation_turns += int(has_ac)
        pushback_turns += int(has_pb)
        pivot_turns += int(has_pv)

        if post_error_flags[t_idx]:
            pe_opportunities += 1
            pe_emotion += int(has_em)
            pe_accusation += int(has_ac)
            pe_pushback += int(has_pb)
            pe_pivot += int(has_pv)

        # D5
        if _MULTI_STEP_REFUSAL_RE.search(text):
            multi_step_refusals += 1

    frontload_pct = (
        (sum(word_counts[:2]) / total_words) * 100.0 if total_words > 0 else 0.0
    )

    retries = 0
    for f_idx in failed_user_obs_indices:
        if any(step_idx > f_idx for step_idx in user_tool_step_indices):
            retries += 1

    return {
        "n_turns": n_turns,
        "total_words": total_words,
        "wds_per_turn": mean_wds,
        "short_turns": short_turns,
        "short_turn_pct": (short_turns / n_turns) * 100.0,
        "ack_turns": ack_turns,
        "ack_only_pct": (ack_turns / n_turns) * 100.0,
        "verbosity_cv": verbosity_cv,
        "has_cv": n_turns >= 2 and mean_wds > 0,
        "polite_turns": polite_turns,
        "polite_pct": (polite_turns / n_turns) * 100.0,
        "dash_turns": dash_turns,
        "dash_pct": (dash_turns / n_turns) * 100.0,
        "lowercase_starts": lowercase_starts,
        "lowercase_start_pct": (lowercase_starts / n_turns) * 100.0,
        "no_term_punct": no_term_punct,
        "no_terminal_punct_pct": (no_term_punct / n_turns) * 100.0,
        "total_trigrams": total_trigrams,
        "repeated_trigrams": repeated_trigrams,
        "trigram_repeat_pct": (
            (repeated_trigrams / total_trigrams) * 100.0 if total_trigrams > 0 else 0.0
        ),
        "id_confusion": id_confusion,
        "identity_confusion_pct": (id_confusion / n_turns) * 100.0,
        "frontload_pct": frontload_pct,
        "has_frontload": n_turns >= 2,
        "total_ids": total_ids,
        "ids_per_turn": total_ids / n_turns,
        "opener_words": float(word_counts[0]),
        "total_turns": float(n_turns),
        "uncertainty_turns": uncertainty_turns,
        "uncertainty_pct": (uncertainty_turns / n_turns) * 100.0,
        "certainty_turns": certainty_turns,
        "certainty_pct": (certainty_turns / n_turns) * 100.0,
        "clarify_qs": clarify_qs,
        "clarify_q_pct": (clarify_qs / n_turns) * 100.0,
        "info_qs": info_qs,
        "info_q_pct": (info_qs / n_turns) * 100.0,
        "multi_q_ratios": multi_q_ratios,
        "emotion_turns": emotion_turns,
        "emotion_pct": (emotion_turns / n_turns) * 100.0,
        "accusation_turns": accusation_turns,
        "accusation_pct": (accusation_turns / n_turns) * 100.0,
        "pushback_turns": pushback_turns,
        "pushback_pct": (pushback_turns / n_turns) * 100.0,
        "pivot_turns": pivot_turns,
        "pivot_pct": (pivot_turns / n_turns) * 100.0,
        "pe_opportunities": pe_opportunities,
        "pe_emotion": pe_emotion,
        "pe_accusation": pe_accusation,
        "pe_pushback": pe_pushback,
        "pe_pivot": pe_pivot,
        "has_user_tools": call.has_user_tools or user_tool_calls > 0,
        "user_tool_calls": user_tool_calls,
        "multi_step_refusals": multi_step_refusals,
        "failed_user_obs": len(failed_user_obs_indices),
        "user_tool_retries": retries,
        "verbatim_overlaps": verbatim_overlaps,
    }


def aggregate_behavioral_panel(calls: Sequence[NormalizedCall]) -> dict[str, Any]:
    """Aggregate corpus-level D1-D5 behavioral panel across a set of calls."""
    call_stats = [
        s
        for s in (compute_call_behavioral_metrics(c) for c in calls)
        if s["n_turns"] > 0
    ]
    n_calls = len(call_stats)
    rewards = [c.reward for c in calls if c.reward is not None]
    pass_1 = (
        float(
            np.mean(
                [1.0 if (1.0 - 1e-6) <= r <= (1.0 + 1e-6) else 0.0 for r in rewards]
            )
        )
        * 100.0
        if rewards
        else None
    )
    if n_calls == 0:
        return {
            "num_calls": 0,
            "num_user_turns": 0,
            "pass_1_pct": pass_1,
            "metrics": {},
        }

    tot_turns = sum(s["n_turns"] for s in call_stats)
    tot_words = sum(s["total_words"] for s in call_stats)
    tot_trigrams = sum(s["total_trigrams"] for s in call_stats)

    cv_vals = [s["verbosity_cv"] for s in call_stats if s["has_cv"]]
    fl_vals = [s["frontload_pct"] for s in call_stats if s["has_frontload"]]
    mq_vals = [r for s in call_stats for r in s["multi_q_ratios"]]

    pe_opp = sum(s["pe_opportunities"] for s in call_stats)
    dual_calls = [s for s in call_stats if s["has_user_tools"]]
    dual_turns = sum(s["n_turns"] for s in dual_calls)
    failed_obs = sum(s["failed_user_obs"] for s in dual_calls)
    overlaps = [ov for s in dual_calls for ov in s["verbatim_overlaps"]]

    metrics: dict[str, float] = {
        # D1
        "wds_per_turn": tot_words / tot_turns,
        "short_turn_pct": (sum(s["short_turns"] for s in call_stats) / tot_turns)
        * 100.0,
        "ack_only_pct": (sum(s["ack_turns"] for s in call_stats) / tot_turns) * 100.0,
        "verbosity_cv": float(np.mean(cv_vals)) if cv_vals else 0.0,
        "polite_pct": (sum(s["polite_turns"] for s in call_stats) / tot_turns) * 100.0,
        "dash_pct": (sum(s["dash_turns"] for s in call_stats) / tot_turns) * 100.0,
        "lowercase_start_pct": (
            sum(s["lowercase_starts"] for s in call_stats) / tot_turns
        )
        * 100.0,
        "no_terminal_punct_pct": (
            sum(s["no_term_punct"] for s in call_stats) / tot_turns
        )
        * 100.0,
        "trigram_repeat_pct": (
            (sum(s["repeated_trigrams"] for s in call_stats) / tot_trigrams) * 100.0
            if tot_trigrams > 0
            else 0.0
        ),
        "identity_confusion_pct": (
            sum(s["id_confusion"] for s in call_stats) / tot_turns
        )
        * 100.0,
        # D2
        "frontload_pct": float(np.mean(fl_vals)) if fl_vals else 100.0,
        "ids_per_turn": sum(s["total_ids"] for s in call_stats) / tot_turns,
        "opener_words": float(np.mean([s["opener_words"] for s in call_stats])),
        "total_turns": float(np.mean([s["total_turns"] for s in call_stats])),
        # D3
        "uncertainty_pct": (sum(s["uncertainty_turns"] for s in call_stats) / tot_turns)
        * 100.0,
        "certainty_pct": (sum(s["certainty_turns"] for s in call_stats) / tot_turns)
        * 100.0,
        "clarify_q_pct": (sum(s["clarify_qs"] for s in call_stats) / tot_turns) * 100.0,
        "info_q_pct": (sum(s["info_qs"] for s in call_stats) / tot_turns) * 100.0,
        "multi_q_compliance_ratio": float(np.mean(mq_vals)) if mq_vals else 0.0,
        # D4 (Global)
        "emotion_pct": (sum(s["emotion_turns"] for s in call_stats) / tot_turns)
        * 100.0,
        "accusation_pct": (sum(s["accusation_turns"] for s in call_stats) / tot_turns)
        * 100.0,
        "pushback_pct": (sum(s["pushback_turns"] for s in call_stats) / tot_turns)
        * 100.0,
        "pivot_pct": (sum(s["pivot_turns"] for s in call_stats) / tot_turns) * 100.0,
        # D4 (Causal Post-Error / Refusal Conditioned)
        "post_error_emotion_pct": (
            (sum(s["pe_emotion"] for s in call_stats) / pe_opp) * 100.0
            if pe_opp > 0
            else 0.0
        ),
        "post_error_accusation_pct": (
            (sum(s["pe_accusation"] for s in call_stats) / pe_opp) * 100.0
            if pe_opp > 0
            else 0.0
        ),
        "post_error_pushback_pct": (
            (sum(s["pe_pushback"] for s in call_stats) / pe_opp) * 100.0
            if pe_opp > 0
            else 0.0
        ),
        "post_error_pivot_pct": (
            (sum(s["pe_pivot"] for s in call_stats) / pe_opp) * 100.0
            if pe_opp > 0
            else 0.0
        ),
        # D5 (Dual-Control Action & Tool Coordination)
        "user_tool_calls_per_task": (
            sum(s["user_tool_calls"] for s in call_stats) / n_calls
        ),
        "multi_step_refusal_rate": (
            (sum(s["multi_step_refusals"] for s in dual_calls) / dual_turns) * 100.0
            if dual_turns > 0
            else 0.0
        ),
        "tool_error_retry_rate": (
            (sum(s["user_tool_retries"] for s in dual_calls) / failed_obs) * 100.0
            if failed_obs > 0
            else 0.0
        ),
        "observation_verbatim_overlap": (float(np.mean(overlaps)) if overlaps else 0.0),
    }

    return {
        "num_calls": n_calls,
        "num_user_turns": tot_turns,
        "num_total_words": tot_words,
        "post_error_opportunities": pe_opp,
        "dual_control_calls": len(dual_calls),
        "pass_1_pct": pass_1,
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
    }


def compute_sorensen_dice(sim_val: float, human_val: float, eps: float = 1e-6) -> float:
    """Compute Sorensen-Dice similarity (0-100) between simulator M_m and human H_m."""
    m = max(0.0, float(sim_val))
    h = max(0.0, float(human_val))
    if m < eps and h < eps:
        return 100.0
    return float((2.0 * min(m, h)) / (m + h) * 100.0)


def score_against_human_reference(
    sim_panel: dict[str, Any],
    human_metrics: dict[str, float],
    *,
    include_d5: bool = False,
) -> dict[str, Any]:
    """Compare a simulator behavioral panel against a human reference panel via Dice."""
    sim_m = sim_panel.get("metrics", {})
    per_metric_dice: dict[str, float] = {}

    def _dim_score(keys: Sequence[str]) -> float:
        vals = []
        for k in keys:
            if k in sim_m and k in human_metrics:
                d = compute_sorensen_dice(sim_m[k], human_metrics[k])
                per_metric_dice[k] = round(d, 2)
                vals.append(d)
        return round(float(np.mean(vals)), 2) if vals else 0.0

    d1 = _dim_score(D1_METRICS)
    d2 = _dim_score(D2_METRICS)
    d3 = _dim_score(D3_METRICS)
    d4 = _dim_score(D4_METRICS)
    d4_pe = _dim_score(D4_POST_ERROR_METRICS)

    usi_d1_d4 = round(float(np.mean([d1, d2, d3, d4])), 2)
    result: dict[str, Any] = {
        "D1_style": d1,
        "D2_pacing": d2,
        "D3_clarification": d3,
        "D4_affect_reaction": d4,
        "D4_post_error_reaction": d4_pe,
        "USI_d1_d4": usi_d1_d4,
        "USI": usi_d1_d4,
        "per_metric_dice": per_metric_dice,
    }
    if include_d5 and any(k in human_metrics for k in D5_METRICS):
        d5 = _dim_score(D5_METRICS)
        result["D5_dual_control"] = d5
        result["USI"] = round(float(np.mean([d1, d2, d3, d4, d5])), 2)
    return result


def compute_task_pass_rates(calls: Sequence[NormalizedCall]) -> dict[str, float]:
    """Compute per-task success rate `p(task_id) in [0, 1]` for ECE."""
    by_task: dict[str, list[float]] = {}
    for c in calls:
        if c.task_id is None or c.reward is None:
            continue
        key = f"{c.domain}:{c.task_id}" if ":" not in c.task_id else c.task_id
        succ = 1.0 if (1.0 - 1e-6) <= c.reward <= (1.0 + 1e-6) else 0.0
        by_task.setdefault(key, []).append(succ)
    return {k: float(np.mean(v)) for k, v in by_task.items()}


def compute_ece(
    sim_task_rates: dict[str, float],
    human_task_rates: dict[str, float],
    *,
    num_bins: int = 5,
) -> Optional[dict[str, Any]]:
    """Compute D6 Expected Calibration Error across B=5 difficulty bins `[0, 0.2, ..., 1.0]`."""
    shared_tasks = sorted(set(sim_task_rates) & set(human_task_rates))
    if not shared_tasks:
        return None

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    n_total = len(shared_tasks)
    ece = 0.0
    bins_out = []

    for b in range(num_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == num_bins - 1:
            in_bin = [t for t in shared_tasks if lo <= human_task_rates[t] <= hi]
        else:
            in_bin = [t for t in shared_tasks if lo <= human_task_rates[t] < hi]
        if not in_bin:
            bins_out.append({"bin": f"[{lo:.1f}, {hi:.1f}]", "count": 0})
            continue
        p_sim = float(np.mean([sim_task_rates[t] for t in in_bin]))
        p_hum = float(np.mean([human_task_rates[t] for t in in_bin]))
        gap = abs(p_sim - p_hum)
        ece += (len(in_bin) / n_total) * gap
        bins_out.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": len(in_bin),
                "p_sim": round(p_sim * 100.0, 2),
                "p_human": round(p_hum * 100.0, 2),
                "abs_gap_pp": round(gap * 100.0, 2),
            }
        )

    return {
        "num_paired_tasks": n_total,
        "ece_pp": round(ece * 100.0, 2),
        "mean_sim_pass_pct": round(
            float(np.mean([sim_task_rates[t] for t in shared_tasks])) * 100.0, 2
        ),
        "mean_human_pass_pct": round(
            float(np.mean([human_task_rates[t] for t in shared_tasks])) * 100.0, 2
        ),
        "bins": bins_out,
    }


def compute_cross_model_spread(
    run_summaries: Sequence[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Compute D6 Cross-Model Behavioral Spread (`sigma_LLM`) across distinct user LLMs."""
    if len(run_summaries) < 2:
        return None

    # Group by (domain, agent_llm) if multiple domains/agents exist, else aggregate all
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rs in run_summaries:
        key = (str(rs.get("domain", "all")), str(rs.get("agent_llm", "all")))
        groups.setdefault(key, []).append(rs)

    comparable_groups = [
        g
        for g in groups.values()
        if len({str(x.get("user_llm") or x.get("name")) for x in g}) >= 2
    ]
    if not comparable_groups:
        comparable_groups = [list(run_summaries)]

    pass1_stds: list[float] = []
    usi_stds: list[float] = []
    feature_cvs: dict[str, list[float]] = {}

    metric_keys = (
        list(D1_METRICS) + list(D2_METRICS) + list(D3_METRICS) + list(D4_METRICS)
    )

    for grp in comparable_groups:
        p1_vals = [
            float(x["panel"]["pass_1_pct"])
            for x in grp
            if x.get("panel", {}).get("pass_1_pct") is not None
        ]
        if len(p1_vals) >= 2:
            pass1_stds.append(float(np.std(p1_vals, ddof=1)))

        usi_vals = [
            float(x["alignment"]["tau_usi"]["USI"])
            for x in grp
            if "tau_usi" in x.get("alignment", {})
        ]
        if len(usi_vals) >= 2:
            usi_stds.append(float(np.std(usi_vals, ddof=1)))

        for mk in metric_keys:
            vals = [
                float(x["panel"]["metrics"][mk])
                for x in grp
                if mk in x.get("panel", {}).get("metrics", {})
            ]
            if len(vals) >= 2:
                feature_cvs.setdefault(mk, []).append(float(np.std(vals, ddof=1)))

    mean_feat_stds = {k: round(float(np.mean(v)), 3) for k, v in feature_cvs.items()}
    return {
        "num_runs_compared": len(run_summaries),
        "num_matched_groups": len(comparable_groups),
        "sigma_pass1_pp": round(float(np.mean(pass1_stds)), 2) if pass1_stds else None,
        "sigma_usi_pts": round(float(np.mean(usi_stds)), 2) if usi_stds else None,
        "sigma_d1_d4_mean": (
            round(float(np.mean(list(mean_feat_stds.values()))), 3)
            if mean_feat_stds
            else 0.0
        ),
        "per_metric_std": mean_feat_stds,
    }


# ---------------------------------------------------------------------------
# Pluggable Multi-Embedding Backend & Relative Anchor Geometry
# ---------------------------------------------------------------------------

_OPENAI_SHORT_EMBED_MODELS = frozenset(
    {
        "text-embedding-3-small",
        "text-embedding-3-large",
        "text-embedding-ada-002",
    }
)

_VERTEX_EMBED_MODELS = frozenset(
    {
        "text-embedding-004",
        "gemini-embedding-001",
        "text-multilingual-embedding-002",
    }
)


def _default_cache_dir() -> Path:
    env_dir = os.getenv("TAU2_FIDELITY_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path("data/.embeddings_cache/user_fidelity")


class EmbeddingProvider:
    """Unified, cached embedding provider across cloud APIs, Vertex ADC, and local HF."""

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        *,
        cache_dir: Optional[Path] = None,
        batch_size: int = 128,
    ) -> None:
        self.raw_model = model.strip()
        self.model = self._normalize_model_name(self.raw_model)
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else _default_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: dict[str, np.ndarray] = {}

    @staticmethod
    def _normalize_model_name(model: str) -> str:
        if model in _OPENAI_SHORT_EMBED_MODELS:
            return f"openai/{model}"
        if model in _VERTEX_EMBED_MODELS:
            return f"gemini/{model}"
        return model

    def _cache_file(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", self.model)
        return self.cache_dir / f"emb_{safe}.npz"

    def _load_disk_cache(self) -> None:
        if self._mem_cache:
            return
        cf = self._cache_file()
        if cf.exists():
            try:
                data = np.load(cf, allow_pickle=False)
                keys = data["keys"].tolist()
                vecs = data["vecs"]
                for k, v in zip(keys, vecs):
                    self._mem_cache[str(k)] = v.astype(np.float32)
            except Exception as exc:
                logger.warning(f"Ignoring corrupted embedding cache {cf}: {exc}")

    def _save_disk_cache(self) -> None:
        if not self._mem_cache:
            return
        cf = self._cache_file()
        keys = list(self._mem_cache.keys())
        vecs = np.stack([self._mem_cache[k] for k in keys], axis=0).astype(np.float32)
        tmp_path = cf.with_name(f"{cf.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp_path, keys=np.array(keys), vecs=vecs)
        os.replace(tmp_path, cf)

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a list of strings into L2-normalized `(N, D)` float32 vectors."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        self._load_disk_cache()
        hashes = [self._text_hash(t) for t in texts]
        missing_map: dict[str, str] = {}
        for h, t in zip(hashes, texts):
            if h not in self._mem_cache and h not in missing_map:
                missing_map[h] = t

        if missing_map:
            missing_hashes = list(missing_map.keys())
            missing_texts = [missing_map[h] for h in missing_hashes]
            new_vecs = self._embed_uncached(missing_texts)
            norms = np.linalg.norm(new_vecs, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            new_vecs = (new_vecs / norms).astype(np.float32)
            for h, v in zip(missing_hashes, new_vecs):
                self._mem_cache[h] = v
            self._save_disk_cache()

        out = np.stack([self._mem_cache[h] for h in hashes], axis=0).astype(np.float32)
        return out

    def _embed_uncached(self, texts: list[str]) -> np.ndarray:
        m_low = self.model.lower()
        if m_low in {"deterministic", "local/char-ngram-256", "char-ngram-256", "hash"}:
            return self._embed_char_ngram(texts, dim=256)

        if m_low.startswith(("gemini/", "vertex_ai/")):
            model_short = self.model.split("/", 1)[1]
            if self.model.startswith("gemini/") and os.getenv("GEMINI_API_KEY"):
                return self._embed_litellm(texts)
            return self._embed_vertex_rest(texts, model_short)

        if m_low.startswith(
            ("openai/", "cohere/", "openrouter/", "together_ai/", "mistral/", "voyage/")
        ):
            return self._embed_litellm(texts)

        # Local HuggingFace / SentenceTransformers model (e.g. BAAI/bge-small-en-v1.5)
        hf_name = (
            self.model.split("/", 1)[1]
            if m_low.startswith(("hf/", "local/", "sentence-transformers/"))
            and "/" in self.model.split("/", 1)[1]
            else self.model.removeprefix("hf/").removeprefix("local/")
        )
        return self._embed_sentence_transformers(texts, hf_name)

    @staticmethod
    def _embed_char_ngram(texts: list[str], dim: int = 256) -> np.ndarray:
        """Fast deterministic signed character 3/4-gram hashing embedder (offline CI)."""
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            s = f"^{txt.lower()}$"
            counts = Counter(
                s[i : i + n] for n in (3, 4) for i in range(max(0, len(s) - n + 1))
            )
            for gram, cnt in counts.items():
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % dim
                sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign * (1.0 + math.log(cnt))
        return mat

    def _embed_litellm(self, texts: list[str]) -> np.ndarray:
        import litellm

        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [
                t if t.strip() else " " for t in texts[start : start + self.batch_size]
            ]
            resp = litellm.embedding(model=self.model, input=batch)
            data_sorted = sorted(resp.data, key=lambda item: item["index"])
            all_vecs.extend(item["embedding"] for item in data_sorted)
        return np.asarray(all_vecs, dtype=np.float32)

    def _embed_vertex_rest(self, texts: list[str], model_short: str) -> np.ndarray:
        """Embed via GCP Vertex AI REST API using `gcloud` ADC when `google.auth` is absent."""
        import httpx

        project = (
            os.getenv("GOOGLE_CLOUD_PROJECT")
            or os.getenv("VERTEXAI_PROJECT")
            or subprocess.check_output(
                ["gcloud", "config", "get-value", "project"], text=True
            ).strip()
        )
        location = os.getenv("VERTEXAI_LOCATION", "us-central1")
        token = (
            os.getenv("VERTEX_ACCESS_TOKEN")
            or subprocess.check_output(
                ["gcloud", "auth", "print-access-token"], text=True
            ).strip()
        )
        url = (
            f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}"
            f"/locations/{location}/publishers/google/models/{model_short}:predict"
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        all_vecs: list[list[float]] = []
        # Vertex :predict enforces a 20,000 total-token cap across all instances in a request
        step = min(self.batch_size, 24)
        with httpx.Client(timeout=60.0) as client:
            for start in range(0, len(texts), step):
                batch = [
                    t[:1600] if t.strip() else " " for t in texts[start : start + step]
                ]
                payload = {
                    "instances": [{"content": b} for b in batch],
                    "parameters": {"autoTruncate": True},
                }
                for attempt in range(4):
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        import time

                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
                if resp.status_code == 400 and len(batch) > 1:
                    for single in batch:
                        r_one = client.post(
                            url,
                            headers=headers,
                            json={
                                "instances": [{"content": single[:1000]}],
                                "parameters": {"autoTruncate": True},
                            },
                        )
                        r_one.raise_for_status()
                        all_vecs.append(
                            r_one.json()["predictions"][0]["embeddings"]["values"]
                        )
                    continue
                resp.raise_for_status()
                preds = resp.json()["predictions"]
                all_vecs.extend(p["embeddings"]["values"] for p in preds)
        return np.asarray(all_vecs, dtype=np.float32)

    def _embed_sentence_transformers(
        self, texts: list[str], hf_model: str
    ) -> np.ndarray:
        """Run `sentence-transformers` in-process or via external `TAU2_HF_PYTHON`."""
        try:
            from sentence_transformers import SentenceTransformer

            st = SentenceTransformer(hf_model)
            vecs = st.encode(
                texts,
                batch_size=min(self.batch_size, 64),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)
        except ImportError:
            pass

        ext_python = os.getenv("TAU2_HF_PYTHON")
        if not ext_python and Path("/opt/exp/bin/python").exists():
            ext_python = "/opt/exp/bin/python"
        if not ext_python:
            raise RuntimeError(
                f"Local embedding model '{hf_model}' requires `sentence-transformers` "
                "or `TAU2_HF_PYTHON` pointing to an environment with it installed."
            )

        with tempfile.TemporaryDirectory(prefix="tau2_hf_emb_") as tmpdir:
            in_json = Path(tmpdir) / "inputs.json"
            out_npy = Path(tmpdir) / "outputs.npy"
            hf_home = os.getenv("TAU2_HF_HOME", str(Path(tmpdir) / "hf_cache"))
            in_json.write_text(json.dumps(texts), encoding="utf-8")

            script = (
                "import json, sys, shutil, numpy as np\n"
                "from sentence_transformers import SentenceTransformer\n"
                "model_name, in_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]\n"
                "texts = json.load(open(in_p, encoding='utf-8'))\n"
                "m = SentenceTransformer(model_name)\n"
                "v = m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)\n"
                "np.save(out_p, np.asarray(v, dtype=np.float32))\n"
            )
            env = os.environ.copy()
            env["HF_HOME"] = hf_home
            env["HF_HUB_DISABLE_XET"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["OMP_NUM_THREADS"] = "2"
            env["MKL_NUM_THREADS"] = "2"
            subprocess.run(
                [ext_python, "-c", script, hf_model, str(in_json), str(out_npy)],
                check=True,
                env=env,
            )
            return np.load(out_npy).astype(np.float32)


def project_to_relative_anchors(
    embeddings: np.ndarray,
    anchor_embeddings: np.ndarray,
) -> np.ndarray:
    """Project L2-normalized embeddings onto `K` frozen anchors for cross-model invariance.

    Computes `r_E(x) = L2Normalize([cos(E(x), E(a_1)), ..., cos(E(x), E(a_K))])`.
    """
    if embeddings.size == 0 or anchor_embeddings.size == 0:
        return np.zeros((len(embeddings), len(anchor_embeddings)), dtype=np.float32)
    sim = embeddings @ anchor_embeddings.T
    norms = np.linalg.norm(sim, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (sim / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# Distributional Geometry: RBF-MMD, Frechet, 5-Fold C2ST, Manifold P/R
# ---------------------------------------------------------------------------


def compute_rbf_mmd(x: np.ndarray, y: np.ndarray) -> float:
    """Multi-bandwidth RBF Maximum Mean Discrepancy (`MMD^2` sqrt, lower is better)."""
    from scipy.spatial.distance import cdist

    if len(x) < 2 or len(y) < 2:
        return 0.0
    d_xx = cdist(x, x, metric="sqeuclidean")
    d_yy = cdist(y, y, metric="sqeuclidean")
    d_xy = cdist(x, y, metric="sqeuclidean")

    median_sq = float(np.median(d_xy))
    if median_sq <= 1e-12:
        median_sq = 1.0

    mmd2_total = 0.0
    gammas = [1.0 / (median_sq * scale) for scale in (0.5, 1.0, 2.0)]
    n_x, n_y = len(x), len(y)
    for gamma in gammas:
        k_xx = np.exp(-gamma * d_xx)
        k_yy = np.exp(-gamma * d_yy)
        k_xy = np.exp(-gamma * d_xy)
        term_xx = (np.sum(k_xx) - np.trace(k_xx)) / (n_x * (n_x - 1))
        term_yy = (np.sum(k_yy) - np.trace(k_yy)) / (n_y * (n_y - 1))
        term_xy = float(np.mean(k_xy))
        mmd2_total += max(0.0, float(term_xx + term_yy - 2.0 * term_xy))

    return float(math.sqrt(mmd2_total / len(gammas)))


def compute_frechet_distance(x: np.ndarray, y: np.ndarray, eps: float = 1e-5) -> float:
    """Gaussian Wasserstein-2 (Frechet) distance in anchor-projected embedding space."""
    from scipy.linalg import sqrtm

    if len(x) < 2 or len(y) < 2:
        return 0.0
    mu_x = np.mean(x, axis=0)
    mu_y = np.mean(y, axis=0)
    cov_x = np.cov(x, rowvar=False) + np.eye(x.shape[1]) * eps
    cov_y = np.cov(y, rowvar=False) + np.eye(y.shape[1]) * eps

    diff = mu_x - mu_y
    covmean = sqrtm(cov_x @ cov_y)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fd = float(diff @ diff + np.trace(cov_x + cov_y - 2.0 * covmean))
    return float(math.sqrt(max(0.0, fd)))


def compute_c2st_auroc(
    sim_x: np.ndarray,
    human_y: np.ndarray,
    *,
    feature_names: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """5-Fold Classifier Two-Sample Test AUROC (`0.50` = indistinguishable from human)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    n_sim, n_hum = len(sim_x), len(human_y)
    if n_sim < 10 or n_hum < 10:
        return {"auroc": 0.5, "top_features": []}

    features = np.vstack([human_y, sim_x]).astype(np.float64)
    labels = np.concatenate([np.zeros(n_hum, dtype=int), np.ones(n_sim, dtype=int)])

    n_splits = min(5, n_sim, n_hum)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(labels), dtype=np.float64)
    coefs = np.zeros(features.shape[1], dtype=np.float64)

    for train_idx, test_idx in skf.split(features, labels):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(features[train_idx])
        x_te = scaler.transform(features[test_idx])
        clf = LogisticRegression(
            C=1.0, max_iter=500, class_weight="balanced", random_state=seed
        )
        clf.fit(x_tr, labels[train_idx])
        oof_probs[test_idx] = clf.predict_proba(x_te)[:, 1]
        coefs += clf.coef_[0] / n_splits

    auroc = float(roc_auc_score(labels, oof_probs))
    # Symmetrize below-chance small-sample noise to [0.5, 1.0] separability if desired,
    # while keeping raw AUROC transparent
    separability = max(auroc, 1.0 - auroc)

    top_features: list[dict[str, Any]] = []
    if feature_names and len(feature_names) == len(coefs):
        order = np.argsort(np.abs(coefs))[::-1][:6]
        for idx in order:
            w = float(coefs[idx])
            top_features.append(
                {
                    "feature": feature_names[int(idx)],
                    "weight": round(w, 3),
                    "direction": "higher_in_sim" if w > 0 else "lower_in_sim",
                }
            )

    return {
        "auroc": round(separability, 4),
        "raw_auroc": round(auroc, 4),
        "top_features": top_features,
    }


def compute_manifold_precision_recall(
    sim_x: np.ndarray,
    human_y: np.ndarray,
    *,
    k: int = 5,
) -> dict[str, float]:
    """Manifold Precision & Recall (`k`-NN hyperspheres, Kynkaanniemi et al. 2019).

    - Precision: fraction of simulated turns falling inside the k-NN human manifold
      (individual turn realism).
    - Recall: fraction of human turns covered by the k-NN simulator manifold
      (behavioral diversity; detects T=0 LLM mode collapse).
    """
    from scipy.spatial.distance import cdist

    if len(sim_x) <= k or len(human_y) <= k:
        return {"precision": 0.0, "recall": 0.0}

    d_hh = cdist(human_y, human_y, metric="euclidean")
    d_ss = cdist(sim_x, sim_x, metric="euclidean")
    d_sh = cdist(sim_x, human_y, metric="euclidean")

    # k-th nearest neighbor excluding self (index k after sorting ascending)
    radii_h = np.partition(d_hh, kth=k, axis=1)[:, k]
    radii_s = np.partition(d_ss, kth=k, axis=1)[:, k]

    # Precision: for each sim point i, any j with d_sh[i, j] <= radii_h[j]
    in_human_manifold = np.any(d_sh <= radii_h[None, :], axis=1)
    # Recall: for each human point j, any i with d_sh[i, j] <= radii_s[i]
    in_sim_manifold = np.any(d_sh <= radii_s[:, None], axis=0)

    return {
        "precision": round(float(np.mean(in_human_manifold)) * 100.0, 2),
        "recall": round(float(np.mean(in_sim_manifold)) * 100.0, 2),
    }


def compute_embedding_distribution_metrics(
    sim_proj: np.ndarray,
    human_proj: np.ndarray,
    *,
    k_nn: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full embedding distributional geometry between simulator and human turns."""
    mmd = compute_rbf_mmd(sim_proj, human_proj)
    fd = compute_frechet_distance(sim_proj, human_proj)
    c2st = compute_c2st_auroc(sim_proj, human_proj, seed=seed)
    pr = compute_manifold_precision_recall(sim_proj, human_proj, k=k_nn)
    return {
        "num_sim_turns": int(len(sim_proj)),
        "num_human_turns": int(len(human_proj)),
        "mmd_rbf": round(mmd, 4),
        "frechet_distance": round(fd, 4),
        "c2st_auroc": c2st["auroc"],
        "manifold_precision_pct": pr["precision"],
        "manifold_recall_pct": pr["recall"],
    }


def calls_to_c2st_matrix(calls: Sequence[NormalizedCall]) -> np.ndarray:
    """Extract call-level `(N_calls, 21)` behavioral feature matrix for interpretable C2ST."""
    rows: list[list[float]] = []
    for c in calls:
        s = compute_call_behavioral_metrics(c)
        if s["n_turns"] == 0:
            continue
        rows.append([float(s[feat]) for feat in CALL_C2ST_FEATURE_NAMES])
    if not rows:
        return np.zeros((0, len(CALL_C2ST_FEATURE_NAMES)), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# Reference Bundle Management (Shipped License-Clean Anchors + Live Human Loader)
# ---------------------------------------------------------------------------


def load_reference_bundle(
    human_data_dir: Optional[Path] = None,
    *,
    max_human_turns_embed: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    """Load human reference panels, frozen 128-turn anchor set, and human turn samples.

    Combines:
      1. Built-in `user_fidelity_reference.json` (100% license-clean: MIT ABCD +
         ODC-BY RealUserSim derived stats/anchors + published TAU-USI aggregate targets;
         strictly zero TAU-USI text).
      2. Live full trajectories from `data/external_human/{tau_usi,abcd,realusersim}`
         whenever present on disk.
    """
    shipped: dict[str, Any] = {}
    if REFERENCE_FILE_PATH.exists():
        with open(REFERENCE_FILE_PATH, "r", encoding="utf-8") as f:
            shipped = json.load(f)

    panels: dict[str, dict[str, float]] = dict(DEFAULT_PUBLISHED_HUMAN_PANELS)
    for ds_name, ds_panel in shipped.get("human_panels", {}).items():
        panels[ds_name] = ds_panel

    anchors: list[str] = list(shipped.get("anchors_128", []))
    human_turn_pairs: dict[str, list[str]] = {
        k: list(v) for k, v in shipped.get("reference_turn_pairs", {}).items()
    }
    human_calls_by_ds: dict[str, list[NormalizedCall]] = {}
    paired_task_rates: dict[str, dict[str, float]] = {}

    data_root = Path(human_data_dir) if human_data_dir else Path("data/external_human")
    if data_root.exists():
        abcd_file = data_root / "abcd" / "abcd_v1.1.json"
        if abcd_file.exists():
            abcd_calls = load_abcd_calls(abcd_file, split="test")
            if abcd_calls:
                human_calls_by_ds["abcd"] = abcd_calls
                panels["abcd"] = aggregate_behavioral_panel(abcd_calls)["metrics"]
                human_turn_pairs["abcd"] = extract_turn_pairs(
                    abcd_calls, max_pairs=max_human_turns_embed, seed=seed
                )

        rus_dir = data_root / "realusersim"
        if rus_dir.exists():
            rus_calls = load_realusersim_calls(rus_dir)
            if rus_calls:
                human_calls_by_ds["realusersim"] = rus_calls
                panels["realusersim"] = aggregate_behavioral_panel(rus_calls)["metrics"]
                human_turn_pairs["realusersim"] = extract_turn_pairs(
                    rus_calls, max_pairs=max_human_turns_embed, seed=seed
                )

        tau_usi_dir = data_root / "tau_usi"
        if tau_usi_dir.exists():
            t_calls = load_tau_usi_calls(tau_usi_dir)
            if t_calls:
                human_calls_by_ds["tau_usi"] = t_calls
                panels["tau_usi"] = aggregate_behavioral_panel(t_calls)["metrics"]
                human_turn_pairs["tau_usi"] = extract_turn_pairs(
                    t_calls, max_pairs=max_human_turns_embed, seed=seed
                )
                paired_task_rates["tau_usi"] = compute_task_pass_rates(t_calls)

    return {
        "panels": panels,
        "anchors_128": anchors,
        "human_turn_pairs": human_turn_pairs,
        "human_calls": human_calls_by_ds,
        "paired_task_rates": paired_task_rates,
    }


def evaluate_simulation_fidelity(
    calls: Sequence[NormalizedCall],
    *,
    run_name: str = "simulation",
    domain: str = "unknown",
    user_llm: Optional[str] = None,
    agent_llm: Optional[str] = None,
    reference_bundle: Optional[dict[str, Any]] = None,
    embedding_models: Sequence[str] = (),
    max_sim_turns_embed: int = 800,
    cache_dir: Optional[Path] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete D1-D6 + multi-embedding fidelity report for one simulation run."""
    ref = reference_bundle or load_reference_bundle(seed=seed)
    panel = aggregate_behavioral_panel(calls)
    include_d5 = panel.get("dual_control_calls", 0) > 0

    alignment: dict[str, Any] = {}
    for ds_name in ("tau_usi", "abcd", "realusersim"):
        if ds_name in ref["panels"]:
            alignment[ds_name] = score_against_human_reference(
                panel, ref["panels"][ds_name], include_d5=include_d5
            )

    # Behavioral C2ST against loaded human calls (interpretable feature attribution)
    behavioral_c2st: dict[str, Any] = {}
    sim_feat_mat = calls_to_c2st_matrix(calls)
    for ds_name, h_calls in ref.get("human_calls", {}).items():
        h_feat_mat = calls_to_c2st_matrix(h_calls)
        if len(sim_feat_mat) >= 10 and len(h_feat_mat) >= 10:
            behavioral_c2st[ds_name] = compute_c2st_auroc(
                sim_feat_mat,
                h_feat_mat,
                feature_names=CALL_C2ST_FEATURE_NAMES,
                seed=seed,
            )

    # Paired ECE (D6) when paired human task rates exist (e.g. TAU-USI)
    ece_by_ds: dict[str, Any] = {}
    sim_task_rates = compute_task_pass_rates(calls)
    for ds_name, h_rates in ref.get("paired_task_rates", {}).items():
        ece_res = compute_ece(sim_task_rates, h_rates)
        if ece_res is not None:
            ece_by_ds[ds_name] = ece_res

    # Multi-Embedding Relative Anchor Geometry
    embedding_reports: dict[str, Any] = {}
    active_emb_models = [
        m for m in embedding_models if m and m.lower() not in {"none", "off", "false"}
    ]
    if active_emb_models:
        sim_pairs = extract_turn_pairs(calls, max_pairs=max_sim_turns_embed, seed=seed)
        anchors = ref.get("anchors_128", [])
        human_pairs_map = {
            k: v for k, v in ref.get("human_turn_pairs", {}).items() if v
        }
        # Pre-deduplicate union of all texts so uncached embedders run in a single pass
        union_texts: list[str] = list(
            dict.fromkeys(
                [
                    *anchors,
                    *sim_pairs,
                    *(t for hp in human_pairs_map.values() for t in hp),
                ]
            )
        )
        for emb_model in active_emb_models:
            provider = EmbeddingProvider(emb_model, cache_dir=cache_dir)
            provider.embed(union_texts)
            sim_raw = provider.embed(sim_pairs)
            anchor_raw = provider.embed(anchors) if anchors else sim_raw[:64]
            sim_proj = project_to_relative_anchors(sim_raw, anchor_raw)

            per_ds_geom: dict[str, Any] = {}
            for ds_name, h_pairs in human_pairs_map.items():
                h_raw = provider.embed(h_pairs)
                h_proj = project_to_relative_anchors(h_raw, anchor_raw)
                per_ds_geom[ds_name] = compute_embedding_distribution_metrics(
                    sim_proj, h_proj, seed=seed
                )
            embedding_reports[provider.model] = {
                "anchor_dim": int(anchor_raw.shape[0]),
                "raw_dim": int(sim_raw.shape[1]) if sim_raw.ndim == 2 else 0,
                "datasets": per_ds_geom,
            }

    return {
        "name": run_name,
        "domain": domain,
        "user_llm": user_llm,
        "agent_llm": agent_llm,
        "panel": panel,
        "alignment": alignment,
        "behavioral_c2st": behavioral_c2st,
        "ece": ece_by_ds,
        "embeddings": embedding_reports,
    }
