"""Exhaustive 110+ candidate feature extractor for Human-vs-Sim discovery.

Extracts an unpruned, hypothesis-agnostic bank of orthographic, lexical,
syntactic, pragmatic, slot-disclosure, agent-mirroring, and discourse-transition
features from `(context_prefix, turn_text)` pairs so downstream Stage 1 & Stage 2
experiments can prune features empirically without prior bias.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from tau2.metrics.user_fidelity import (
    _ACCUSATION_RE,
    _ACK_EXACT_SET,
    _ALPHA_CHAR_RE,
    _CERTAINTY_RE,
    _CLARIFY_Q_RE,
    _DASH_RE,
    _EMOTION_RE,
    _IDENTITY_CONFUSION_RE,
    _POLITE_RE,
    _PUSHBACK_Q_RE,
    _QUESTION_START_RE,
    _TERMINAL_PUNCT_CHARS,
    _UNCERTAINTY_RE,
    _WORD_RE,
    count_structured_ids,
    delexicalize_text,
    strip_control_tokens,
)

# Additional unpruned syntactic / orthographic / pragmatic regexes
_APOSTROPHE_CONTRACTION_RE = re.compile(
    r"\b[A-Za-z]+'(?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE
)
_UNCONTRACTED_AUX_RE = re.compile(
    r"\b(?:i\s+am|i\s+have|i\s+will|i\s+would|do\s+not|did\s+not|can\s+not|cannot|"
    r"will\s+not|is\s+not|are\s+not|was\s+not|were\s+not|it\s+is|that\s+is)\b",
    re.IGNORECASE,
)
_FILLER_RE = re.compile(
    r"\b(?:um+|uh+|hmm+|hm+|oh+|ah+|well|like|basically|actually|honestly|literally|wait|so)\b",
    re.IGNORECASE,
)
_SLANG_ABBREV_RE = re.compile(
    r"\b(?:lol|omg|wtf|smh|idk|imo|tbh|btw|fyi|ty|thx|pls|plz|u|ur|r|k|kk|ok|okay|yep|yup|nope|nah|ya|yeah|gonna|wanna|gotta|kinda|sorta)\b",
    re.IGNORECASE,
)
_DISCOURSE_MARKER_RE = re.compile(
    r"\b(?:however|therefore|additionally|furthermore|moreover|consequently|meanwhile|"
    r"specifically|essentially|regarding|concerning|alternatively|nevertheless)\b",
    re.IGNORECASE,
)
_APOLOGY_RE = re.compile(
    r"\b(?:sorry|apologize|apologies|pardon|excuse\s+me)\b", re.IGNORECASE
)
_GRATITUDE_RE = re.compile(
    r"\b(?:thank\s+you|thanks|thank|appreciate|grateful|ty|thx)\b", re.IGNORECASE
)
_PLEASE_RE = re.compile(r"\b(?:please|pls|plz|kindly)\b", re.IGNORECASE)
_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|greetings)\b",
    re.IGNORECASE,
)
_CLOSING_RE = re.compile(
    r"\b(?:bye|goodbye|have\s+a\s+(?:good|great|nice)|take\s+care|talk\s+soon)\b",
    re.IGNORECASE,
)
_IMPERATIVE_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:check|send|cancel|refund|change|update|give|tell|show|help|fix|explain|list|find|look|make|do|stop|skip|repeat)\b",
    re.IGNORECASE,
)
_MODAL_SOFTENER_RE = re.compile(
    r"\b(?:could\s+you|would\s+you|can\s+you|may\s+i|might\s+i|i\s+was\s+wondering|"
    r"if\s+possible|would\s+it\s+be\s+possible|i(?:'d|\s+would)\s+(?:like|love|appreciate))\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|none|nothing|neither|nowhere|n't|dont|didnt|cant|wont|isnt|arent|wasnt)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_SG_RE = re.compile(
    r"\b(?:i|i'm|im|i've|ive|i'll|ill|i'd|id|me|my|mine|myself)\b", re.IGNORECASE
)
_SECOND_PERSON_RE = re.compile(
    r"\b(?:you|you're|youre|you've|youve|you'll|youll|your|yours|yourself)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_PL_RE = re.compile(
    r"\b(?:we|we're|we've|we'll|us|our|ours)\b", re.IGNORECASE
)
_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_ALL_CAPS_WORD_RE = re.compile(r"\b[A-Z]{2,}\b")
_TITLE_CASE_WORD_RE = re.compile(r"\b[A-Z][a-z]{1,}\b")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}", re.IGNORECASE)
_BULLET_OR_LIST_RE = re.compile(r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s+", re.MULTILINE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMOJI_KAOMOJI_RE = re.compile(r"[:;]-?[)D(P/]|[\U0001F300-\U0001FAFF]")
_QUOTE_RE = re.compile(r"[\"']")
_PAREN_RE = re.compile(r"[(\[]")
_COLON_SEMI_RE = re.compile(r"[:;]")
_COMMA_RE = re.compile(r",")
_ELLIPSIS_RE = re.compile(r"\.\.\.|…")
_EXCLAMATION_RE = re.compile(r"!")
_QUESTION_MARK_RE = re.compile(r"\?")
_SELF_REPAIR_RE = re.compile(
    r"\b(?:i\s+mean|actually\s+no|wait\s+no|sorry\s+i\s+meant|correction)\b",
    re.IGNORECASE,
)
_GOAL_RESTATE_RE = re.compile(
    r"\b(?:i\s+need|i\s+want|i'm\s+trying\s+to|trying\s+to|looking\s+for|help\s+me)\b",
    re.IGNORECASE,
)
_REFUSAL_ACCEPT_RE = re.compile(
    r"\b(?:i\s+understand|makes\s+sense|fair\s+enough|no\s+worries|that's\s+fine|thats\s+fine)\b",
    re.IGNORECASE,
)
_ESCALATION_RE = re.compile(
    r"\b(?:supervisor|manager|escalate|human|representative|corporate|complaint)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "i",
        "you",
        "it",
        "this",
        "that",
        "my",
        "your",
        "me",
        "we",
        "they",
    }
)


def _content_words(text: str) -> list[str]:
    return [
        w.lower()
        for w in _WORD_RE.findall(text)
        if w.lower() not in _STOPWORDS and len(w) > 2
    ]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def extract_110plus_features(
    turn_text: str,
    *,
    prev_agent_text: str = "",
    prefix_turns: Sequence[dict[str, str]] = (),
    turn_index: int = 0,
) -> dict[str, float]:
    """Extract >110 unpruned candidate features for a single user turn in context."""
    raw = turn_text or ""
    cleaned = strip_control_tokens(raw)
    delex = delexicalize_text(cleaned)
    words = _WORD_RE.findall(cleaned)
    lower_words = [w.lower() for w in words]
    n_words = len(words)
    n_chars = len(cleaned)
    inv_words = 1.0 / max(1, n_words)
    inv_chars = 1.0 / max(1, n_chars)

    # Sentence / line splits
    sentences = [
        s.strip() for s in re.split(r"[.!?]+(?:\s+|$)|\n+", cleaned) if s.strip()
    ]
    n_sents = max(1, len(sentences)) if cleaned else 0
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]

    # Lexical diversity
    uniq_words = set(lower_words)
    ttr = len(uniq_words) * inv_words if n_words else 0.0
    word_counts = Counter(lower_words)
    hapax = sum(1 for c in word_counts.values() if c == 1)
    hapax_ratio = hapax * inv_words if n_words else 0.0
    if n_words > 0:
        probs = [c / n_words for c in word_counts.values()]
        word_entropy = -sum(p * math.log2(p) for p in probs)
    else:
        word_entropy = 0.0

    # Trigram repetition within turn
    if n_words >= 3:
        trigrams = [tuple(lower_words[i : i + 3]) for i in range(n_words - 2)]
        trigram_rep_rate = 1.0 - (len(set(trigrams)) / len(trigrams))
    else:
        trigram_rep_rate = 0.0

    # Character classes
    alpha_chars = _ALPHA_CHAR_RE.findall(cleaned)
    upper_alpha = sum(1 for c in alpha_chars if c.isupper())
    lower_alpha = sum(1 for c in alpha_chars if c.islower())
    digit_chars = sum(1 for c in cleaned if c.isdigit())
    punct_chars = sum(1 for c in cleaned if not c.isalnum() and not c.isspace())
    space_chars = sum(1 for c in cleaned if c.isspace())

    first_alpha = alpha_chars[0] if alpha_chars else ""
    starts_lower = 1.0 if (first_alpha and first_alpha.islower()) else 0.0
    starts_upper = 1.0 if (first_alpha and first_alpha.isupper()) else 0.0
    no_term_punct = (
        1.0 if (cleaned and cleaned[-1] not in _TERMINAL_PUNCT_CHARS) else 0.0
    )

    # Word length distribution
    word_lens = [len(w) for w in words]
    mean_word_len = sum(word_lens) * inv_words if n_words else 0.0
    max_word_len = float(max(word_lens)) if word_lens else 0.0
    long_word_rate = (
        sum(1 for wl in word_lens if wl >= 7) * inv_words if n_words else 0.0
    )
    short_word_rate = (
        sum(1 for wl in word_lens if wl <= 3) * inv_words if n_words else 0.0
    )

    # Exact ack check
    norm_ack = re.sub(r"[^a-z0-9\s]", "", cleaned.lower()).strip()
    is_ack_only = 1.0 if norm_ack in _ACK_EXACT_SET else 0.0

    # Agent context features & mirroring
    prev_clean = strip_control_tokens(prev_agent_text or "")
    prev_words = _WORD_RE.findall(prev_clean)
    prev_q_marks = prev_clean.count("?")
    prev_content = set(_content_words(prev_clean))
    curr_content = set(_content_words(cleaned))
    agent_content_jaccard = _jaccard(prev_content, curr_content)
    agent_echo_ratio = (
        (len(prev_content & curr_content) / max(1, len(curr_content)))
        if curr_content
        else 0.0
    )
    len_ratio_to_agent = n_words / max(1, len(prev_words))

    # Multi-question compliance proxy
    u_answered_units = max(len(sentences), cleaned.count(",") + 1) if cleaned else 0
    multi_q_asked = 1.0 if prev_q_marks >= 2 else 0.0
    multi_q_answered_all = (
        1.0 if (prev_q_marks >= 2 and u_answered_units >= prev_q_marks) else 0.0
    )

    # History / trajectory dynamics from prefix_turns
    prev_user_turns = [
        t["content"] for t in prefix_turns if t.get("role") in ("user", "customer")
    ]
    prev_u_lens = [len(_WORD_RE.findall(t)) for t in prev_user_turns]
    mean_prev_u_len = (
        (sum(prev_u_lens) / len(prev_u_lens)) if prev_u_lens else float(n_words)
    )
    delta_words_vs_prev = float(n_words - prev_u_lens[-1]) if prev_u_lens else 0.0
    delta_words_vs_mean = float(n_words - mean_prev_u_len)
    if prev_user_turns:
        prev_u_content = set(_content_words(prev_user_turns[-1]))
        self_repeat_jaccard = _jaccard(prev_u_content, curr_content)
    else:
        self_repeat_jaccard = 0.0

    # Counts helper
    def _rcnt(pat: re.Pattern[str]) -> int:
        return len(pat.findall(cleaned))

    n_ids = count_structured_ids(cleaned)
    n_qmarks = _rcnt(_QUESTION_MARK_RE)
    n_excl = _rcnt(_EXCLAMATION_RE)
    n_commas = _rcnt(_COMMA_RE)
    n_dashes = _rcnt(_DASH_RE)
    n_contractions = _rcnt(_APOSTROPHE_CONTRACTION_RE)
    n_uncontracted = _rcnt(_UNCONTRACTED_AUX_RE)
    n_fillers = _rcnt(_FILLER_RE)
    n_slang = _rcnt(_SLANG_ABBREV_RE)
    n_disc_markers = _rcnt(_DISCOURSE_MARKER_RE)
    n_polite = _rcnt(_POLITE_RE)
    n_apology = _rcnt(_APOLOGY_RE)
    n_gratitude = _rcnt(_GRATITUDE_RE)
    n_please = _rcnt(_PLEASE_RE)
    n_modal = _rcnt(_MODAL_SOFTENER_RE)
    n_neg = _rcnt(_NEGATION_RE)
    n_1psg = _rcnt(_FIRST_PERSON_SG_RE)
    n_2p = _rcnt(_SECOND_PERSON_RE)
    n_1ppl = _rcnt(_FIRST_PERSON_PL_RE)
    n_uncert = _rcnt(_UNCERTAINTY_RE)
    n_cert = _rcnt(_CERTAINTY_RE)
    n_emo = _rcnt(_EMOTION_RE)
    n_acc = _rcnt(_ACCUSATION_RE)
    n_push = _rcnt(_PUSHBACK_Q_RE)
    n_clar = _rcnt(_CLARIFY_Q_RE)

    feats: dict[str, float] = {
        # 1-15: Length & granularity
        "char_count": float(n_chars),
        "word_count": float(n_words),
        "sentence_count": float(n_sents),
        "line_count": float(len(lines)),
        "words_per_sentence": float(n_words / max(1, n_sents)),
        "chars_per_word": float(n_chars * inv_words) if n_words else 0.0,
        "mean_word_len": float(mean_word_len),
        "max_word_len": float(max_word_len),
        "long_word_rate": float(long_word_rate),
        "short_word_rate": float(short_word_rate),
        "is_short_turn_le5": 1.0 if n_words <= 5 else 0.0,
        "is_ultra_short_le2": 1.0 if n_words <= 2 else 0.0,
        "is_long_turn_ge40": 1.0 if n_words >= 40 else 0.0,
        "is_ack_only": float(is_ack_only),
        "is_multiline": 1.0 if len(lines) >= 2 else 0.0,
        # 16-33: Orthography, casing, punctuation & formatting
        "starts_lowercase": float(starts_lower),
        "starts_uppercase": float(starts_upper),
        "no_terminal_punct": float(no_term_punct),
        "uppercase_char_ratio": float(upper_alpha * inv_chars),
        "lowercase_char_ratio": float(lower_alpha * inv_chars),
        "digit_char_ratio": float(digit_chars * inv_chars),
        "punct_char_ratio": float(punct_chars * inv_chars),
        "whitespace_ratio": float(space_chars * inv_chars),
        "all_caps_word_count": float(_rcnt(_ALL_CAPS_WORD_RE)),
        "title_case_word_rate": float(_rcnt(_TITLE_CASE_WORD_RE) * inv_words),
        "comma_count": float(n_commas),
        "comma_per_word": float(n_commas * inv_words),
        "question_mark_count": float(n_qmarks),
        "exclamation_count": float(n_excl),
        "dash_count": float(n_dashes),
        "has_dash": 1.0 if n_dashes > 0 else 0.0,
        "ellipsis_count": float(_rcnt(_ELLIPSIS_RE)),
        "colon_semicolon_count": float(_rcnt(_COLON_SEMI_RE)),
        # 34-48: Structure, noise & register markers
        "paren_count": float(_rcnt(_PAREN_RE)),
        "quote_count": float(_rcnt(_QUOTE_RE)),
        "bullet_list_count": float(_rcnt(_BULLET_OR_LIST_RE)),
        "has_bullet_list": 1.0 if _rcnt(_BULLET_OR_LIST_RE) > 0 else 0.0,
        "repeated_char_elongation": float(_rcnt(_REPEATED_CHAR_RE)),
        "emoji_count": float(_rcnt(_EMOJI_KAOMOJI_RE)),
        "url_count": float(_rcnt(_URL_RE)),
        "contraction_count": float(n_contractions),
        "contraction_rate": float(n_contractions * inv_words),
        "uncontracted_aux_count": float(n_uncontracted),
        "contraction_ratio": float(
            n_contractions / max(1, n_contractions + n_uncontracted)
        ),
        "filler_count": float(n_fillers),
        "filler_rate": float(n_fillers * inv_words),
        "slang_abbrev_count": float(n_slang),
        "discourse_marker_count": float(n_disc_markers),
        # 49-60: Lexical diversity & repetition
        "ttr": float(ttr),
        "hapax_ratio": float(hapax_ratio),
        "word_entropy": float(word_entropy),
        "trigram_rep_rate": float(trigram_rep_rate),
        "stopword_rate": float(
            sum(1 for w in lower_words if w in _STOPWORDS) * inv_words
        ),
        "content_word_count": float(len(curr_content)),
        "content_word_rate": float(len(curr_content) * inv_words),
        "number_token_count": float(_rcnt(_NUMBER_TOKEN_RE)),
        "structured_id_count": float(n_ids),
        "has_structured_id": 1.0 if n_ids > 0 else 0.0,
        "delex_tag_count": float(delex.count("<")),
        "control_token_present": 1.0 if cleaned != raw.strip() else 0.0,
        # 61-78: Politeness, social framing & pronouns
        "polite_count": float(n_polite),
        "has_polite": 1.0 if n_polite > 0 else 0.0,
        "polite_rate": float(n_polite * inv_words),
        "apology_count": float(n_apology),
        "gratitude_count": float(n_gratitude),
        "please_count": float(n_please),
        "greeting_present": 1.0 if _GREETING_RE.search(cleaned) else 0.0,
        "closing_present": 1.0 if _CLOSING_RE.search(cleaned) else 0.0,
        "modal_softener_count": float(n_modal),
        "has_modal_softener": 1.0 if n_modal > 0 else 0.0,
        "imperative_count": float(_rcnt(_IMPERATIVE_RE)),
        "first_person_sg_count": float(n_1psg),
        "first_person_sg_rate": float(n_1psg * inv_words),
        "second_person_count": float(n_2p),
        "second_person_rate": float(n_2p * inv_words),
        "first_person_pl_count": float(n_1ppl),
        "negation_count": float(n_neg),
        "negation_rate": float(n_neg * inv_words),
        # 79-96: Epistemic stance, questions, affect & friction
        "uncertainty_count": float(n_uncert),
        "has_uncertainty": 1.0 if n_uncert > 0 else 0.0,
        "certainty_count": float(n_cert),
        "has_certainty": 1.0 if n_cert > 0 else 0.0,
        "epistemic_balance": float(n_cert - n_uncert),
        "emotion_count": float(n_emo),
        "has_emotion": 1.0 if n_emo > 0 else 0.0,
        "accusation_count": float(n_acc),
        "has_accusation": 1.0 if n_acc > 0 else 0.0,
        "pushback_q_count": float(n_push),
        "has_pushback_q": 1.0 if n_push > 0 else 0.0,
        "clarify_q_count": float(n_clar),
        "has_clarify_q": 1.0 if n_clar > 0 else 0.0,
        "info_question_present": 1.0
        if (n_qmarks > 0 or _QUESTION_START_RE.search(cleaned))
        else 0.0,
        "self_repair_present": 1.0 if _SELF_REPAIR_RE.search(cleaned) else 0.0,
        "goal_restate_present": 1.0 if _GOAL_RESTATE_RE.search(cleaned) else 0.0,
        "refusal_accept_present": 1.0 if _REFUSAL_ACCEPT_RE.search(cleaned) else 0.0,
        "escalation_present": 1.0 if _ESCALATION_RE.search(cleaned) else 0.0,
        "identity_confusion_present": 1.0
        if _IDENTITY_CONFUSION_RE.search(cleaned)
        else 0.0,
        # 97-112: Context coupling, agent mirroring & turn dynamics
        "turn_index": float(turn_index),
        "is_first_turn": 1.0 if turn_index == 0 else 0.0,
        "prev_agent_word_count": float(len(prev_words)),
        "prev_agent_q_count": float(prev_q_marks),
        "len_ratio_to_agent": float(len_ratio_to_agent),
        "agent_content_jaccard": float(agent_content_jaccard),
        "agent_echo_ratio": float(agent_echo_ratio),
        "multi_q_asked": float(multi_q_asked),
        "multi_q_answered_all": float(multi_q_answered_all),
        "prev_user_turn_count": float(len(prev_user_turns)),
        "mean_prev_user_words": float(mean_prev_u_len),
        "delta_words_vs_prev": float(delta_words_vs_prev),
        "delta_words_vs_mean": float(delta_words_vs_mean),
        "self_repeat_jaccard": float(self_repeat_jaccard),
        "delex_word_count": float(len(_WORD_RE.findall(delex))),
        "entity_density_per_word": float(n_ids * inv_words) if n_words else 0.0,
    }
    return feats
