"""Minimal thread-safe Vertex AI callers (gcloud ADC token) with spend tracking.

`chat()` uses the OpenAI-compatible endpoint (Gemini and open-weight MaaS
models); `claude()` uses Anthropic rawPredict. Prices are list-price estimates.
"""

from __future__ import annotations

import subprocess
import threading
import time
from typing import Any

import httpx

MODELS: dict[str, dict[str, Any]] = {
    "gemini-2.5-flash": {
        "id": "google/gemini-2.5-flash",
        "loc": "us-central1",
        "in": 0.30,
        "out": 2.50,
        "extra": {
            "extra_body": {"google": {"thinking_config": {"thinking_budget": 0}}}
        },
    },
    "llama-4-maverick": {
        "id": "meta/llama-4-maverick-17b-128e-instruct-maas",
        "loc": "us-east5",
        "in": 0.35,
        "out": 1.15,
        "extra": {},
    },
}
CLAUDE = {"id": "claude-sonnet-4-5@20250929", "loc": "us-east5", "in": 3.0, "out": 15.0}

_lock = threading.Lock()
_tok: dict[str, Any] = {"t": None, "proj": None, "exp": 0.0}
SPEND: dict[str, float] = {}


def _auth() -> tuple[str, str]:
    with _lock:
        if _tok["t"] is None or time.time() > _tok["exp"]:
            _tok["t"] = subprocess.check_output(
                ["gcloud", "auth", "print-access-token"], text=True
            ).strip()
            _tok["proj"] = subprocess.check_output(
                ["gcloud", "config", "get-value", "project"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            _tok["exp"] = time.time() + 1500
        return _tok["t"], _tok["proj"]


def _add(key: str, usd: float) -> None:
    with _lock:
        SPEND[key] = SPEND.get(key, 0.0) + usd


def spend_usd() -> float:
    return round(sum(SPEND.values()), 3)


def _post(url: str, body: dict, retries: int = 6) -> dict:
    for attempt in range(retries):
        tok, _ = _auth()
        try:
            r = httpx.post(
                url, json=body, headers={"Authorization": f"Bearer {tok}"}, timeout=120
            )
            if r.status_code in (429, 500, 502, 503, 529):
                time.sleep(min(30, 2**attempt))
                continue
            if r.status_code == 401:
                _tok["exp"] = 0
                continue
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError:
            time.sleep(min(30, 2**attempt))
    return {}


def chat(
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> str:
    m = MODELS[model]
    _, proj = _auth()
    url = (
        f"https://{m['loc']}-aiplatform.googleapis.com/v1/projects/{proj}"
        f"/locations/{m['loc']}/endpoints/openapi/chat/completions"
    )
    body = {
        "model": m["id"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        **m["extra"],
    }
    d = _post(url, body)
    try:
        u = d.get("usage", {})
        _add(
            model,
            (
                u.get("prompt_tokens", 0) * m["in"]
                + u.get("completion_tokens", 0) * m["out"]
            )
            / 1e6,
        )
        return (d["choices"][0]["message"].get("content") or "").strip()
    except (KeyError, IndexError, TypeError):
        return ""


def claude(
    prompt: str, *, max_tokens: int = 16, temperature: float = 0.0, prefill: str = ""
) -> str:
    _, proj = _auth()
    url = (
        f"https://{CLAUDE['loc']}-aiplatform.googleapis.com/v1/projects/{proj}"
        f"/locations/{CLAUDE['loc']}/publishers/anthropic/models/{CLAUDE['id']}:rawPredict"
    )
    d = _post(
        url,
        {
            "anthropic_version": "vertex-2023-10-16",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}]
            + ([{"role": "assistant", "content": prefill}] if prefill else []),
        },
    )
    try:
        u = d.get("usage", {})
        _add(
            "claude-judge",
            (
                u.get("input_tokens", 0) * CLAUDE["in"]
                + u.get("output_tokens", 0) * CLAUDE["out"]
            )
            / 1e6,
        )
        return d["content"][0]["text"].strip()
    except (KeyError, IndexError, TypeError):
        return ""
