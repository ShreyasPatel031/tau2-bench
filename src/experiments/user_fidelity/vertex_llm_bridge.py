"""Lightweight LiteLLM CustomLLM bridge for GCP Vertex AI ADC (`gcloud` token).

Allows running multi-family (`Gemini 2.5 Pro/Flash/Flash-Lite` + `Claude Sonnet 4.5`
+ `Claude Haiku 4.5`) `tau2` simulations in `src/experiments/user_fidelity/`
using the VM's GCP service account without modifying `uv.lock` (`UV_FROZEN=1`).
"""

from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import threading
import time
import uuid
from typing import Any, Optional

import httpx
import litellm
from litellm import CustomLLM
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    Function,
    Message,
    ModelResponse,
    Usage,
)

_TOKEN_CACHE: dict[str, Any] = {"token": None, "expires_at": 0.0, "project": None}

# Global spend tracker + hard circuit breaker so runs never exceed budget cap
_SPEND_TRACKER: dict[str, Any] = {
    "total_usd": 0.0,
    "budget_cap_usd": float(os.getenv("TAU2_VBRIDGE_MAX_USD", "120.0")),
    "by_model": {},
}

_MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "gpt-oss-120b-maas": (0.09, 0.36),
}

_THROTTLED = [0]
_RR = itertools.count(random.randrange(1000))


def _openapi_base(project: str, short_model: str, sticky: Optional[str] = None) -> str:
    """Vertex OpenAI-compatible base URL.

    `TAU2_VBRIDGE_LOCATIONS` (comma list, Gemini only) spreads calls round-robin
    over regions, since each region has its own throughput quota.
    """
    locs = [
        x.strip()
        for x in os.environ.get("TAU2_VBRIDGE_LOCATIONS", "").split(",")
        if x.strip()
    ]
    loc = "global"
    if locs and "gemini" in short_model and "/" not in short_model:
        # Gemini's implicit cache is per region: send calls that share a
        # prompt prefix to the same region so the cached-input discount applies.
        if sticky and os.getenv("TAU2_VBRIDGE_STICKY", "1") != "0":
            import zlib

            # three regions per prefix: keeps the cache warm, still spreads load
            k = zlib.crc32(sticky.encode("utf-8", "ignore")) + next(_RR) % 3
            loc = locs[k % len(locs)]
        else:
            loc = locs[next(_RR) % len(locs)]
    host = (
        "aiplatform.googleapis.com"
        if loc == "global"
        else f"{loc}-aiplatform.googleapis.com"
    )
    return (
        f"https://{host}/v1beta1/projects/{project}/locations/{loc}/endpoints/openapi"
    )


def get_vbridge_throttle_count() -> int:
    return _THROTTLED[0]


_CLIENTS: dict[tuple[str, str], Any] = {}
_CLIENT_LOCK = threading.Lock()


def _shared_client(base: str, token: str) -> Any:
    """One pooled OpenAI client per (endpoint, token).

    LiteLLM otherwise builds a fresh HTTP client and TLS context on every call,
    which is CPU work under the GIL and caps a process near 13 calls/s.
    """
    key = (base, token)
    c = _CLIENTS.get(key)
    if c is None:
        with _CLIENT_LOCK:
            c = _CLIENTS.get(key)
            if c is None:
                import openai

                c = openai.OpenAI(
                    api_key=token,
                    base_url=base,
                    max_retries=0,
                    http_client=httpx.Client(
                        timeout=180.0,
                        limits=httpx.Limits(
                            max_connections=2000, max_keepalive_connections=500
                        ),
                    ),
                )
                if len(_CLIENTS) > 200:
                    _CLIENTS.clear()
                _CLIENTS[key] = c
    return c


def record_vbridge_spend(
    model_key: str,
    prompt_tokens: int,
    completion_tokens: int,
    cache_write: int = 0,
    cache_read: int = 0,
) -> float:
    in_rate, out_rate = (1.0, 5.0)
    for k, rates in _MODEL_PRICING_PER_M.items():
        if k in model_key:
            in_rate, out_rate = rates
            break
    fresh = prompt_tokens - cache_write - cache_read
    cost = (
        (fresh + 1.25 * cache_write + 0.1 * cache_read) * in_rate
        + completion_tokens * out_rate
    ) / 1_000_000.0
    _SPEND_TRACKER["total_usd"] += cost
    rec = _SPEND_TRACKER["by_model"].setdefault(
        model_key, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0}
    )
    rec["calls"] += 1
    rec["prompt_tokens"] += prompt_tokens
    rec["cache_write_tokens"] = rec.get("cache_write_tokens", 0) + cache_write
    rec["cache_read_tokens"] = rec.get("cache_read_tokens", 0) + cache_read
    rec["completion_tokens"] += completion_tokens
    rec["usd"] += cost
    if _SPEND_TRACKER["total_usd"] > _SPEND_TRACKER["budget_cap_usd"]:
        raise RuntimeError(
            f"Hard budget cap reached in VertexADCBridge: "
            f"${_SPEND_TRACKER['total_usd']:.2f} > ${_SPEND_TRACKER['budget_cap_usd']:.2f}"
        )
    return cost


def get_vbridge_spend_summary() -> dict[str, Any]:
    return {
        "total_usd": round(_SPEND_TRACKER["total_usd"], 4),
        "budget_cap_usd": _SPEND_TRACKER["budget_cap_usd"],
        "by_model": {
            k: {**v, "usd": round(v["usd"], 4)}
            for k, v in _SPEND_TRACKER["by_model"].items()
        },
    }


def _strip_json_fence_if_needed(text: Optional[str]) -> Optional[str]:
    if not text:
        return text
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


def get_gcloud_auth(*, force_refresh: bool = False) -> tuple[str, str]:
    """Return `(access_token, project_id)` refreshed every 5 minutes."""
    now = time.time()
    if not force_refresh and _TOKEN_CACHE["token"] and now < _TOKEN_CACHE["expires_at"]:
        return _TOKEN_CACHE["token"], _TOKEN_CACHE["project"]

    token = (
        os.getenv("VERTEX_ACCESS_TOKEN")
        or subprocess.check_output(
            ["gcloud", "auth", "print-access-token"], text=True
        ).strip()
    )
    project = (
        _TOKEN_CACHE["project"]
        or os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("VERTEXAI_PROJECT")
        or subprocess.check_output(
            ["gcloud", "config", "get-value", "project"], text=True
        ).strip()
    )
    _TOKEN_CACHE["token"] = token
    _TOKEN_CACHE["project"] = project
    _TOKEN_CACHE["expires_at"] = now + 300.0
    return token, project


def _openai_to_anthropic_payload(
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    optional_params: dict[str, Any],
) -> dict[str, Any]:
    system_parts: list[str] = []
    anth_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role == "system":
            if content:
                system_parts.append(str(content))
            continue

        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if content:
                blocks.append({"type": "text", "text": str(content)})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    )
                except Exception:
                    parsed_args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                        "name": fn.get("name", ""),
                        "input": parsed_args,
                    }
                )
            if not blocks:
                blocks.append({"type": "text", "text": "..."})
            if anth_messages and anth_messages[-1]["role"] == "assistant":
                anth_messages[-1]["content"].extend(blocks)
            else:
                anth_messages.append({"role": "assistant", "content": blocks})

        elif role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id") or "toolu_unknown",
                "content": str(content or ""),
            }
            if (
                anth_messages
                and anth_messages[-1]["role"] == "user"
                and isinstance(anth_messages[-1]["content"], list)
            ):
                anth_messages[-1]["content"].append(block)
            else:
                anth_messages.append({"role": "user", "content": [block]})

        else:
            txt = str(content) if content else "..."
            block = {"type": "text", "text": txt}
            if anth_messages and anth_messages[-1]["role"] == "user":
                if isinstance(anth_messages[-1]["content"], list):
                    anth_messages[-1]["content"].append(block)
                else:
                    anth_messages[-1]["content"] = [
                        {"type": "text", "text": anth_messages[-1]["content"]},
                        block,
                    ]
            else:
                anth_messages.append({"role": "user", "content": [block]})

    # Anthropic requires the first message to have role == "user"
    if not anth_messages or anth_messages[0]["role"] != "user":
        anth_messages.insert(
            0, {"role": "user", "content": [{"type": "text", "text": "Begin."}]}
        )

    body: dict[str, Any] = {
        "anthropic_version": "vertex-2023-10-16",
        "max_tokens": int(optional_params.get("max_tokens") or 2048),
        "messages": anth_messages,
    }
    if "temperature" in optional_params and optional_params["temperature"] is not None:
        body["temperature"] = float(optional_params["temperature"])
    cache = os.getenv("TAU2_VBRIDGE_CLAUDE_CACHE", "1") != "0"
    if system_parts and cache:
        # Prompt caching: tools render before system, so one breakpoint on the
        # system block caches the tool definitions and the policy together.
        # They are identical on every call of a conversation and across all
        # conversations of a domain. (Silently skipped below the model's
        # minimum cacheable prefix.)
        body["system"] = [
            {
                "type": "text",
                "text": "\n\n".join(system_parts),
                "cache_control": {"type": "ephemeral"},
            }
        ]
    elif system_parts:
        body["system"] = "\n\n".join(system_parts)
    if cache:
        # Second breakpoint on the last block of the conversation so far: each
        # later call of the same conversation reads the whole earlier prefix.
        last = anth_messages[-1]["content"]
        if isinstance(last, list) and last:
            last[-1] = {**last[-1], "cache_control": {"type": "ephemeral"}}

    if tools:
        anth_tools = []
        for t in tools:
            fn = t.get("function") or t
            anth_tools.append(
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                }
            )
        body["tools"] = anth_tools

    return body


class VertexADCBridge(CustomLLM):
    """Routes `vbridge/<model>` through Vertex OpenAPI (Gemini/MaaS) or rawPredict (Claude)."""

    def completion(
        self,
        model: str,
        messages: list,
        api_base: Optional[str] = None,
        custom_prompt_dict: Optional[dict] = None,
        model_response: Optional[ModelResponse] = None,
        print_verbose: Any = None,
        encoding: Any = None,
        api_key: Optional[str] = None,
        logging_obj: Any = None,
        optional_params: Optional[dict] = None,
        acompletion: Any = None,
        litellm_params: Optional[dict] = None,
        logger_fn: Any = None,
        headers: Optional[dict] = None,
        timeout: Optional[float] = None,
        client: Any = None,
    ) -> ModelResponse:
        optional_params = dict(optional_params or {})
        tools = optional_params.pop("tools", None)
        tool_choice = optional_params.pop("tool_choice", None)
        token, project = get_gcloud_auth()

        short_model = model.removeprefix("vbridge/")
        if short_model.startswith("claude-"):
            return self._call_claude_vertex(
                short_model, messages, tools, optional_params, token, project
            )

        # Gemini or MaaS via Vertex OpenAI-compatible ChatCompletions endpoint
        oa_model = (
            f"openai/{short_model}"
            if "/" in short_model
            else f"openai/google/{short_model}"
        )
        sticky = (
            str((messages[0] or {}).get("content") or "")[:4000] if messages else None
        )
        base = _openapi_base(project, short_model, sticky)
        clean_messages: list[dict[str, Any]] = []
        for m in messages:
            cm = dict(m)
            if "tool_calls" in cm and not cm["tool_calls"]:
                cm.pop("tool_calls", None)
            elif cm.get("tool_calls"):
                norm_tcs = []
                for tc in cm["tool_calls"]:
                    tc_d = dict(tc) if isinstance(tc, dict) else tc
                    if isinstance(tc_d, dict):
                        fn = tc_d.get("function") or {}
                        args_v = fn.get("arguments", "{}")
                        if not isinstance(args_v, str):
                            args_v = json.dumps(args_v)
                        norm_tcs.append(
                            {
                                "id": tc_d.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                                "type": "function",
                                "function": {
                                    "name": fn.get("name") or tc_d.get("name", ""),
                                    "arguments": args_v,
                                },
                            }
                        )
                    else:
                        norm_tcs.append(tc_d)
                cm["tool_calls"] = norm_tcs
            clean_messages.append(cm)

        call_kwargs: dict[str, Any] = {
            "model": oa_model,
            "messages": clean_messages,
            "api_base": base,
            "api_key": token,
        }
        if tools:
            call_kwargs["tools"] = tools
        if tool_choice:
            call_kwargs["tool_choice"] = tool_choice
        # Optional: disable Gemini thinking for cheap auxiliary calls
        # (`llm_args={"thinking_budget": 0}`), forwarded as Vertex extra_body.
        tb = optional_params.get("thinking_budget")
        if tb is not None and "gemini" in short_model:
            call_kwargs["extra_body"] = {
                "extra_body": {
                    "google": {"thinking_config": {"thinking_budget": int(tb)}}
                }
            }
        for k in ("temperature", "max_tokens", "top_p", "response_format"):
            if k in optional_params and optional_params[k] is not None:
                # gpt-oss MaaS rejects response_format json_object on some builds; fence stripping handles JSON
                if k == "response_format" and "gpt-oss" in short_model:
                    continue
                call_kwargs[k] = optional_params[k]
        if (
            "gpt-oss" in short_model or "gemini-2.5-pro" in short_model
        ) and "max_tokens" not in call_kwargs:
            call_kwargs["max_tokens"] = 1024

        wants_json = bool(optional_params.get("response_format")) or any(
            m.get("role") == "system"
            and "Your response should be a JSON object" in str(m.get("content", ""))
            for m in messages
        )

        last_exc: Optional[Exception] = None
        for attempt in range(6):
            try:
                resp = litellm.completion(
                    **call_kwargs,
                    client=_shared_client(
                        call_kwargs["api_base"], call_kwargs["api_key"]
                    ),
                )
                break
            except Exception as exc:
                last_exc = exc
                err_s = str(exc)
                if "429" in err_s or "RateLimit" in err_s:
                    _THROTTLED[0] += 1
                    # move to another region instead of waiting on this one
                    call_kwargs["api_base"] = _openapi_base(project, short_model)
                if "401" in err_s or "AuthenticationError" in type(exc).__name__:
                    token, _ = get_gcloud_auth(force_refresh=True)
                    call_kwargs["api_key"] = token
                    continue
                if any(
                    code in err_s
                    for code in (
                        "429",
                        "500",
                        "502",
                        "503",
                        "504",
                        "Timeout",
                        "timeout",
                        "RateLimit",
                    )
                ):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        else:
            raise RuntimeError(
                f"Vertex OpenAPI call failed for {short_model}: {last_exc}"
            )

        resp.model = (
            f"openai/{short_model.split('/')[-1]}"
            if "gpt-oss" in short_model
            else f"gemini/{short_model.split('/')[-1]}"
        )
        usage = getattr(resp, "usage", None)
        record_vbridge_spend(
            short_model,
            int(getattr(usage, "prompt_tokens", 0) or 0),
            int(getattr(usage, "completion_tokens", 0) or 0),
        )
        for ch in resp.choices or []:
            if wants_json and getattr(ch.message, "content", None):
                ch.message.content = _strip_json_fence_if_needed(ch.message.content)
            for tc in getattr(ch.message, "tool_calls", None) or []:
                if getattr(tc, "function", None) and not tc.function.arguments:
                    tc.function.arguments = "{}"
        return resp

    def _call_claude_vertex(
        self,
        claude_model: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        optional_params: dict[str, Any],
        token: str,
        project: str,
    ) -> ModelResponse:
        loc = os.getenv("VERTEX_CLAUDE_LOCATION", "us-east5")
        host = (
            "aiplatform.googleapis.com"
            if loc == "global"
            else f"{loc}-aiplatform.googleapis.com"
        )
        url = (
            f"https://{host}/v1/projects/{project}/locations/{loc}"
            f"/publishers/anthropic/models/{claude_model}:rawPredict"
        )
        payload = _openai_to_anthropic_payload(messages, tools, optional_params)
        req_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                with httpx.Client(timeout=90.0) as client:
                    resp = client.post(url, headers=req_headers, json=payload)
                    if resp.status_code == 401:
                        token, _ = get_gcloud_auth(force_refresh=True)
                        req_headers["Authorization"] = f"Bearer {token}"
                        continue
                    if resp.status_code == 429 or resp.status_code >= 500:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    break
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(
                f"Vertex Claude call failed for {claude_model}: {last_err}"
            )

        text_parts: list[str] = []
        tool_calls: list[ChatCompletionMessageToolCall] = []
        for block in data.get("content", []):
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ChatCompletionMessageToolCall(
                        id=block.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                        type="function",
                        function=Function(
                            name=block.get("name", ""),
                            arguments=json.dumps(block.get("input") or {}),
                        ),
                    )
                )

        content_str = "\n".join(p for p in text_parts if p).strip() or None
        msg = Message(
            role="assistant",
            content=content_str,
            tool_calls=tool_calls if tool_calls else None,
        )
        usage_raw = data.get("usage") or {}
        # input_tokens is only the uncached remainder; cache writes bill at
        # 1.25x and cache reads at 0.1x of the input price.
        fresh = int(usage_raw.get("input_tokens", 0))
        c_write = int(usage_raw.get("cache_creation_input_tokens", 0) or 0)
        c_read = int(usage_raw.get("cache_read_input_tokens", 0) or 0)
        in_tok = fresh + c_write + c_read
        out_tok = int(usage_raw.get("output_tokens", 0))
        record_vbridge_spend(
            claude_model, in_tok, out_tok, cache_write=c_write, cache_read=c_read
        )
        if any(
            m.get("role") == "system"
            and "Your response should be a JSON object" in str(m.get("content", ""))
            for m in messages
        ):
            content_str = _strip_json_fence_if_needed(content_str)
        return ModelResponse(
            id=data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}",
            choices=[
                Choices(
                    finish_reason="tool_calls" if tool_calls else "stop",
                    index=0,
                    message=msg,
                )
            ],
            model=f"anthropic/{claude_model.split('@')[0]}",
            usage=Usage(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
        )


def register_vertex_bridge() -> None:
    """Register `vbridge` custom provider in LiteLLM idempotently."""
    existing = getattr(litellm, "custom_provider_map", None) or []
    if not any(entry.get("provider") == "vbridge" for entry in existing):
        litellm.custom_provider_map = [
            *existing,
            {"provider": "vbridge", "custom_handler": VertexADCBridge()},
        ]
