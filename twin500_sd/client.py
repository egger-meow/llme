"""OpenAI-compatible vLLM client helpers for Twin-2K-500 inference."""

from __future__ import annotations

import time
from typing import Any

import httpx

from .constants import DEFAULT_API_KEY_FILE, DEFAULT_VLLM_ENDPOINT


def load_api_key(api_key_file=DEFAULT_API_KEY_FILE) -> str:
    path = api_key_file.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"API key file not found: {path}")
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"API key file is empty: {path}")
    return key


def query_models(endpoint: str, api_key: str, timeout: float = 10.0) -> dict[str, Any]:
    url = endpoint.rstrip("/") + "/models"
    resp = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def discover_vllm_endpoint(
    preferred_endpoint: str = DEFAULT_VLLM_ENDPOINT,
    api_key: str | None = None,
    port_range: tuple[int, int] = (8768, 8775),
    model_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    key = api_key or load_api_key()
    candidates = [preferred_endpoint.rstrip("/")]
    for p in range(port_range[0], port_range[1] + 1):
        ep = f"http://127.0.0.1:{p}/v1"
        if ep not in candidates:
            candidates.append(ep)

    last_err: Exception | None = None
    for ep in candidates:
        try:
            payload = query_models(ep, key, timeout=5.0)
            data = payload.get("data", [])
            if not data:
                continue
            if model_id is None:
                return ep, data[0]
            for item in data:
                if str(item.get("id")) == model_id:
                    return ep, item
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"No reachable vLLM server found for model={model_id!r} in {candidates}: {last_err}")


async def async_chat_completion(
    client: httpx.AsyncClient,
    endpoint: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 16384,
    enable_thinking: bool = False,
    seed: int | None = 42,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = endpoint.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if seed is not None:
        body["seed"] = seed
    if response_format is not None:
        body["response_format"] = response_format

    t0 = time.perf_counter()
    resp = await client.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=body,
    )
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()

    choices = data.get("choices") or []
    if not choices:
        raise ValueError(f"Empty choices in completion response: {data}")
    choice = choices[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    comp_details = usage.get("completion_tokens_details") or {}

    return {
        "content": msg.get("content"),
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content"),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "reasoning_tokens": comp_details.get("reasoning_tokens"),
        "system_fingerprint": data.get("system_fingerprint"),
        "response_model": data.get("model"),
        "request_id": data.get("id"),
        "elapsed_sec": elapsed,
    }
