"""Zero-dependency OpenAI-compatible Chat Completions backend for QueueLab.

Works with OpenAI, OpenRouter, Ollama, vLLM, MLX server, LM Studio, Groq, and Together
using Python stdlib only (`urllib.request`).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any


def _strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
    if fence:
        return fence.group(1).strip()
    return cleaned


def _post_chat_completion(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float = 45.0,
    retries: int = 2,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            last_error = RuntimeError(f"HTTP {exc.code} from {url}: {body}")
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise last_error from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = RuntimeError(f"Request failed for {url}: {exc}")
            if attempt == retries:
                raise last_error from exc
        time.sleep(0.3 * (2**attempt))
    raise last_error or RuntimeError(f"Request failed for {url}")


def load_openai_compat_backend(
    prompt: str,
    prompt_sha256: str,
    *,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    temperature: float = 0.0,
    max_tokens: int = 160,
    timeout_s: float = 45.0,
):
    resolved_base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
    endpoint = f"{resolved_base}/chat/completions"

    def choose(context, turns):
        history = [{"action": turn["raw"], "observation": turn["result"]} for turn in turns]
        request = json.dumps({"opening": context, "history": history}, ensure_ascii=False)
        headers = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"
        body = _post_chat_completion(
            endpoint,
            {
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Investigation state:\n{request}"},
                ],
            },
            headers=headers,
            timeout_s=timeout_s,
        )
        choices = body.get("choices") or []
        content = choices[0].get("message", {}).get("content") if choices else None
        if not isinstance(content, str):
            raise RuntimeError("OpenAI-compatible response missing choices[0].message.content")
        return _strip_json_fence(content)

    metadata = {
        "kind": "openai-compat",
        "label": f"OpenAI-compatible model ({model})",
        "model": model,
        "base_url": resolved_base,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt_sha256": prompt_sha256,
    }
    return choose, metadata
