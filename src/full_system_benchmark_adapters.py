"""Real SLAI and commercial-API adapters for reproducible system benchmarks.

Secrets never appear in request results or metadata; only configured model IDs,
usage counts and bounded error descriptions are returned to the runner.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


PROVIDERS = {
    "openai": {"keys": ("OPENAI_API_KEY",), "model": "OPENAI_MODEL", "url": "https://api.openai.com/v1/chat/completions"},
    "groq": {"keys": ("GROQ_API_KEY",), "model": "GROQ_MODEL", "url": "https://api.groq.com/openai/v1/chat/completions"},
    "openrouter": {"keys": ("OPENROUTER_API_KEY",), "model": "OPENROUTER_MODEL", "url": "https://openrouter.ai/api/v1/chat/completions"},
    "gemini": {"keys": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "model": "GEMINI_MODEL", "url": "https://generativelanguage.googleapis.com/v1beta/models/"},
}


def load_environment(repository: Path, extra_env_file: Path | None = None) -> dict[str, str]:
    """Load conventional .env files without executing them or logging values.

    The current process environment has highest precedence. The parser is
    intentionally literal: it does not evaluate `$...` or escape expansions.
    """
    merged: dict[str, str] = {}
    files = [repository / ".env", repository / ".env.local"]
    if extra_env_file is not None:
        files.append(extra_env_file)
    for path in files:
        if not path.is_file():
            continue
        if path.stat().st_size > 1024 * 1024:
            raise ValueError(f"Environment file exceeds 1 MiB: {path}")
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            item = line.strip()
            if not item or item.startswith("#"):
                continue
            match = re.fullmatch(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", item)
            if match is None:
                continue
            key, value = match.groups()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            merged[key] = value
    merged.update(os.environ)
    return merged


def provider_config(env: Mapping[str, str], explicit_models: Mapping[str, str] | None = None) -> list[dict[str, str | bool]]:
    configured = explicit_models or {}
    output = []
    for provider, contract in PROVIDERS.items():
        key = next((env.get(name, "").strip() for name in contract["keys"] if env.get(name, "").strip()), "")
        model = configured.get(provider) or env.get(str(contract["model"]), "").strip()
        output.append({"provider": provider, "key_present": bool(key), "model": model, "ready": bool(key and model)})
    return output


def discover_models(provider: str, key: str, *, limit: int = 25,
                    timeout: float = 15) -> dict[str, Any]:
    """List advertised IDs via a provider's read-only models endpoint.

    Discovery sends credentials only to the provider's fixed official hostname,
    never to a caller-specified address. A listed model is not necessarily
    available to the account or compatible with chat completions.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown API provider: {provider}")
    if not key:
        return {"provider": provider, "error": "API key not configured", "models": []}
    if not 1 <= limit <= 200:
        raise ValueError("Model discovery limit must be 1..200")
    model_url = str(PROVIDERS[provider]["url"])
    if provider == "gemini":
        url = model_url.rstrip("/")
        headers = {"x-goog-api-key": key}
    else:
        url = model_url.removesuffix("/chat/completions") + "/models"
        headers = {"Authorization": "Bearer " + key}
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            return {"provider": provider, "error": "model list exceeds 2 MiB", "models": []}
        data = json.loads(raw)
        rows = data.get("models" if provider == "gemini" else "data", [])
        models = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            if provider == "gemini" and "generateContent" not in row.get("supportedGenerationMethods", []):
                continue
            name = row.get("name" if provider == "gemini" else "id")
            if isinstance(name, str) and name:
                models.append(name[:200])
        models.sort()
        return {"provider": provider, "models": models[:limit],
                "returned": min(len(models), limit), "truncated": len(models) > limit,
                "note": "Catalog listing does not guarantee access or chat compatibility"}
    except urllib.error.HTTPError as exc:
        return {"provider": provider, "error": f"HTTP {exc.code}", "models": []}
    except (urllib.error.URLError, TimeoutError, ValueError, TypeError, OSError) as exc:
        return {"provider": provider, "error": safe_error(exc, [key]), "models": []}


@dataclass
class Reply:
    text: str = ""
    error: str | None = None
    usage_input: int | None = None
    usage_output: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def safe_error(error: BaseException | str, keys: list[str]) -> str:
    message = str(error)
    for secret in keys:
        if secret and len(secret) > 4:
            message = message.replace(secret, "[REDACTED]")
    message = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9_.-]{12,}", r"\1[REDACTED]", message)
    return message[:500]


class HttpBackend:
    """API backend; commercial providers use fixed documented endpoints."""

    def __init__(self, *, provider: str, model: str, key: str, timeout: float = 60,
                 url: str | None = None, token_limit: int = 256) -> None:
        if provider not in PROVIDERS and provider != "slai-http":
            raise ValueError(f"Unsupported provider: {provider}")
        if not model:
            raise ValueError(f"Model ID required for {provider}")
        if provider != "slai-http" and not key:
            raise ValueError(f"API key missing for {provider}")
        self.provider = provider
        self.model = model
        self.key = key
        self.timeout = timeout
        self.token_limit = token_limit
        self.name = f"{provider}:{model}"
        if provider == "slai-http":
            if not url or urllib.parse.urlsplit(url).scheme not in {"http", "https"}:
                raise ValueError("slai-http requires an explicit HTTP(S) URL")
            self.url = url
        else:
            self.url = str(PROVIDERS[provider]["url"])

    def call(self, prompt: str) -> Reply:
        headers = {"Content-Type": "application/json", "User-Agent": "SLAI-SystemBenchmark/1.0"}
        if self.provider == "gemini":
            headers["x-goog-api-key"] = self.key
            encoded_model = urllib.parse.quote(self.model.removeprefix("models/"), safe="")
            url = self.url + encoded_model + ":generateContent"
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": self.token_limit},
            }
        else:
            if self.key:
                headers["Authorization"] = "Bearer " + self.key
            url = self.url
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            }
            token_field = "max_completion_tokens" if self.provider == "openai" else "max_tokens"
            payload[token_field] = self.token_limit

        try:
            request = urllib.request.Request(
                url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers, method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                return Reply(error="response_exceeded_1MiB_limit")
            parsed = json.loads(raw.decode("utf-8"))
            if self.provider == "gemini":
                parts = ((parsed.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
                text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
                usage = parsed.get("usageMetadata") or {}
                tokens_in = usage.get("promptTokenCount")
                tokens_out = usage.get("candidatesTokenCount")
            else:
                choices = parsed.get("choices") or []
                message = (choices[0].get("message") or {}) if choices else {}
                content = message.get("content")
                if isinstance(content, list):
                    text = "".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
                else:
                    text = content if isinstance(content, str) else ""
                usage = parsed.get("usage") or {}
                tokens_in = usage.get("prompt_tokens")
                tokens_out = usage.get("completion_tokens")
            if not text.strip():
                return Reply(error="provider_returned_no_text", metadata={"model": parsed.get("model", self.model)})
            return Reply(text=text, usage_input=int(tokens_in) if tokens_in is not None else None,
                         usage_output=int(tokens_out) if tokens_out is not None else None,
                         metadata={"model": parsed.get("model", self.model)})
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read(512).decode("utf-8", errors="replace")
            except Exception:
                body = ""
            return Reply(error=safe_error(f"HTTP {exc.code}: {body}", [self.key]))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return Reply(error=safe_error(exc, [self.key]))


class CommandBackend:
    """Command receives JSON on stdin and must return JSON with a text field."""

    def __init__(self, argv: list[str], *, timeout: float = 60, token_limit: int = 256) -> None:
        if not argv or not all(isinstance(item, str) and item for item in argv):
            raise ValueError("--slai-command must be a nonempty JSON string array")
        self.argv = argv
        self.timeout = timeout
        self.token_limit = token_limit
        self.name = "slai-command"

    def call(self, prompt: str) -> Reply:
        try:
            completed = subprocess.run(
                self.argv, input=json.dumps({"prompt": prompt, "max_output_tokens": self.token_limit}),
                text=True, capture_output=True, timeout=self.timeout, check=False,
            )
            if completed.returncode != 0:
                return Reply(error=f"command_exit_{completed.returncode}: {completed.stderr[-200:]}")
            result = json.loads(completed.stdout)
            if not isinstance(result, dict) or not isinstance(result.get("text"), str):
                return Reply(error="command_response_missing_text")
            usage = result.get("usage") or {}
            if not isinstance(usage, dict):
                return Reply(error="command_usage_must_be_object")
            return Reply(text=result["text"],
                         usage_input=int(usage["input_tokens"]) if usage.get("input_tokens") is not None else None,
                         usage_output=int(usage["output_tokens"]) if usage.get("output_tokens") is not None else None)
        except (subprocess.TimeoutExpired, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return Reply(error=safe_error(exc, []))


_NATIVE_BOT: Any = None
_NATIVE_START_ERROR: str | None = None


def native_call(work: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Run in a spawned worker process; each process owns its LANTRA session."""
    global _NATIVE_BOT, _NATIVE_START_ERROR
    prompt, settings = work
    if _NATIVE_START_ERROR is not None:
        return Reply(error=_NATIVE_START_ERROR).to_dict()
    if _NATIVE_BOT is None:
        try:
            from slailm import SLAILM, SLAILMSettings

            _NATIVE_BOT = SLAILM(SLAILMSettings(
                checkpoint=settings.get("checkpoint"),
                device=settings.get("device"),
                max_output_tokens=settings.get("max_output_tokens"),
                feedback_prompt=False,
                auto_export_feedback=False,
                max_regenerations=0,
                context_turns=0,
            ))
        except Exception as exc:
            _NATIVE_START_ERROR = safe_error(exc, [])
            return Reply(error="native_start_failed: " + _NATIVE_START_ERROR).to_dict()
    try:
        result = _NATIVE_BOT.respond(prompt)
        return Reply(
            text=result.response,
            metadata={
                "agents": list(result.participating_agents),
                "regeneration_count": result.regeneration_count,
                "failsafe_used": result.failsafe_used,
                "native_latency_ms": result.latency_ms,
            },
        ).to_dict()
    except Exception as exc:
        return Reply(error="native_task_failed: " + safe_error(exc, [])).to_dict()


__all__ = [
    "PROVIDERS", "Reply", "HttpBackend", "CommandBackend", "load_environment",
    "provider_config", "discover_models", "native_call", "safe_error",
]
