from __future__ import annotations

import copy
import json
import os
import random
import threading
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from .paths import cache_dir, configs_dir
from .utils import load_yaml, now_iso, read_json, reasoning_of, sha256_json, write_json


class ModelError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None
    arguments_raw: str = ""
    parse_error: str | None = None


@dataclass
class ChatResult:
    content: str | None
    reasoning: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    usage: dict[str, Any]
    raw_response: dict[str, Any]
    request_hash: str
    cached: bool = False
    latency_s: float = 0.0
    attempts: int = 1
    created_at: str = ""

    def to_message(self, include_reasoning: bool = False) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if include_reasoning and self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_raw or json.dumps(tc.arguments or {})},
                }
                for tc in self.tool_calls
            ]
        return msg


@dataclass
class ModelSpec:
    name: str
    served_name: str
    base_url: str
    api_key: str
    family: str = ""
    tool_safe: bool = False
    max_concurrency: int = 16
    sampling_default: dict[str, Any] = field(default_factory=dict)
    thinking: dict[str, Any] = field(default_factory=dict)
    drop_params: list[str] = field(default_factory=list)
    param_renames: dict[str, str] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)
    rpm_limit: float | None = None

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "ModelSpec":
        base_url = raw.get("base_url") or ""
        if raw.get("base_url_env"):
            base_url = os.environ.get(str(raw["base_url_env"]), "") or base_url
        if not base_url:
            base_url = raw.get("base_url_default") or ""
        api_key = raw.get("api_key") or ""
        if raw.get("api_key_env"):
            api_key = os.environ.get(str(raw["api_key_env"]), "") or api_key
        if not api_key:
            api_key = raw.get("api_key_default") or ""
        return cls(
            name=name,
            served_name=str(raw.get("served_name") or name),
            base_url=str(base_url).strip(),
            api_key=str(api_key).strip(),
            family=str(raw.get("family") or ""),
            tool_safe=bool(raw.get("tool_safe", False)),
            max_concurrency=int(raw.get("max_concurrency") or 16),
            sampling_default=dict(raw.get("sampling_default") or {}),
            thinking={str(k): v for k, v in (raw.get("thinking") or {}).items()},
            drop_params=list(raw.get("drop_params") or []),
            param_renames=dict(raw.get("param_renames") or {}),
            extra_headers={str(k): str(v) for k, v in (raw.get("extra_headers") or {}).items()},
            extra_body=dict(raw.get("extra_body") or {}),
            rpm_limit=float(raw["rpm_limit"]) if raw.get("rpm_limit") else None,
        )


class DiskCache:
    def __init__(self, root: Path | None = None, enabled: bool = True):
        self.root = root or cache_dir()
        self.enabled = enabled

    def _path(self, model: str, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in model)
        return self.root / safe / key[:2] / f"{key}.json"

    def get(self, model: str, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        p = self._path(model, key)
        if not p.is_file():
            return None
        try:
            return read_json(p)
        except Exception:
            return None

    def put(self, model: str, key: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        write_json(self._path(model, key), payload)


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
    if not raw_calls:
        return []
    out: list[ToolCall] = []
    for i, call in enumerate(raw_calls):
        fn = call.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args, raw_str, err = raw_args, json.dumps(raw_args, ensure_ascii=False), None
        else:
            raw_str = raw_args if isinstance(raw_args, str) else ""
            try:
                parsed = json.loads(raw_str) if raw_str.strip() else {}
                if isinstance(parsed, dict):
                    args, err = parsed, None
                else:
                    args, err = None, f"arguments decoded to {type(parsed).__name__}"
            except json.JSONDecodeError as exc:
                args, err = None, f"JSONDecodeError: {exc}"
        out.append(
            ToolCall(
                id=str(call.get("id") or f"call_{i}"),
                name=str(fn.get("name") or ""),
                arguments=args,
                arguments_raw=raw_str,
                parse_error=err,
            )
        )
    return out


class ChatClient:
    def __init__(
        self,
        spec: ModelSpec,
        *,
        thinking: str | None = None,
        use_cache: bool = True,
        timeout: float = 600.0,
        max_retries: int = 5,
        max_concurrency: int | None = None,
    ):
        self.spec = spec
        self.thinking = thinking
        self.base_urls = [u.strip().rstrip("/") for u in spec.base_url.split(",") if u.strip()]
        if not self.base_urls:
            raise ModelError(f"Model '{spec.name}' has no base_url configured.")
        self._url_idx = 0
        self._url_lock = threading.Lock()
        self.mode_spec = self._resolve_thinking_mode()
        self.cache = DiskCache(enabled=use_cache)
        self.max_retries = max_retries
        self.max_concurrency = max_concurrency or spec.max_concurrency
        self._sem = threading.BoundedSemaphore(self.max_concurrency)
        self._rate_lock = threading.Lock()
        self._next_at = 0.0
        self._http = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=30.0),
            limits=httpx.Limits(max_connections=self.max_concurrency + 4, max_keepalive_connections=self.max_concurrency),
        )

    def _resolve_thinking_mode(self) -> dict[str, Any]:
        t = self.thinking
        if t is None:
            default = self.spec.thinking.get("default")
            if isinstance(default, str):
                t = default
                self.thinking = t
        if t and isinstance(self.spec.thinking.get(t), dict):
            return dict(self.spec.thinking[t])
        return {}

    def sampling_defaults(self) -> dict[str, Any]:
        base = dict(self.spec.sampling_default)
        mode_sampling = dict(self.mode_spec.get("sampling") or {})
        return {**base, **mode_sampling}

    def build_body(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        **params: Any,
    ) -> dict[str, Any]:
        msgs = copy.deepcopy(list(messages))
        sys_prompt = self.mode_spec.get("system_prompt")
        if sys_prompt:
            if msgs and msgs[0].get("role") in ("system", "developer"):
                msgs[0]["content"] = f"{sys_prompt}\n\n{msgs[0].get('content') or ''}"
            else:
                msgs.insert(0, {"role": "system", "content": sys_prompt})
        body: dict[str, Any] = {"model": self.spec.served_name, "messages": msgs}
        if tools:
            body["tools"] = list(tools)
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        body.update(self.sampling_defaults())
        mode_extra = {k: v for k, v in self.mode_spec.items() if k not in ("sampling", "system_prompt")}
        body = _deep_merge(body, self.spec.extra_body)
        body = _deep_merge(body, mode_extra)
        extra_body = params.pop("extra_body", None) or {}
        for k, v in params.items():
            if v is not None:
                body[k] = v
        body = _deep_merge(body, extra_body)
        for k in self.spec.drop_params:
            body.pop(k, None)
        for old, new in self.spec.param_renames.items():
            if old in body:
                body[new] = body.pop(old)
        return body

    def _next_url(self) -> str:
        with self._url_lock:
            url = self.base_urls[self._url_idx % len(self.base_urls)]
            self._url_idx += 1
            return f"{url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", **self.spec.extra_headers}
        if self.spec.api_key:
            h["Authorization"] = f"Bearer {self.spec.api_key}"
        return h

    def _throttle(self) -> None:
        if not self.spec.rpm_limit:
            return
        interval = 60.0 / self.spec.rpm_limit
        with self._rate_lock:
            now = time.monotonic()
            ready = max(now, self._next_at)
            self._next_at = ready + interval
        if ready > now:
            time.sleep(ready - now)

    def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], int]:
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                with self._sem:
                    resp = self._http.post(self._next_url(), headers=self._headers(), json=body)
                if resp.status_code == 200:
                    return resp.json(), attempt
                if resp.status_code in (408, 409, 429) or resp.status_code >= 500:
                    last_err = ModelError(f"HTTP {resp.status_code}: {resp.text[:500]}", status=resp.status_code)
                else:
                    raise ModelError(f"HTTP {resp.status_code}: {resp.text[:500]}", status=resp.status_code)
            except httpx.HTTPError as exc:
                last_err = ModelError(f"{type(exc).__name__}: {exc}")
            if attempt < self.max_retries:
                time.sleep(min(30.0, (1.8 ** attempt) + random.uniform(0.0, 0.5)))
        raise last_err or ModelError("Request failed")

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        cache_salt: Any = None,
        use_cache: bool = True,
        **params: Any,
    ) -> ChatResult:
        seed = params.get("seed")
        body = self.build_body(messages, tools=tools, tool_choice=tool_choice, **params)
        req_hash = sha256_json({"model": self.spec.name, "served_name": self.spec.served_name, "body": body, "salt": [cache_salt, seed]})
        if use_cache and self.cache.enabled:
            hit = self.cache.get(self.spec.name, req_hash)
            if hit and "response" in hit:
                return self._parse_response(hit["response"], req_hash, cached=True, latency=hit.get("latency_s", 0.0), attempts=0, created_at=hit.get("created_at", ""))
        t0 = time.monotonic()
        raw, attempts = self._post(body)
        latency = time.monotonic() - t0
        created = now_iso()
        res = self._parse_response(raw, req_hash, cached=False, latency=latency, attempts=attempts, created_at=created)
        if use_cache and self.cache.enabled:
            self.cache.put(self.spec.name, req_hash, {"request": body, "response": raw, "latency_s": latency, "created_at": created})
        return res

    def _parse_response(
        self,
        raw: dict[str, Any],
        req_hash: str,
        *,
        cached: bool,
        latency: float,
        attempts: int,
        created_at: str,
    ) -> ChatResult:
        try:
            choice = raw["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError(f"Malformed chat completion response: {str(raw)[:400]}") from exc
        return ChatResult(
            content=msg.get("content"),
            reasoning=reasoning_of(msg),
            tool_calls=_parse_tool_calls(msg.get("tool_calls")),
            finish_reason=choice.get("finish_reason"),
            usage=raw.get("usage") or {},
            raw_response=raw,
            request_hash=req_hash,
            cached=cached,
            latency_s=latency,
            attempts=attempts,
            created_at=created_at,
        )

    def batch_chat(
        self,
        requests: Iterable[dict[str, Any]],
        *,
        workers: int | None = None,
        return_exceptions: bool = True,
        on_result: Callable[[int, Any], None] | None = None,
    ) -> list[Any]:
        reqs = list(requests)
        results: list[Any] = [None] * len(reqs)

        def run_one(idx: int) -> None:
            try:
                results[idx] = self.chat(**reqs[idx])
            except Exception as exc:
                if not return_exceptions:
                    raise
                results[idx] = exc
            if on_result:
                on_result(idx, results[idx])

        with ThreadPoolExecutor(max_workers=workers or self.max_concurrency) as pool:
            for fut in [pool.submit(run_one, i) for i in range(len(reqs))]:
                fut.result()
        return results

    def close(self) -> None:
        self._http.close()


def load_model_registry(models_file: str | Path | None = None) -> dict[str, ModelSpec]:
    if models_file is None:
        default_path = configs_dir() / "models.yaml"
        models_file = default_path if default_path.is_file() else (configs_dir() / "models.example.yaml")
    data = load_yaml(models_file) or {}
    raw_models = data.get("models") or data
    return {str(name): ModelSpec.from_dict(str(name), cfg or {}) for name, cfg in raw_models.items()}


def get_client(
    model_name: str,
    *,
    models_file: str | Path | None = None,
    thinking: str | None = None,
    use_cache: bool = True,
    max_concurrency: int | None = None,
) -> ChatClient:
    registry = load_model_registry(models_file)
    if model_name not in registry:
        raise KeyError(f"Model '{model_name}' not found in {models_file or 'configs/models.yaml'}. Available: {sorted(registry)}")
    return ChatClient(registry[model_name], thinking=thinking, use_cache=use_cache, max_concurrency=max_concurrency)
