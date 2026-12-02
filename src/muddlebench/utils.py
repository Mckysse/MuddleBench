from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_TOOL_SAFE_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | os.PathLike[str], obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def iter_jsonl(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, p)
    return n


def load_yaml(path: str | os.PathLike[str]) -> Any:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def visible_content(content: str | None) -> str:
    text = _THINK_BLOCK.sub("", content or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def reasoning_of(message: dict[str, Any]) -> str | None:
    return message.get("reasoning_content") or message.get("reasoning")


def extract_last_json(content: str | None) -> Any:
    text = content or ""
    for block in reversed(_FENCE.findall(text)):
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    text = text[-50000:]
    best: tuple[int, int, Any] | None = None
    for start, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            value, length = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        key = (length, -start)
        if best is None or key > best[:2]:
            best = (length, -start, value)
    return best[2] if best else None


def forms_in(text: str, forms: Iterable[str]) -> list[str]:
    hits = []
    low = (text or "").lower()
    for form in forms:
        fl = str(form).lower()
        if not fl:
            continue
        if fl.isdigit() or len(fl) < 4:
            if re.search(rf"(?<![0-9a-z]){re.escape(fl)}(?![0-9a-z])", low):
                hits.append(form)
        elif fl in low:
            hits.append(form)
    return hits


def worlds_mentioned(text: str, surface_forms: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    worlds: list[str] = []
    matched: list[str] = []
    for world, forms in surface_forms.items():
        hits = forms_in(text, forms)
        if hits:
            worlds.append(world)
            matched.extend(hits)
    return sorted(worlds), matched


def get_arg(args: Any, dotted: str) -> Any:
    cur: Any = args or {}
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def make_tool_safe_map(tools: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    out = copy.deepcopy(tools)
    reverse_map: dict[str, str] = {}
    used: set[str] = set()
    for entry in out:
        fn = entry.get("function") if entry.get("type") == "function" else entry
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        orig = str(fn["name"])
        safe = orig if _TOOL_SAFE_RE.match(orig) else re.sub(r"[^a-zA-Z0-9_-]", "__", orig)[:64]
        base = safe or "tool"
        idx = 1
        while safe in used and reverse_map.get(safe) != orig:
            suffix = f"_{idx}"
            safe = f"{base[:64 - len(suffix)]}{suffix}"
            idx += 1
        used.add(safe)
        reverse_map[safe] = orig
        fn["name"] = safe
    return out, reverse_map
