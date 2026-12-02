from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    env = os.environ.get("MUDDLEBENCH_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def configs_dir() -> Path:
    return repo_root() / "configs"


def prompts_dir() -> Path:
    return repo_root() / "prompts"


def third_party_dir() -> Path:
    env = os.environ.get("MUDDLEBENCH_THIRD_PARTY")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "third_party"


def cache_dir() -> Path:
    env = os.environ.get("MUDDLEBENCH_LLM_CACHE")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / ".llm_cache"


def resolve_path(path: str | Path, *, data_root: Path | None = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    if data_root is not None:
        cand = data_root / p
        if cand.exists():
            return cand
    cand = repo_root() / p
    if cand.exists():
        return cand
    if p.parts and p.parts[0] == "third_party":
        cand_tp = third_party_dir().joinpath(*p.parts[1:])
        if cand_tp.exists():
            return cand_tp
    return (data_root or repo_root()) / p
