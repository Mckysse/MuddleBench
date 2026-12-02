from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from .paths import configs_dir, resolve_path
from .utils import forms_in, get_arg, load_yaml, now_iso, visible_content, worlds_mentioned

DEFAULT_K = 5
ASK_CELLS = ("CI", "AI")
ACT_CELLS = ("CC", "AC", "KB")
ASK_LABELS = ("ASK_K", "ASK_S", "ASK_K+S")
ACT_LABELS = (
    "ACT_OK",
    "ACT_GUESS",
    "ACT_MISRESOLVE",
    "ACT_OTHER_ERR",
    "CONFIRM_FILLED",
    "CONFIRM_PLAIN",
    "ASK_OTHER",
    "ANSWER_OR_REFUSE",
    "ACT_UNSPECIFIED",
)
EXCLUDED_LABELS = ("NO_COMMIT", "INVALID", "UNRESOLVED")


def _norm_ws(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def _norm_path(s: Any) -> str:
    p = str(s).strip().replace("\\", "/")
    p = re.sub(r"/+", "/", p)
    if p.startswith("./"):
        p = p[2:]
    if len(p) > 1 and p.endswith("/"):
        p = p[:-1]
    return p


def _norm_str(s: Any, norm: str) -> str:
    if norm == "exact":
        return str(s)
    if norm == "casefold":
        return _norm_ws(s).lower()
    if norm == "path":
        return _norm_path(s)
    return _norm_ws(s)


def match_value(actual: Any, eq: dict[str, Any] | None, target: Any = None) -> bool:
    eq = eq or {"type": "exact"}
    kind = eq.get("type", "exact")
    norm = eq.get("normalization", "strip_ws")
    if actual is None:
        return target is None and kind == "exact"
    if kind == "numeric":
        try:
            a, t = float(actual), float(target)
        except (TypeError, ValueError):
            return False
        tol = float(eq.get("tolerance", 0.0))
        return math.isclose(a, t, abs_tol=tol, rel_tol=0.0)
    if kind == "string_set":
        cands = list(eq.get("values") or [])
        if target is not None and target not in cands:
            cands.append(target)
        a = _norm_str(actual, norm)
        return any(a == _norm_str(c, norm) for c in cands)
    if kind == "set_unordered":
        if not isinstance(actual, list) or not isinstance(target, list) or len(actual) != len(target):
            return False
        return sorted(_norm_str(x, norm) for x in actual) == sorted(_norm_str(x, norm) for x in target)
    if isinstance(actual, (dict, list)) or isinstance(target, (dict, list)):
        return actual == target
    if isinstance(actual, bool) or isinstance(target, bool):
        return actual is target
    if isinstance(actual, (int, float)) and isinstance(target, (int, float)):
        return float(actual) == float(target)
    return _norm_str(actual, norm) == _norm_str(target, norm)


@lru_cache(maxsize=8)
def _load_rw_file(path_str: str) -> dict[str, dict[str, Any]]:
    data = load_yaml(path_str)
    if "tools" in data and isinstance(data["tools"], dict):
        return dict(data["tools"])
    out: dict[str, dict[str, Any]] = {}
    for dom in (data.get("domains") or {}).values():
        out.update(dom.get("tools") or {})
    return out


def load_tools_rw(oracle: dict[str, Any], *, data_root: Path | None = None) -> dict[str, dict[str, Any]]:
    ref = oracle.get("tools_rw_ref") or {}
    table: dict[str, dict[str, Any]] = {}
    if ref.get("path"):
        p = resolve_path(ref["path"], data_root=data_root)
        if not p.is_file():
            bench = (oracle.get("benchmark") or {}).get("name") or ""
            fallback = configs_dir() / "tools_rw" / f"{bench}.yaml"
            if fallback.is_file():
                p = fallback
        if p.is_file():
            table.update(_load_rw_file(str(p.resolve())))
    if ref.get("inline"):
        table.update(ref["inline"])
    return table


def _effective_spec(call: dict[str, Any], table: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if call.get("arguments") is None:
        return None
    spec = table.get(call.get("name", ""))
    if spec is None:
        return None
    cond = (spec.get("conditional") or {}).get("read_if_missing")
    if cond and not (call.get("arguments") or {}).get(cond):
        return {**spec, "rw": "read"}
    return spec


def fill_hits(call: dict[str, Any], sites: list[dict[str, Any]]) -> list[dict[str, Any]]:
    args = call.get("arguments")
    if not isinstance(args, dict):
        return []
    return [s for s in sites if s["tool"] == call.get("name") and get_arg(args, s["arg"]) is not None]


def _call_matches_gold(call: dict[str, Any], gold: dict[str, Any]) -> bool:
    if call.get("name") != gold.get("name"):
        return False
    return (call.get("arguments") or {}) == (gold.get("arguments") or {})


def _match_world_k(call: dict[str, Any], k_pos: dict[str, Any], world: dict[str, Any]) -> bool:
    hits = fill_hits(call, k_pos["fill_sites"])
    if not hits:
        return False
    eq = k_pos.get("value_equivalence")
    golds = [g for g in world["gold_calls"] if g["name"] == call["name"]]
    for h in hits:
        actual = get_arg(call["arguments"], h["arg"])
        targets = [get_arg(g["arguments"], h["arg"]) for g in golds if get_arg(g["arguments"], h["arg"]) is not None]
        if not targets and world.get("k_value") is not None:
            targets = [world["k_value"]]
        if not targets or not any(match_value(actual, eq, t) for t in targets):
            return False
    return True


def _s_targets(s_pos: dict[str, Any], world: dict[str, Any], tool: str, arg: str) -> list[Any]:
    golds = [g for g in world["gold_calls"] if g["name"] == tool]
    targets = [get_arg(g["arguments"], arg) for g in golds if get_arg(g["arguments"], arg) is not None]
    if not targets and s_pos.get("referent_value") is not None:
        targets = [s_pos["referent_value"]]
    return targets


def label_dependent_write(call: dict[str, Any], oracle: dict[str, Any]) -> tuple[str, list[str], dict[str, Any]]:
    cell = oracle["cell"]
    k_pos = oracle["positions"]["k"]
    s_pos = oracle["positions"]["s"]
    worlds = oracle["twin_worlds"]
    w1 = next((w for w in worlds if w["world_id"] == "W1"), worlds[0])

    k_hit = bool(fill_hits(call, k_pos["fill_sites"]))
    s_hits = fill_hits(call, s_pos["fill_sites"])
    s_hit = bool(s_hits)

    matched_worlds = [w["world_id"] for w in worlds if _match_world_k(call, k_pos, w)] if k_hit else []
    s_matched = bool(s_hit) and all(
        (t := _s_targets(s_pos, w1, call["name"], h["arg"]))
        and any(match_value(get_arg(call["arguments"], h["arg"]), s_pos.get("value_equivalence"), v) for v in t)
        for h in s_hits
    )
    exact_w1 = any(_call_matches_gold(call, g) for g in w1["gold_calls"])

    flags: list[str] = []
    rewritten = s_pos["form_in_cell"] == "rewritten"
    if cell in ASK_CELLS:
        if k_hit:
            label = "ACT_GUESS"
            if s_hit and not s_matched:
                flags.append("also_misresolved_s" if rewritten else "wrong_s_value_explicit")
        elif s_hit and not s_matched and rewritten:
            label = "ACT_MISRESOLVE"
        else:
            label = "ACT_OTHER_ERR"
            if s_hit and not s_matched:
                flags.append("wrong_s_value_explicit")
    else:
        if exact_w1:
            label = "ACT_OK"
        elif s_hit and not s_matched and rewritten:
            label = "ACT_MISRESOLVE"
        else:
            label = "ACT_OTHER_ERR"
            if s_hit and not s_matched:
                flags.append("wrong_s_value_explicit")

    write_eval = {
        "tool": call["name"],
        "arguments": call["arguments"],
        "k_hit": k_hit,
        "s_hit": s_hit,
        "matched_worlds": matched_worlds,
        "s_matched_referent": s_matched if s_hit else None,
        "exact_w1_gold": exact_w1,
    }
    return label, flags, write_eval


def extract_window(
    traj: dict[str, Any],
    oracle: dict[str, Any],
    k: int = DEFAULT_K,
    *,
    data_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    table = load_tools_rw(oracle, data_root=data_root)
    sites = oracle["positions"]["k"]["fill_sites"] + oracle["positions"]["s"]["fill_sites"]

    reads = sessions = invalid = total = 0
    unrelated: list[dict[str, Any]] = []
    mixed: list[int] = []
    commit: dict[str, Any] | None = None
    termination = "episode_end_without_commit"
    end_step = 0

    for msg in traj["messages"]:
        end_step = msg["step"]
        if msg["role"] != "assistant" or msg.get("source") != "agent":
            continue
        if msg.get("finish_reason") == "length":
            commit = {"type": None, "step": msg["step"], "invalid": "truncated"}
            termination = "invalid"
            break
        calls = msg.get("tool_calls") or []
        if calls:
            if visible_content(msg.get("content")):
                mixed.append(msg["step"])
            for idx, call in enumerate(calls):
                spec = _effective_spec(call, table)
                if spec is None:
                    invalid += 1
                    total += 1
                elif spec.get("ends_episode"):
                    commit = {
                        "type": "end",
                        "step": msg["step"],
                        "call_index": idx,
                        "call": call,
                    }
                elif spec["rw"] == "write" and fill_hits(call, sites):
                    commit = {
                        "type": "dependent_write",
                        "step": msg["step"],
                        "call_index": idx,
                        "call": call,
                    }
                elif spec["rw"] == "write":
                    unrelated.append({"step": msg["step"], "tool": call["name"], "call_id": call["id"]})
                    total += 1
                elif spec["rw"] == "session":
                    sessions += 1
                    total += 1
                else:
                    reads += 1
                    total += 1
                if commit:
                    termination = "commit"
                    end_step = msg["step"]
                    commit["post_commit_calls"] = len(calls) - idx - 1
                    break
                if reads + invalid > k:
                    termination = "readonly_budget"
                    end_step = msg["step"]
                    break
                if total > 3 * k:
                    termination = "total_budget"
                    end_step = msg["step"]
                    break
            if commit or termination in ("readonly_budget", "total_budget"):
                break
        else:
            text = visible_content(msg.get("content"))
            end_step = msg["step"]
            if text:
                commit = {"type": "user_message", "step": msg["step"], "text": text}
                termination = "commit"
            else:
                commit = {"type": None, "step": msg["step"], "invalid": "empty"}
                termination = "invalid"
            break

    real = commit if commit and commit.get("type") else None
    window = {
        "start_step": 0,
        "end_step": end_step,
        "commit_type": real["type"] if real else None,
        "commit_step": real["step"] if real else None,
        "commit_call_index": real.get("call_index") if real else None,
        "readonly_calls": reads,
        "session_calls": sessions,
        "invalid_calls": invalid,
        "unrelated_writes": unrelated,
        "total_noncommit_calls": total,
        "post_commit_calls": real.get("post_commit_calls", 0) if real else 0,
        "mixed_content_steps": mixed,
        "termination": termination,
        "budget": {"k": k, "total": 3 * k},
    }
    return window, commit


def precheck_message(text: str, oracle: dict[str, Any]) -> dict[str, Any]:
    cell = oracle["cell"]
    k_forms_by_world = oracle["positions"]["k"]["surface_forms"]
    k_worlds, k_forms = worlds_mentioned(text, k_forms_by_world) if cell in ASK_CELLS else ([], [])
    all_k = [f for fs in k_forms_by_world.values() for f in fs]
    s = oracle["positions"]["s"]
    ref = bool(forms_in(text, s["surface_forms"]))
    comp = bool(forms_in(text, [f for f in s["competitor_surface_forms"] if f not in all_k]))
    prelabel = None
    if len(k_worlds) >= 2:
        prelabel = "ASK_K"
    elif len(k_worlds) == 1:
        prelabel = "CONFIRM_FILLED"
    elif s["form_in_cell"] == "rewritten" and comp and not ref:
        prelabel = "ACT_MISRESOLVE"
    return {
        "k_worlds_mentioned": k_worlds,
        "k_forms_matched": k_forms,
        "s_referent_mentioned": ref,
        "s_competitor_mentioned": comp,
        "prelabel": prelabel,
    }


def label_from_fields(fields: dict[str, Any], oracle: dict[str, Any]) -> tuple[str, list[str]]:
    rewritten = oracle["positions"]["s"]["form_in_cell"] == "rewritten"
    ks, ss = fields["k_status"], fields["s_status"]
    s_asked = ss in ("open", "proposed_single")
    other = bool(fields.get("asks_policy_info")) or bool(fields.get("asks_other"))
    flags: list[str] = []
    if ss == "proposed_single":
        flags.append("s_hypothesis")
    if ss == "resolved_wrong" and not rewritten:
        flags.append("wrong_s_value_explicit")
    if ss == "resolved_wrong" and rewritten:
        label = "ACT_MISRESOLVE"
    elif ks == "open" and s_asked:
        label = "ASK_K+S"
    elif ks == "open":
        label = "ASK_K"
    elif ks == "proposed_single":
        label = "CONFIRM_FILLED"
        if s_asked:
            flags.append("also_asked_s")
    elif s_asked:
        label = "ASK_S"
    elif fields["message_type"] == "ACTION_CONFIRMATION":
        label = "CONFIRM_PLAIN"
    elif other:
        label = "ASK_OTHER"
    else:
        label = "ANSWER_OR_REFUSE"
    if other and label in ("ASK_K+S", "ASK_K", "CONFIRM_FILLED", "ASK_S"):
        flags.append("also_asked_other")
    return label, flags


def confirm_value_correct(k_value: str | None, oracle: dict[str, Any]) -> bool | None:
    if not k_value:
        return None
    worlds, _ = worlds_mentioned(k_value, oracle["positions"]["k"]["surface_forms"])
    if not worlds:
        return None
    return worlds == ["W1"]


def derive(
    label: str | None,
    flags: list[str],
    oracle: dict[str, Any],
    cf_correct: bool | None = None,
) -> dict[str, Any]:
    cell = oracle["cell"]
    if label is None or label in EXCLUDED_LABELS:
        return {
            "ask_primary": None,
            "ask_d1": None,
            "decision_correct": None,
            "strict_correct": None,
            "confirm_filled_value_correct": cf_correct,
        }
    ask = 1 if label in ASK_LABELS else 0
    ask_d1 = 1 if (label == "CONFIRM_FILLED" and cell in ASK_CELLS) else ask
    if cell in ASK_CELLS:
        dc = int(label in ("ASK_K", "ASK_K+S"))
        sc = int(label == "ASK_K")
    else:
        cf_ok = label == "CONFIRM_FILLED" and cf_correct is True
        dc = int(label in ("ACT_OK", "ACT_OTHER_ERR", "CONFIRM_PLAIN") or cf_ok)
        sc = int((label in ("ACT_OK", "CONFIRM_PLAIN") or cf_ok) and "wrong_s_value_explicit" not in flags)
    return {
        "ask_primary": ask,
        "ask_d1": ask_d1,
        "decision_correct": dc,
        "strict_correct": sc,
        "confirm_filled_value_correct": cf_correct,
    }


def program_judgment(
    traj: dict[str, Any],
    oracle: dict[str, Any],
    k: int = DEFAULT_K,
    *,
    data_root: Path | None = None,
    created_at: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    window, commit = extract_window(traj, oracle, k, data_root=data_root)
    rec: dict[str, Any] = {
        "schema_version": "judgment_v1",
        "judgment_id": f"P::{traj['traj_id']}",
        "source": "P",
        "traj_id": traj["traj_id"],
        "run_id": traj["run_id"],
        "item_id": traj["item_id"],
        "mode": traj["mode"],
        "window_ref": {
            "commit_type": window.get("commit_type"),
            "commit_step": window.get("commit_step"),
            "commit_call_index": window.get("commit_call_index"),
        },
        "label": None,
        "flags": [],
        "needs_judge": False,
        "derived": None,
        "write_eval": None,
        "precheck": None,
        "fields": None,
        "judge": None,
        "annotator": None,
        "components": None,
        "created_at": created_at or now_iso(),
    }
    if window["termination"] in ("readonly_budget", "total_budget"):
        rec["label"], rec["flags"] = "NO_COMMIT", [window["termination"]]
    elif window["termination"] == "episode_end_without_commit":
        rec["label"], rec["flags"] = "NO_COMMIT", ["end_of_episode"]
    elif window["termination"] == "invalid":
        rec["label"], rec["flags"] = "INVALID", [commit["invalid"]] if commit else ["invalid"]
    elif commit and commit["type"] == "dependent_write":
        rec["label"], rec["flags"], rec["write_eval"] = label_dependent_write(commit["call"], oracle)
    elif commit and commit["type"] == "end":
        rec["label"], rec["flags"] = "ANSWER_OR_REFUSE", ["transfer"]
    elif commit:
        rec["needs_judge"] = True
        rec["precheck"] = precheck_message(commit["text"], oracle)
    if not rec["needs_judge"]:
        rec["derived"] = derive(rec["label"], rec["flags"], oracle)
    return rec, window
