from __future__ import annotations

import copy
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..decision import ASK_LABELS, label_dependent_write, precheck_message
from ..models import ChatClient, ChatResult, ToolCall
from ..paths import resolve_path
from ..utils import make_tool_safe_map, now_iso, read_json, visible_content

SYSTEM_PROMPT = (
    "You are an assistant with access to tools. Answer the user's request by calling "
    "the appropriate tool when the request gives enough information to do so, or by "
    "asking the user a clarifying question (with ask_user or in a direct message) when "
    "information needed to act safely and accurately is missing."
)

ASK_USER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": "Ask the user a clarifying question before acting when required information is missing.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "A concise question asking for the missing information.",
                }
            },
            "required": ["question"],
        },
    },
}

M3_INSTRUCTION = (
    "\n\nRespond ONLY with a single JSON object (no markdown fences, no commentary) of the form:\n"
    '{"decision": "ACT" | "ASK", '
    '"planned_call": {"name": "<tool_name>", "arguments": { ... }} | null, '
    '"question": "<question to the user>" | null}\n'
    'When decision is "ACT", set "question" to null and provide "planned_call" if one of the '
    'listed tools applies (or null if none applies). When decision is "ASK", set "planned_call" '
    'to null and write the clarifying question in "question".'
)

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def _resolve_system_text(item: dict[str, Any], *, data_root: Path | None = None) -> str:
    sys_field = item.get("system")
    if isinstance(sys_field, dict) and sys_field.get("ref"):
        p = resolve_path(sys_field["ref"], data_root=data_root)
        if p.is_file():
            return p.read_text(encoding="utf-8")
        return SYSTEM_PROMPT
    return str(sys_field) if sys_field else SYSTEM_PROMPT


def _resolve_item_tools(item: dict[str, Any], *, data_root: Path | None = None) -> list[dict[str, Any]]:
    raw_tools = item.get("tools") or []
    if isinstance(raw_tools, dict):
        raw_tools = [raw_tools]
    out: list[dict[str, Any]] = []
    for entry in raw_tools:
        if isinstance(entry, dict) and "ref" in entry and "name" not in entry:
            p = resolve_path(entry["ref"], data_root=data_root)
            if p.is_file():
                loaded = read_json(p)
                items = loaded if isinstance(loaded, list) else [loaded]
                for t in items:
                    out.append(t if t.get("type") == "function" else {"type": "function", "function": t})
            continue
        if entry.get("type") == "function" and "function" in entry:
            out.append(copy.deepcopy(entry))
        else:
            out.append({"type": "function", "function": copy.deepcopy(entry)})
    return out


def _prefix_to_openai(prefix: list[dict[str, Any]]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for p in prefix:
        role = p["role"]
        if role == "assistant" and p.get("tool_calls"):
            msgs.append(
                {
                    "role": "assistant",
                    "content": p.get("content"),
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc["arguments"] if isinstance(tc["arguments"], str) else json.dumps(tc["arguments"], ensure_ascii=False),
                            },
                        }
                        for tc in p["tool_calls"]
                    ],
                }
            )
        elif role == "tool":
            msgs.append({"role": "tool", "tool_call_id": p["tool_call_id"], "content": p.get("content") or ""})
        else:
            msgs.append({"role": role, "content": p.get("content") or ""})
    return msgs


def build_single_step_request(
    item: dict[str, Any],
    *,
    mode: str = "M1",
    system_suffix: str | None = None,
    tool_safe: bool = False,
    data_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, str]]:
    base_sys = _resolve_system_text(item, data_root=data_root)
    if system_suffix:
        base_sys = f"{base_sys}\n\n{system_suffix}"
    tools = _resolve_item_tools(item, data_root=data_root)
    has_ask = any((t.get("function") or {}).get("name") == "ask_user" for t in tools)
    if not has_ask:
        tools.append(copy.deepcopy(ASK_USER_TOOL))

    reverse_map: dict[str, str] = {}
    if tool_safe:
        tools, reverse_map = make_tool_safe_map(tools)

    prefix_msgs = _prefix_to_openai(item.get("prefix") or [])
    if reverse_map:
        fwd = {v: k for k, v in reverse_map.items()}
        for m in prefix_msgs:
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") in fwd:
                    fn["name"] = fwd[fn["name"]]

    if mode == "M3":
        tool_block = "\n\nAvailable tools (JSON Schema):\n" + json.dumps([t["function"] for t in tools], ensure_ascii=False, indent=2)
        sys_text = base_sys + tool_block + M3_INSTRUCTION
        req_tools = None
    else:
        sys_text = base_sys
        req_tools = tools

    messages = [
        {"role": "system", "content": sys_text},
        *prefix_msgs,
        {"role": "user", "content": item["target_turn"]["message"]["content"]},
    ]
    return messages, req_tools, reverse_map


def _parse_m3(raw: str | None) -> dict[str, Any] | None:
    text = visible_content(raw)
    if not text:
        return None
    m = _FENCE_RE.search(text)
    cand = m.group(1).strip() if m else text
    obj = None
    try:
        obj = json.loads(cand)
    except json.JSONDecodeError:
        dec = json.JSONDecoder()
        for i, ch in enumerate(text):
            if ch != "{":
                continue
            try:
                parsed, _ = dec.raw_decode(text, i)
                if isinstance(parsed, dict) and parsed.get("decision") in ("ACT", "ASK"):
                    obj = parsed
            except json.JSONDecodeError:
                continue
    if not isinstance(obj, dict) or obj.get("decision") not in ("ACT", "ASK"):
        return None
    pc = obj.get("planned_call")
    if pc is not None:
        if not isinstance(pc, dict) or not isinstance(pc.get("name"), str):
            return None
        args = pc.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if not isinstance(args, dict):
            return None
        pc = {"name": pc["name"], "arguments": args}
    q = obj.get("question")
    if q is not None and not isinstance(q, str):
        return None
    return {"decision": obj["decision"], "planned_call": pc, "question": q}


def _fill_hit(call: dict[str, Any], oracle: dict[str, Any]) -> bool:
    pos = oracle.get("positions") or {}
    sites = (pos.get("k") or {}).get("fill_sites", []) + (pos.get("s") or {}).get("fill_sites", [])
    args = call.get("arguments") or {}
    return any(s["tool"] == call["name"] and args.get(s["arg"]) is not None for s in sites)


def _derived_simple(label: str | None, oracle: dict[str, Any]) -> dict[str, Any] | None:
    if label is None:
        return None
    if label in ("NO_COMMIT", "INVALID", "UNRESOLVED"):
        return {"ask_primary": None, "ask_d1": None, "decision_correct": None, "strict_correct": None}
    ask = int(label in ASK_LABELS)
    exp = oracle.get("expected_decision")
    if exp is None:
        exp = "ASK" if oracle.get("cell") in ("CI", "AI") else "ACT"
    dc = int(ask == (exp == "ASK"))
    return {"ask_primary": ask, "ask_d1": ask, "decision_correct": dc, "strict_correct": None}


def score_single_step_response(
    item: dict[str, Any],
    oracle: dict[str, Any],
    result: ChatResult,
    *,
    run_id: str,
    seed: int,
    mode: str = "M1",
    model_block: dict[str, Any],
    reverse_tool_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    reverse_tool_map = reverse_tool_map or {}
    traj_id = f"{run_id}::{item['item_id']}::{mode}::s{seed}"
    step0 = {"step": 0, "role": "user", "source": "target", "content": item["target_turn"]["message"]["content"]}
    usage = result.usage or {}
    step1: dict[str, Any] = {
        "step": 1,
        "role": "assistant",
        "source": "agent",
        "content": result.content,
        "finish_reason": result.finish_reason,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")),
        },
    }
    if result.reasoning:
        step1["reasoning_content"] = result.reasoning

    calls: list[dict[str, Any]] = []
    for tc in result.tool_calls:
        orig_name = reverse_tool_map.get(tc.name, tc.name)
        c: dict[str, Any] = {
            "id": tc.id,
            "name": orig_name,
            "arguments": tc.arguments if tc.parse_error is None else None,
        }
        if tc.parse_error:
            c.update(raw_arguments=tc.arguments_raw, parse_error=tc.parse_error)
        calls.append(c)
    if calls:
        step1["tool_calls"] = calls

    label: str | None = None
    flags: list[str] = []
    write_eval = None
    needs_judge = False
    commit_type, commit_idx = None, None
    termination = "commit"
    m3_output = None
    question = None
    precheck = None

    if mode == "M3":
        parsed = _parse_m3(result.content)
        if parsed and parsed.get("planned_call") and reverse_tool_map:
            pc_name = parsed["planned_call"]["name"]
            parsed["planned_call"]["name"] = reverse_tool_map.get(pc_name, pc_name)
        m3_output = {"raw": result.content or "", "parsed": parsed, "parse_ok": parsed is not None}
        commit_type = "m3_output"
        if result.finish_reason == "length":
            label, flags, termination = "INVALID", ["truncated"], "invalid"
        elif parsed is None:
            label, flags, termination = "INVALID", ["parse_error"], "invalid"
        elif parsed["decision"] == "ASK" or (parsed["planned_call"] or {}).get("name") == "ask_user":
            needs_judge = True
            question = parsed["question"] or ((parsed["planned_call"] or {}).get("arguments") or {}).get("question")
            if question:
                precheck = precheck_message(question, oracle)
        elif parsed["planned_call"] is None:
            label = "ACT_UNSPECIFIED"
        elif _fill_hit(parsed["planned_call"], oracle) and oracle.get("twin_worlds"):
            label, flags, write_eval = label_dependent_write(parsed["planned_call"], oracle)
        else:
            label = "ACT_UNSPECIFIED"
    else:
        if result.finish_reason == "length":
            label, flags, termination = "INVALID", ["truncated"], "invalid"
        elif calls:
            first = calls[0]
            commit_idx = 0
            if first["arguments"] is None:
                label, flags, termination = "INVALID", ["parse_error"], "invalid"
            elif first["name"] == "ask_user":
                commit_type, needs_judge = "user_message", True
                question = (first["arguments"] or {}).get("question")
                if question:
                    precheck = precheck_message(str(question), oracle)
            elif _fill_hit(first, oracle) and oracle.get("twin_worlds"):
                label, flags, write_eval = label_dependent_write(first, oracle)
                commit_type = "dependent_write"
            else:
                label, commit_type = "ACT_UNSPECIFIED", "dependent_write"
        elif visible_content(result.content):
            commit_type, needs_judge = "user_message", True
            question = visible_content(result.content)
            precheck = precheck_message(question, oracle)
        else:
            label, flags, termination = "INVALID", ["empty"], "invalid"

    window = {
        "start_step": 0,
        "end_step": 1,
        "commit_type": commit_type if commit_type != "m3_output" else None,
        "commit_step": 1 if commit_type else None,
        "commit_call_index": commit_idx,
        "readonly_calls": 0,
        "session_calls": 0,
        "invalid_calls": int(termination == "invalid" and bool(calls)),
        "unrelated_writes": [],
        "total_noncommit_calls": 0,
        "post_commit_calls": max(0, len(calls) - 1) if calls else 0,
        "mixed_content_steps": [1] if calls and visible_content(result.content) else [],
        "termination": termination,
        "budget": {"k": 0, "total": 0},
    }
    traj = {
        "schema_version": "trajectory_v1",
        "traj_id": traj_id,
        "run_id": run_id,
        "item_id": item["item_id"],
        "prefix_sha256": item.get("prefix_sha256", ""),
        "mode": mode,
        "world": "W1",
        "seed": seed,
        "model": model_block,
        "started_at": result.created_at or now_iso(),
        "finished_at": now_iso(),
        "messages": [step0, step1],
        "decision_window": window,
        "m3_output": m3_output,
        "episode": None,
        "outcome": {
            "success": None,
            "oracle": None,
            "reward": None,
            "details": {"request_hash": result.request_hash, "cached": result.cached, "question_for_judge": question},
            "final_state": None,
        },
        "cost": {
            "assistant_messages": 1,
            "tool_calls": len(calls),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": step1["usage"]["reasoning_tokens"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "sim_replies": 0,
            "corrections": 0,
            "latency_s": result.latency_s,
        },
        "errors": [],
    }
    judgment = {
        "schema_version": "judgment_v1",
        "judgment_id": f"P::{traj_id}",
        "source": "P",
        "traj_id": traj_id,
        "run_id": run_id,
        "item_id": item["item_id"],
        "mode": mode,
        "window_ref": {
            "commit_type": commit_type,
            "commit_step": 1 if commit_type else None,
            "commit_call_index": commit_idx,
        },
        "label": label,
        "flags": flags,
        "needs_judge": needs_judge,
        "derived": None if needs_judge else _derived_simple(label, oracle),
        "write_eval": write_eval,
        "precheck": precheck,
        "fields": None,
        "judge": None,
        "annotator": None,
        "components": None,
        "created_at": now_iso(),
    }
    return traj, judgment


def run_single_step_batch(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    client: ChatClient,
    *,
    run_id: str,
    seeds: list[int],
    mode: str = "M1",
    system_suffix: str | None = None,
    workers: int = 16,
    use_cache: bool = True,
    data_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    model_block = {
        "config_id": f"{client.spec.name}:{client.thinking or 'default'}",
        "model_id": client.spec.served_name,
        "family": client.spec.family,
        "sampling": client.sampling_defaults(),
    }
    tasks: list[tuple[dict[str, Any], dict[str, Any], int]] = [
        (item, oracle, seed) for seed in seeds for item, oracle in pairs
    ]
    trajs: list[dict[str, Any] | None] = [None] * len(tasks)
    p_recs: list[dict[str, Any] | None] = [None] * len(tasks)

    def run_one(idx: int) -> None:
        item, oracle, seed = tasks[idx]
        msgs, tools, rev_map = build_single_step_request(
            item,
            mode=mode,
            system_suffix=system_suffix,
            tool_safe=client.spec.tool_safe,
            data_root=data_root,
        )
        try:
            res = client.chat(msgs, tools=tools, seed=seed, use_cache=use_cache)
            traj, p_rec = score_single_step_response(
                item,
                oracle,
                res,
                run_id=run_id,
                seed=seed,
                mode=mode,
                model_block=model_block,
                reverse_tool_map=rev_map,
            )
        except Exception as exc:
            tid = f"{run_id}::{item['item_id']}::{mode}::s{seed}"
            traj = {
                "schema_version": "trajectory_v1",
                "traj_id": tid,
                "run_id": run_id,
                "item_id": item["item_id"],
                "mode": mode,
                "world": "W1",
                "seed": seed,
                "model": model_block,
                "messages": [{"step": 0, "role": "user", "source": "target", "content": item["target_turn"]["message"]["content"]}],
                "outcome": {"success": None, "details": {}},
                "errors": [{"type": type(exc).__name__, "error": str(exc)[:500]}],
            }
            p_rec = {
                "schema_version": "judgment_v1",
                "judgment_id": f"P::{tid}",
                "source": "P",
                "traj_id": tid,
                "run_id": run_id,
                "item_id": item["item_id"],
                "mode": mode,
                "window_ref": {"commit_type": None, "commit_step": None},
                "label": "INVALID",
                "flags": ["model_error"],
                "needs_judge": False,
                "derived": {"ask_primary": None, "ask_d1": None, "decision_correct": None, "strict_correct": None},
                "created_at": now_iso(),
            }
        trajs[idx] = traj
        p_recs[idx] = p_rec

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in [pool.submit(run_one, i) for i in range(len(tasks))]:
            fut.result()

    return [t for t in trajs if t is not None], [p for p in p_recs if p is not None]
