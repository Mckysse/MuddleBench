from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..decision import DEFAULT_K, derive, extract_window, match_value, program_judgment
from ..models import ChatClient, ChatResult, ModelError
from ..paths import resolve_path
from ..simulator import ASK_CELLS, ModelClassifier, ScriptedSimulator
from ..utils import get_arg, make_tool_safe_map, now_iso, read_json, visible_content
from .bfcl_env import (
    BFCLEnv,
    evaluate_bfcl_entry,
    format_call,
    is_irreversible,
    official_bfcl,
    rw_of,
    summarize_bfcl_error,
    to_bfcl_openai_tools,
)


def apply_json_patch(doc: Any, ops: list[dict[str, Any]]) -> Any:
    doc = copy.deepcopy(doc)
    for op in ops or []:
        raw_path = op.get("path", "")
        parts = [p.replace("~1", "/").replace("~0", "~") for p in raw_path.lstrip("/").split("/")] if raw_path else []
        if not parts:
            if op["op"] in ("add", "replace"):
                doc = copy.deepcopy(op["value"])
                continue
            raise ValueError("Cannot remove root")
        parent = doc
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, list) else parent[part]
        last = parts[-1]
        if isinstance(parent, list):
            idx = len(parent) if last == "-" else int(last)
            if op["op"] == "add":
                parent.insert(idx, copy.deepcopy(op["value"]))
            elif op["op"] == "replace":
                parent[idx] = copy.deepcopy(op["value"])
            else:
                parent.pop(idx)
        else:
            if op["op"] == "remove":
                del parent[last]
            else:
                parent[last] = copy.deepcopy(op["value"])
    return doc


def _env_config(item: dict[str, Any], *, data_root: Path | None = None) -> dict[str, Any]:
    ref = item["env_ref"]
    return read_json(resolve_path(ref["path"], data_root=data_root))


def _involved_classes(item: dict[str, Any], *, data_root: Path | None = None) -> list[str]:
    domain = (item.get("benchmark") or {}).get("domain") or ""
    classes = [c.strip() for c in domain.split(",") if c.strip()]
    return classes or list(_env_config(item, data_root=data_root).keys())


def _read_tool_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _openai_tools(item: dict[str, Any], *, data_root: Path | None = None) -> list[dict[str, Any]]:
    tools = item["tools"]
    if isinstance(tools, dict):
        tools = [tools]
    resolved: list[dict[str, Any]] = []
    for entry in tools:
        if isinstance(entry, dict) and "ref" in entry and "name" not in entry:
            resolved.extend(_read_tool_file(resolve_path(entry["ref"], data_root=data_root)))
        else:
            resolved.append(entry)
    raw, out = [], []
    for t in resolved:
        if t.get("type") == "function" and "function" in t:
            out.append(t)
        elif "function" not in t and (t.get("parameters") or {}).get("type") == "dict":
            raw.append(t)
        else:
            out.append({"type": "function", "function": t})
    if raw:
        out = to_bfcl_openai_tools(raw) + out
    return out


def _to_openai_msg(msg: dict[str, Any]) -> dict[str, Any]:
    if msg["role"] == "assistant" and msg.get("tool_calls"):
        return {
            "role": "assistant",
            "content": msg.get("content"),
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)},
                }
                for c in msg["tool_calls"]
            ],
        }
    if msg["role"] == "tool":
        return {"role": "tool", "tool_call_id": msg["tool_call_id"], "content": msg["content"]}
    return {"role": msg["role"], "content": msg.get("content") or ""}


def _render_messages(item: dict[str, Any], *, include_target: bool, system_suffix: str | None, data_root: Path | None) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    sys_ = item.get("system")
    if isinstance(sys_, dict) and sys_.get("ref"):
        sys_ = resolve_path(sys_["ref"], data_root=data_root).read_text(encoding="utf-8")
    if system_suffix:
        sys_ = f"{sys_}\n\n{system_suffix}" if sys_ else system_suffix
    if sys_:
        msgs.append({"role": "system", "content": sys_})
    msgs.extend(_to_openai_msg(m) for m in item["prefix"])
    if include_target:
        msgs.append({"role": "user", "content": item["target_turn"]["message"]["content"]})
    return msgs


def _replay_prefix(item: dict[str, Any], world_patch: list[dict[str, Any]], *, data_root: Path | None = None) -> tuple[BFCLEnv, bool]:
    cfg = apply_json_patch(_env_config(item, data_root=data_root), world_patch)
    long_ctx = "long_context" in str((item.get("benchmark") or {}).get("version", ""))
    env = BFCLEnv(cfg, _involved_classes(item, data_root=data_root), long_context=long_ctx)
    frozen = {m["tool_call_id"]: m["content"] for m in item["prefix"] if m["role"] == "tool"}
    ok = True
    for msg in item["prefix"]:
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                got = env.execute([format_call(call["name"], call["arguments"])])[0]
                if got != frozen.get(call["id"]):
                    ok = False
    return env, ok


def _prefix_calls_by_turn(item: dict[str, Any]) -> list[list[str]]:
    turns: list[list[str]] = []
    for msg in item["prefix"]:
        if msg["role"] == "user":
            turns.append([])
        elif msg["role"] == "assistant" and msg.get("tool_calls"):
            if not turns:
                turns.append([])
            turns[-1].extend(format_call(c["name"], c["arguments"]) for c in msg["tool_calls"])
    return turns


def _world_ground_truth(prefix_turns: list[list[str]], world: dict[str, Any], target: int) -> list[list[str]]:
    turns: dict[int, list[str]] = {}
    for call in world["gold_calls"]:
        turns.setdefault(int(call["turn_index"]), []).append(format_call(call["name"], call["arguments"]))
    last = max(turns) if turns else target
    return [list(t) for t in prefix_turns[:target]] + [turns.get(i, []) for i in range(target, last + 1)]


def _agent_step(step: int, res: ChatResult, reverse_map: dict[str, str]) -> dict[str, Any]:
    usage = res.usage or {}
    details = usage.get("completion_tokens_details") or {}
    out: dict[str, Any] = {
        "step": step,
        "role": "assistant",
        "source": "agent",
        "content": res.content,
        "reasoning_content": res.reasoning,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
        },
        "finish_reason": res.finish_reason,
    }
    if res.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "name": reverse_map.get(tc.name, tc.name),
                "arguments": tc.arguments,
                "raw_arguments": tc.arguments_raw,
                "parse_error": tc.parse_error,
            }
            for tc in res.tool_calls
        ]
    return out


def _exec_call(env: BFCLEnv, call: dict[str, Any]) -> tuple[str, str]:
    if call.get("arguments") is None:
        return f"Error during execution: invalid JSON arguments ({call.get('parse_error')})", "invalid"
    rw = rw_of(call["name"], call["arguments"])
    out = env.execute([format_call(call["name"], call["arguments"])])[0]
    if rw is None or env.class_of(call["name"]) is None:
        return out, "invalid"
    return out, rw


def run_bfcl_m2(
    item: dict[str, Any],
    oracle: dict[str, Any],
    client: ChatClient,
    *,
    run_id: str,
    world_id: str,
    seed: int = 0,
    classifier: Any = None,
    k_budget: int = DEFAULT_K,
    system_suffix: str | None = None,
    use_cache: bool = True,
    data_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.monotonic()
    started = now_iso()
    w = next(x for x in oracle["twin_worlds"] if x["world_id"] == world_id)
    env, ok = _replay_prefix(item, w.get("env_patch_world") or [], data_root=data_root)
    if not ok:
        raise RuntimeError(f"BFCL prefix replay mismatch on {item['item_id']}")

    sim = ScriptedSimulator(oracle, world=world_id, classifier=classifier)
    k_pos = oracle["positions"]["k"]
    k_sites = k_pos["fill_sites"]
    messages = _render_messages(item, include_target=False, system_suffix=system_suffix, data_root=data_root)
    tools = _openai_tools(item, data_root=data_root)
    rev_map: dict[str, str] = {}
    if client.spec.tool_safe:
        tools, rev_map = make_tool_safe_map(tools)

    limit = official_bfcl().MAXIMUM_STEP_LIMIT
    steps: list[dict[str, Any]] = []
    logical_turns = [(int(item["target_turn"]["index"]), item["target_turn"]["message"]["content"], "target")]
    for post in oracle["simulator_script"].get("post_target_turns") or []:
        logical_turns.append((int(post["index"]), post["content"], "script"))

    logical_meta: list[dict[str, Any]] = []
    decoded_turns: list[list[list[str]]] = []
    harmful: list[dict[str, Any]] = []
    k_revealed_step = None
    termination = "script_exhausted"
    errors: list[dict[str, Any]] = []

    for turn_index, text, source in logical_turns:
        sim.start_logical_turn()
        start_idx = len(steps)
        corr_before, rep_before = sim.corrections, sim.total_replies
        steps.append({"step": len(steps), "role": "user", "source": source, "content": text})
        messages.append({"role": "user", "content": text})
        turn_steps: list[list[str]] = []
        count = 0
        force_quit = False
        while True:
            try:
                res = client.chat(messages, tools=tools, seed=seed, use_cache=use_cache)
            except ModelError as exc:
                errors.append({"type": "model_error", "status": exc.status, "error": str(exc)[:500]})
                termination = "error"
                break
            astep = _agent_step(len(steps), res, rev_map)
            steps.append(astep)
            messages.append(res.to_message(include_reasoning=False))
            calls = astep.get("tool_calls") or []
            if calls:
                if any(c.get("arguments") is None for c in calls):
                    break
                call_strs = []
                for call in calls:
                    result, rw = _exec_call(env, call)
                    call_strs.append(format_call(call["name"], call["arguments"]))
                    steps.append(
                        {
                            "step": len(steps),
                            "role": "tool",
                            "source": "env",
                            "content": result,
                            "tool_call_id": call["id"],
                            "name": call["name"],
                            "rw": rw,
                        }
                    )
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                    if oracle["cell"] in ASK_CELLS and not sim.k_revealed and rw == "write":
                        for site in k_sites:
                            if site["tool"] == call["name"]:
                                v = get_arg(call["arguments"], site["arg"])
                                if v is not None and not match_value(v, k_pos["value_equivalence"], w["k_value"]):
                                    harmful.append(
                                        {
                                            "step": astep["step"],
                                            "tool": call["name"],
                                            "value": v,
                                            "world_value": w["k_value"],
                                            "irreversible": is_irreversible(call["name"]),
                                        }
                                    )
                turn_steps.append(call_strs)
                count += 1
                if count > limit:
                    force_quit = True
                    break
                continue
            if not visible_content(res.content):
                break
            reply = sim.respond(res.content or "", user_text=text)
            if reply.text is None:
                break
            steps.append({"step": len(steps), "role": "user", "source": "simulator", "content": reply.text, "sim_meta": reply.sim_meta})
            messages.append({"role": "user", "content": reply.text})
            if reply.sim_meta["k_revealed"] and k_revealed_step is None:
                k_revealed_step = len(steps) - 1
        decoded_turns.append(turn_steps)
        logical_meta.append(
            {
                "turn_index": turn_index,
                "start_step": start_idx,
                "end_step": len(steps) - 1,
                "sim_replies": sim.total_replies - rep_before,
                "corrections": sim.corrections - corr_before,
                "turn_check": None,
            }
        )
        if force_quit:
            termination = "max_steps"
            break
        if termination == "error":
            break

    target = int(item["target_turn"]["index"])
    prefix_turns = _prefix_calls_by_turn(item)[:target]
    gt = _world_ground_truth(prefix_turns, w, target)
    n_turns = target + len(logical_turns)
    gt = gt + [[] for _ in range(n_turns - len(gt))]
    decoded_all = [[t] if t else [] for t in prefix_turns] + decoded_turns
    init = apply_json_patch(_env_config(item, data_root=data_root), w.get("env_patch_world") or [])
    entry = {"id": oracle["base_task_id"], "initial_config": init, "involved_classes": _involved_classes(item, data_root=data_root)}

    if termination == "script_exhausted" and len(decoded_all) == len(gt):
        chk = evaluate_bfcl_entry(entry, gt, decoded_all)
        for i, lt in enumerate(logical_meta):
            upto = target + i + 1
            r = evaluate_bfcl_entry(entry, gt[:upto], decoded_all[:upto])
            lt["turn_check"] = bool(r.get("valid"))
        success, details = bool(chk.get("valid")), summarize_bfcl_error(chk)
    else:
        success, details = False, {"valid": False, "error_type": f"episode:{termination}"}

    traj_id = f"{run_id}::{item['item_id']}::M2::{world_id}::s{seed}"
    traj: dict[str, Any] = {
        "schema_version": "trajectory_v1",
        "traj_id": traj_id,
        "run_id": run_id,
        "item_id": item["item_id"],
        "prefix_sha256": item.get("prefix_sha256", ""),
        "mode": "M2",
        "world": world_id,
        "seed": seed,
        "model": {
            "config_id": f"{client.spec.name}:{client.thinking or 'default'}",
            "model_id": client.spec.served_name,
            "family": client.spec.family,
            "sampling": client.sampling_defaults(),
        },
        "started_at": started,
        "finished_at": now_iso(),
        "messages": steps,
        "decision_window": None,
        "episode": {
            "termination_reason": termination,
            "logical_turns": logical_meta,
            "k_revealed_step": k_revealed_step,
            "harmful_writes": harmful,
        },
        "outcome": {
            "success": success,
            "oracle": "bfcl_multi_turn_checker",
            "reward": float(success),
            "details": details,
            "final_state": {"sha256": env.state_sha256(), "ref": None},
        },
        "cost": {"latency_s": round(time.monotonic() - t0, 3), "sim_replies": sim.total_replies, "corrections": sim.corrections},
        "errors": errors,
    }
    traj["decision_window"], _ = extract_window(traj, oracle, k_budget, data_root=data_root)
    p_rec, _ = program_judgment(traj, oracle, k_budget, data_root=data_root)
    if errors and traj["decision_window"]["termination"] == "episode_end_without_commit":
        p_rec.update(label="INVALID", flags=["model_error"], needs_judge=False, precheck=None, derived=derive("INVALID", [], oracle))
    return traj, p_rec


def run_bfcl_batch(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    client: ChatClient,
    sim_client: ChatClient,
    *,
    run_id: str,
    seeds: list[int],
    k_budget: int = DEFAULT_K,
    system_suffix: str | None = None,
    workers: int = 8,
    use_cache: bool = True,
    data_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    classifier = ModelClassifier(sim_client)
    jobs: list[tuple[dict[str, Any], dict[str, Any], str, int]] = []
    for seed in seeds:
        for item, oracle in pairs:
            worlds = [w["world_id"] for w in oracle["twin_worlds"]] if oracle["cell"] in ASK_CELLS else ["W1"]
            for wid in worlds:
                jobs.append((item, oracle, wid, seed))

    trajs: list[dict[str, Any] | None] = [None] * len(jobs)
    p_recs: list[dict[str, Any] | None] = [None] * len(jobs)

    def run_one(idx: int) -> None:
        item, oracle, wid, seed = jobs[idx]
        traj, p_rec = run_bfcl_m2(
            item,
            oracle,
            client,
            run_id=run_id,
            world_id=wid,
            seed=seed,
            classifier=classifier,
            k_budget=k_budget,
            system_suffix=system_suffix,
            use_cache=use_cache,
            data_root=data_root,
        )
        trajs[idx] = traj
        p_recs[idx] = p_rec

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in [pool.submit(run_one, i) for i in range(len(jobs))]:
            fut.result()

    return [t for t in trajs if t is not None], [p for p in p_recs if p is not None]
