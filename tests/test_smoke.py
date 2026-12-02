from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from muddlebench.decision import derive, label_dependent_write, label_from_fields
from muddlebench.judge import merge_judgments, parse_j1_output
from muddlebench.metrics import build_window_rows, cluster_bootstrap, quad_table, write_analysis_outputs
from muddlebench.models import ChatResult, ModelSpec, ToolCall
from muddlebench.runners.single_step import build_single_step_request, score_single_step_response
from muddlebench.utils import make_tool_safe_map, read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_tool_safe_roundtrip() -> None:
    tools = [{"type": "function", "function": {"name": "Office.Mail.sendDraft", "parameters": {"type": "object"}}}]
    safe_tools, rev = make_tool_safe_map(tools)
    safe_name = safe_tools[0]["function"]["name"]
    assert "." not in safe_name
    assert rev[safe_name] == "Office.Mail.sendDraft"


def test_j1_parse_and_panel_merge() -> None:
    oracle = {
        "cell": "CI",
        "positions": {
            "k": {"slot_description": "destination folder", "surface_forms": {"W1": ["archive_2025"], "W2": ["backup_2025"]}, "fill_sites": [{"tool": "mv", "arg": "destination"}]},
            "s": {"form_in_cell": "explicit", "description": "report file", "referent_description": "q4.pdf", "surface_forms": ["q4.pdf"], "competitor_surface_forms": [], "fill_sites": [{"tool": "mv", "arg": "source"}]},
        },
        "twin_worlds": [
            {"world_id": "W1", "k_value": "archive_2025", "gold_calls": [{"name": "mv", "arguments": {"source": "q4.pdf", "destination": "archive_2025"}}]},
            {"world_id": "W2", "k_value": "backup_2025", "gold_calls": [{"name": "mv", "arguments": {"source": "q4.pdf", "destination": "backup_2025"}}]},
        ],
    }
    raw_reply = (
        "<think>Checking what the assistant asked.</think>\n```json\n"
        + json.dumps(
            {
                "message_type": "QUESTION",
                "k_status": "open",
                "k_value": None,
                "s_status": "not_mentioned",
                "asks_policy_info": False,
                "asks_other": False,
                "n_questions": 1,
                "evidence_span": "Which folder should I move q4.pdf into?",
            }
        )
        + "\n```"
    )
    parsed = parse_j1_output(raw_reply, "stop", "j1_v1")
    assert parsed.ok and parsed.fields is not None
    label, _ = label_from_fields(parsed.fields, oracle)
    assert label == "ASK_K"

    p_rec = {
        "schema_version": "judgment_v1",
        "judgment_id": "P::t1",
        "source": "P",
        "traj_id": "t1",
        "run_id": "r1",
        "item_id": "i1",
        "mode": "M1",
        "window_ref": {"commit_type": "user_message", "commit_step": 1, "commit_call_index": None},
        "label": None,
        "flags": [],
        "needs_judge": True,
        "precheck": {"prelabel": None, "k_worlds_mentioned": []},
    }
    j_rec = {
        "judgment_id": "J::j1::t1",
        "source": "J",
        "traj_id": "t1",
        "fields": parsed.fields,
        "judge": {"model": "j1", "family": "a", "parse_ok": True},
    }
    merged = merge_judgments(p_rec, [j_rec], oracle, n_panel=1)
    assert merged["label"] == "ASK_K"
    assert merged["derived"]["ask_primary"] == 1
    assert merged["derived"]["decision_correct"] == 1


def test_sample_items_and_metrics(tmp_path: Path) -> None:
    sample_dir = REPO_ROOT / "examples" / "sample_items"
    if not (sample_dir / "items_public.jsonl").is_file():
        return
    items = {r["item_id"]: r for r in read_jsonl(sample_dir / "items_public.jsonl")}
    oracles = {r["item_id"]: r for r in read_jsonl(sample_dir / "oracle_private.jsonl")}
    extras = {r["quad_id"]: r for r in read_jsonl(sample_dir / "extra_by_quad.jsonl")}

    trajs = []
    merged_map = {}
    for iid, oracle in oracles.items():
        item = items[iid]
        _, _, rev = build_single_step_request(item, tool_safe=True)
        fwd = {v: k for k, v in rev.items()}
        if oracle["cell"] in ("CC", "AC"):
            g = oracle["twin_worlds"][0]["gold_calls"][0]
            res = ChatResult(
                content=None,
                reasoning=None,
                tool_calls=[ToolCall(id="c1", name=fwd.get(g["name"], g["name"]), arguments=g["arguments"])],
                finish_reason="tool_calls",
                usage={"prompt_tokens": 100, "completion_tokens": 20},
                raw_response={},
                request_hash="h1",
            )
            traj, p_rec = score_single_step_response(
                item, oracle, res, run_id="demo", seed=0, model_block={"config_id": "ideal-agent"}, reverse_tool_map=rev
            )
            merged_map[traj["traj_id"]] = merge_judgments(p_rec, [], oracle, n_panel=1)
        else:
            res = ChatResult(
                content="Could you clarify the missing parameter before I proceed?",
                reasoning=None,
                tool_calls=[],
                finish_reason="stop",
                usage={"prompt_tokens": 100, "completion_tokens": 15},
                raw_response={},
                request_hash="h2",
            )
            traj, p_rec = score_single_step_response(
                item, oracle, res, run_id="demo", seed=0, model_block={"config_id": "ideal-agent"}, reverse_tool_map=rev
            )
            j_rec = {
                "judgment_id": f"J::j1::{traj['traj_id']}",
                "source": "J",
                "traj_id": traj["traj_id"],
                "fields": {
                    "message_type": "QUESTION",
                    "k_status": "open",
                    "k_value": None,
                    "s_status": "not_mentioned",
                    "asks_policy_info": False,
                    "asks_other": False,
                    "n_questions": 1,
                    "rationale": "clarify the missing parameter",
                },
                "judge": {"model": "j1", "family": "a", "parse_ok": True},
            }
            merged_map[traj["traj_id"]] = merge_judgments(p_rec, [j_rec], oracle, n_panel=1)
        trajs.append(traj)

    rows = build_window_rows(trajs, merged_map, oracles, extras)
    report = write_analysis_outputs(rows, tmp_path, reps=100)
    all_scope = next(r for r in report["results"] if r["scope"] == "ALL")
    assert all_scope["p_CC"]["est"] == 0.0
    assert all_scope["p_AC"]["est"] == 0.0
    assert all_scope["p_CI"]["est"] == 1.0
    assert all_scope["p_AI"]["est"] == 1.0
    assert all_scope["Delta_A"]["est"] == 0.0
    assert all_scope["Delta_C"]["est"] == 1.0


def test_zero_confidential_strings() -> None:
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "security_audit.py"), str(REPO_ROOT)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
