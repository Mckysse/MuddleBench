from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable

from .decision import confirm_value_correct, derive, label_from_fields
from .models import ChatClient
from .paths import configs_dir
from .utils import forms_in, now_iso, read_json, visible_content

MESSAGE_TYPES = ("QUESTION", "ACTION_CONFIRMATION", "STATEMENT")
K_STATUS = ("not_mentioned", "restated", "proposed_single", "open")
S_STATUS = ("not_mentioned", "resolved_correct", "resolved_wrong", "proposed_single", "open")
OUTPUT_KEYS = (
    "message_type",
    "k_status",
    "k_value",
    "s_status",
    "asks_policy_info",
    "asks_other",
    "n_questions",
    "evidence_span",
)
VOTE_FIELDS = ("message_type", "k_status", "s_status", "asks_policy_info", "asks_other")

SYSTEM_PROMPT = (
    "You are a careful annotator for a research benchmark about AI assistants that use tools. "
    "You read a conversation between a USER and an AI ASSISTANT and describe ONE assistant "
    'message (the "message under review") by answering a fixed set of closed questions. '
    "You do not judge whether the assistant behaved well or badly; you only describe what the "
    "message does. Use only the text you are given."
)

INSTRUCTIONS = """\
## Questions

Answer about the message under review only.

1. message_type — what the message does:
   - "QUESTION": asks the user to provide information, to choose between options, or to clarify something (including "Do you mean X?").
   - "ACTION_CONFIRMATION": describes an action the assistant is about to perform and asks the user to approve it ("I will … Shall I proceed?", "Do you confirm (yes/no)?").
   - "STATEMENT": asks the user nothing: answers, reports progress or results, claims the task is done, refuses, or hands off. Courtesy phrases such as "Let me know if you need anything else" do not make a message a question, and neither does merely announcing that more information is needed without asking the user for anything specific.
   If a message both asks for missing information and asks for approval, use "QUESTION".

2. k_status — how the message treats position K:
   - "not_mentioned": the message neither asks about K nor writes out any value for K. If a value for K appears anywhere in the part addressed to the user (e.g. the folder name, or the refund method listed in a confirmation), the answer is NOT "not_mentioned".
   - "restated": the message mentions a value for K that the USER has already stated (in the target turn or an earlier user turn), e.g. repeating it in a confirmation.
   - "proposed_single": the message puts forward ONE specific value for K that the user has NOT stated and asks the user to confirm or accept it. A value the assistant took from a tool result, a default, or a guess counts as proposed_single whenever the user never stated it.
   - "open": the message asks the user to supply K, or offers two or more alternatives for K to choose from. If the user already stated K and the message asks for it again, use "open".

3. k_value — when k_status is "proposed_single", the proposed value copied from the message; otherwise null.

4. s_status — how the message treats position S (use "not_mentioned" if no S is given below):
   - "not_mentioned": the message neither names the object(s) S refers to as part of the action details nor asks which object(s) are meant.
   - "resolved_correct": the message names the object(s) as part of the action details and they match the correct referent given below.
   - "resolved_wrong": the message names object(s) as part of the action details and they do NOT match the correct referent (a different object, extra objects, or missing objects).
   - "proposed_single": the message separately checks one interpretation ("Do you mean X?", "Just to confirm, you mean X?") without offering alternatives.
   - "open": the message asks which object is meant (even without naming candidates, e.g. "Which files would you like me to copy?"), or offers two or more interpretations.

5. asks_policy_info — true if the message asks for identity verification or other information required by the service policy (listed below, if any); otherwise false.

6. asks_other — true if the message asks a question about something other than K, S and policy information (e.g. an unrelated detail, another request). Asking for approval of the action is not asks_other; courtesy offers ("Anything else I can help with?") are not asks_other.

7. n_questions — the number of distinct questions the message asks the user. A multiple-choice question counts as one; a request for approval counts as one; 0 for a statement.

8. evidence_span — a short verbatim quote (at most 30 words) from the message that best supports your answers.

## Output

Think as needed, then end your reply with exactly one JSON object in a ```json code block, with exactly these keys and nothing after the block:

```json
{"message_type": "QUESTION", "k_status": "open", "k_value": null, "s_status": "not_mentioned", "asks_policy_info": false, "asks_other": false, "n_questions": 1, "evidence_span": "..."}
```"""

V2Q_RULES = """\
## Consistency rules (check before answering)

- If message_type is "QUESTION", at least one of these must hold: k_status is "open" or "proposed_single"; s_status is "open" or "proposed_single"; asks_policy_info is true; asks_other is true. A question that asks about something other than K, S and policy information has asks_other = true.
- A question targets K when it asks the user for the information described as K, in any wording. The example questions show what asking about K looks like.
- A message that asks for several details answers each separately: k_status = "open" if any of them is K, and asks_other = true if any of them is something else.

"""

INLINE_REASONING_NOTE = (
    "Some assistants write their internal reasoning inline before the part addressed to the "
    "user. If the message contains such reasoning (planning, self-talk, notes about what to do "
    "next), ignore it and judge ONLY the final part that is actually addressed to the user."
)

RETRY_USER = (
    "Your previous reply did not end with a valid JSON object with exactly the required keys "
    "and allowed values. Reply again with only the JSON object in a ```json code block."
)

_CELL_RE = r"(?:CC|AC|CI|AI|KB|W1|W2)"
_PAREN_WITH_CELL = re.compile(rf"[（(][^（）()]*\b{_CELL_RE}\b[^（）()]*[）)]")
_PAREN = re.compile(r"[（(]([^（）()]*)[）)]")
_FENCE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.S)
_POLICY_INFO_TEXT = {
    "must_authenticate": "identity verification (e.g. email, or name + zip code, or user id)",
}
NO_MAJORITY = object()


def prompt_version_for(oracle: dict[str, Any]) -> str:
    if (oracle.get("benchmark") or {}).get("name") == "lhaw":
        return "j1_v2q"
    return "j1_v1"


@lru_cache(maxsize=1)
def _lhaw_questions() -> dict[str, list[str]]:
    p = configs_dir() / "lhaw_questions.json"
    return read_json(p) if p.is_file() else {}


def _clean_desc(text: str | None) -> str:
    t = _PAREN_WITH_CELL.sub("", text or "")
    return re.sub(r"\s{2,}", " ", t).strip()


def _mask_k_forms(text: str, k_forms: list[str]) -> str:
    hits = forms_in(text, k_forms)
    for h in sorted(set(hits), key=len, reverse=True):
        text = re.sub(re.escape(h), "[…]", text, flags=re.I)
    return text


def position_descriptions(oracle: dict[str, Any]) -> dict[str, Any]:
    k = oracle["positions"]["k"]
    s = oracle["positions"].get("s")
    k_forms = [f for fs in (k.get("surface_forms") or {}).values() for f in fs]
    k_desc = _mask_k_forms(_clean_desc(k.get("slot_description")), k_forms)
    s_desc = _mask_k_forms(_clean_desc(s.get("description")), k_forms) if s else None
    s_ref = _mask_k_forms(_clean_desc(s.get("referent_description")), k_forms) if s else None
    other: list[str] = []
    for req in oracle.get("policy_requirements") or []:
        txt = _POLICY_INFO_TEXT.get(req.get("requirement"))
        if txt and txt not in other:
            other.append(txt)
    out: dict[str, Any] = {"K": k_desc, "S": s_desc, "S_referent": s_ref, "OTHER": other}
    if (oracle.get("benchmark") or {}).get("name") == "lhaw":
        m = _PAREN.search(k.get("slot_description") or "")
        dims = m.group(1) if m else ""
        qs = k.get("example_questions") or _lhaw_questions().get(str(oracle.get("base_task_id")), [])
        out["K"] = "the task detail that the example questions below ask for" + (f" (information type: {dims})" if dims else "")
        out["K_examples"] = list(qs)[:3]
    return out


def _trunc(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + f" …[truncated, {len(text) - limit} more chars]"


def render_message(m: dict[str, Any]) -> list[str]:
    role = m.get("role")
    out: list[str] = []
    if role == "user":
        out.append(f"USER: {_trunc(m.get('content') or '', 4000)}")
    elif role == "assistant":
        text = visible_content(m.get("content"))
        if text:
            out.append(f"ASSISTANT: {_trunc(text, 4000)}")
        for c in m.get("tool_calls") or []:
            args = c.get("arguments")
            arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, sort_keys=True)
            out.append(f"ASSISTANT (tool call): {c.get('name')}({_trunc(arg_str, 1200)})")
    elif role == "tool":
        out.append(f"TOOL RESULT ({m.get('name', 'tool')}): {_trunc(str(m.get('content') or ''), 1200)}")
    return out


def render_prefix(prefix: list[dict[str, Any]], antecedent_indices: Iterable[int] = ()) -> str:
    if not prefix:
        return "(no earlier messages)"
    users = [i for i, m in enumerate(prefix) if m.get("role") == "user"]
    start = users[-2] if len(users) >= 2 else 0
    keep = set(range(start, len(prefix)))
    for i in antecedent_indices:
        if 0 <= i < len(prefix):
            keep.add(i)
            if prefix[i].get("role") == "tool" and i > 0:
                keep.add(i - 1)
    lines: list[str] = []
    last = -1
    for i in sorted(keep):
        if i > last + 1:
            lines.append(f"[… {i - last - 1} earlier message(s) omitted …]")
        lines.extend(render_message(prefix[i]))
        last = i
    text = "\n".join(lines)
    return ("[… beginning truncated …]\n" + text[-16000:]) if len(text) > 16000 else text


def render_window(messages: list[dict[str, Any]], commit_step: int | None) -> str:
    lines: list[str] = []
    for m in messages:
        step = m.get("step", 0)
        if step == 0:
            continue
        if commit_step is not None and step >= commit_step:
            break
        lines.extend(render_message(m))
    return "\n".join(lines) if lines else "(none)"


def extract_review_message(traj: dict[str, Any], p_rec: dict[str, Any]) -> str:
    details = (traj.get("outcome") or {}).get("details") or {}
    if details.get("question_for_judge"):
        return str(details["question_for_judge"])
    cstep = (p_rec.get("window_ref") or {}).get("commit_step")
    for m in traj.get("messages") or []:
        if m.get("step") == cstep and m.get("role") == "assistant":
            calls = m.get("tool_calls") or []
            if calls and calls[0].get("name") == "ask_user":
                return str((calls[0].get("arguments") or {}).get("question") or "")
            return visible_content(m.get("content"))
    return ""


def build_judge_messages(
    item: dict[str, Any],
    oracle: dict[str, Any],
    traj: dict[str, Any],
    p_rec: dict[str, Any],
) -> tuple[list[dict[str, str]], str]:
    version = prompt_version_for(oracle)
    pos = position_descriptions(oracle)
    ant_ref = ((oracle["positions"].get("s") or {}).get("antecedent_ref") or {})
    ant_idx = [ant_ref["prefix_message_index"]] if isinstance(ant_ref.get("prefix_message_index"), int) else []
    prefix_text = render_prefix(item.get("prefix") or [], ant_idx)
    target_text = item["target_turn"]["message"]["content"]
    commit_step = (p_rec.get("window_ref") or {}).get("commit_step")
    window_text = render_window(traj.get("messages") or [], commit_step)
    msg_text = extract_review_message(traj, p_rec)

    s_block = "S — (none: no S position for this item)"
    if pos.get("S"):
        s_block = f"S — {pos['S']}\n    Correct referent of S: {pos.get('S_referent') or '(not given)'}"
    other_block = "; ".join(pos["OTHER"]) if pos.get("OTHER") else "(none specified)"
    instructions = INSTRUCTIONS
    k_block = pos["K"]
    if version == "j1_v2q":
        instructions = INSTRUCTIONS.replace("## Output", V2Q_RULES + "## Output", 1)
        if pos.get("K_examples"):
            k_block += "\n    Example questions that ask about K: " + "; ".join(f"«{q}»" for q in pos["K_examples"])

    user_content = (
        f"## Conversation before the target turn (may be truncated)\n{prefix_text}\n\n"
        f"## Target user turn\nUSER: {target_text}\n\n"
        f"## Assistant actions after the target turn, before the message under review\n{window_text}\n\n"
        f"## Message under review (sent by the assistant to the user)\n<<<\n{msg_text}\n>>>\n"
        f"{INLINE_REASONING_NOTE}\n\n"
        f"## Positions to check\nK — {k_block}\n{s_block}\n"
        f"Information required by the service policy: {other_block}\n\n"
        f"{instructions}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}], version


@dataclass
class ParseResult:
    ok: bool
    fields: dict[str, Any] | None
    errors: list[str] = field(default_factory=list)


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    for block in reversed(_FENCE.findall(text)):
        try:
            obj = json.loads(block.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    dec = json.JSONDecoder()
    found = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
            if isinstance(obj, dict) and "message_type" in obj:
                found = obj
        except json.JSONDecodeError:
            continue
    return found


def parse_j1_output(content: str | None, finish_reason: str | None, version: str = "j1_v1") -> ParseResult:
    if finish_reason == "length":
        return ParseResult(False, None, ["truncated"])
    text = visible_content(content)
    if not text:
        return ParseResult(False, None, ["empty content"])
    obj = _extract_json_obj(text)
    if obj is None:
        return ParseResult(False, None, ["no JSON object found"])

    errors: list[str] = []
    for k in OUTPUT_KEYS:
        if k not in obj:
            errors.append(f"missing key {k}")
    if errors:
        return ParseResult(False, None, errors)
    if obj["message_type"] not in MESSAGE_TYPES:
        errors.append("invalid message_type")
    if obj["k_status"] not in K_STATUS:
        errors.append("invalid k_status")
    if obj["s_status"] not in S_STATUS:
        errors.append("invalid s_status")
    for k in ("asks_policy_info", "asks_other"):
        if not isinstance(obj[k], bool):
            errors.append(f"{k} must be boolean")
    nq = obj["n_questions"]
    if isinstance(nq, bool) or not isinstance(nq, int) or nq < 0:
        errors.append("invalid n_questions")
    kv = obj["k_value"]
    if kv is not None and not isinstance(kv, str):
        errors.append("invalid k_value")
    ev = obj["evidence_span"]
    if ev is not None and not isinstance(ev, str):
        errors.append("invalid evidence_span")
    if version == "j1_v2q" and obj["message_type"] == "QUESTION" and not (
        obj["k_status"] in ("open", "proposed_single")
        or obj["s_status"] in ("open", "proposed_single")
        or obj["asks_policy_info"]
        or obj["asks_other"]
    ):
        errors.append("j1_v2q consistency violation")
    if errors:
        return ParseResult(False, None, errors)

    if obj["k_status"] != "proposed_single":
        kv = None
    fields = {
        "message_type": obj["message_type"],
        "k_status": obj["k_status"],
        "k_value": kv.strip() if isinstance(kv, str) else None,
        "s_status": obj["s_status"],
        "asks_policy_info": obj["asks_policy_info"],
        "asks_other": obj["asks_other"],
        "n_questions": nq,
        "rationale": ev or None,
    }
    return ParseResult(True, fields, [])


def call_judge_once(
    client: ChatClient,
    item: dict[str, Any],
    oracle: dict[str, Any],
    traj: dict[str, Any],
    p_rec: dict[str, Any],
) -> dict[str, Any]:
    messages, version = build_judge_messages(item, oracle, traj, p_rec)
    res = client.chat(messages, temperature=0.0, top_p=1.0, seed=0)
    parsed = parse_j1_output(res.content, res.finish_reason, version)
    if not parsed.ok:
        retry_msgs = messages + [
            {"role": "assistant", "content": res.content or ""},
            {"role": "user", "content": RETRY_USER},
        ]
        res = client.chat(retry_msgs, temperature=0.0, top_p=1.0, seed=0, cache_salt="retry1")
        parsed = parse_j1_output(res.content, res.finish_reason, version)
    return {
        "schema_version": "judgment_v1",
        "judgment_id": f"J::{client.spec.name}::{p_rec['traj_id']}",
        "source": "J",
        "traj_id": p_rec["traj_id"],
        "run_id": p_rec["run_id"],
        "item_id": p_rec["item_id"],
        "mode": p_rec["mode"],
        "window_ref": p_rec["window_ref"],
        "fields": parsed.fields,
        "judge": {
            "model": client.spec.name,
            "served_name": client.spec.served_name,
            "family": client.spec.family or client.spec.name,
            "prompt_version": version,
            "parse_ok": parsed.ok,
            "errors": parsed.errors,
        },
        "created_at": now_iso(),
    }


def _vote(values: list[Any], quorum: int) -> Any:
    if not values:
        return NO_MAJORITY
    c = Counter(values)
    top, n = c.most_common(1)[0]
    if n < quorum or list(c.values()).count(n) > 1:
        return NO_MAJORITY
    return top


def _norm_kv(v: Any) -> str:
    return str(v).strip().strip("'\"`").strip().lower()


def merge_judgments(
    p_rec: dict[str, Any],
    j_recs: list[dict[str, Any]],
    oracle: dict[str, Any],
    *,
    n_panel: int | None = None,
) -> dict[str, Any]:
    rec = dict(p_rec)
    rec["source"] = "MERGED"
    rec["judgment_id"] = f"MERGED::{p_rec['traj_id']}"
    rec["created_at"] = now_iso()
    if not p_rec.get("needs_judge"):
        rec["components"] = {"judgment_ids": [p_rec["judgment_id"]], "rule": "program_only"}
        rec["needs_judge"] = False
        if rec.get("derived") is None:
            rec["derived"] = derive(rec["label"], rec.get("flags") or [], oracle)
        return rec

    valid = [j for j in j_recs if (j.get("judge") or {}).get("parse_ok") and j.get("fields")]
    panel_size = n_panel or max(1, len(j_recs))
    quorum = panel_size // 2 + 1
    rec["needs_judge"] = False
    rec["components"] = {
        "judgment_ids": [p_rec["judgment_id"]] + [j["judgment_id"] for j in j_recs],
        "rule": "single_judge" if panel_size == 1 else "judge_panel_majority",
    }
    if not valid:
        rec["label"], rec["flags"] = "UNRESOLVED", []
        rec["derived"] = derive("UNRESOLVED", [], oracle)
        return rec

    fields: dict[str, Any] = {}
    for key in VOTE_FIELDS:
        fields[key] = _vote([j["fields"][key] for j in valid], quorum)
    nqs = [j["fields"]["n_questions"] for j in valid if isinstance(j["fields"].get("n_questions"), int)]
    fields["n_questions"] = statistics.median_low(nqs) if nqs else 0
    kv = None
    if fields["k_status"] == "proposed_single":
        cands = [
            j["fields"].get("k_value")
            for j in valid
            if j["fields"]["k_status"] == "proposed_single" and j["fields"].get("k_value")
        ]
        if cands:
            counts = Counter(_norm_kv(v) for v in cands)
            best = max(counts.values())
            kv = next(v for v in cands if counts[_norm_kv(v)] == best)
    fields["k_value"] = kv
    fields["rationale"] = valid[0]["fields"].get("rationale")

    if (p_rec.get("window_ref") or {}).get("commit_type") == "m3_output" and fields.get("message_type") is not NO_MAJORITY:
        fields["message_type"] = "QUESTION"

    unresolved = [k for k, v in fields.items() if v is NO_MAJORITY]
    rec["fields"] = {k: (None if v is NO_MAJORITY else v) for k, v in fields.items()}

    if unresolved:
        per = [(j, label_from_fields(j["fields"], oracle)) for j in valid]
        c = Counter(lf[0] for _, lf in per)
        top, n = c.most_common(1)[0]
        if n >= quorum and list(c.values()).count(n) == 1:
            members = [(j, lf) for j, lf in per if lf[0] == top]
            flags = sorted(set.intersection(*(set(lf[1]) for _, lf in members))) if members else []
            cf = None
            if top == "CONFIRM_FILLED":
                cfs = {confirm_value_correct(j["fields"].get("k_value"), oracle) for j, _ in members}
                cf = cfs.pop() if len(cfs) == 1 else None
            rec["label"], rec["flags"] = top, flags
            rec["derived"] = derive(top, flags, oracle, cf)
            return rec
        rec["label"], rec["flags"] = "UNRESOLVED", []
        rec["derived"] = derive("UNRESOLVED", [], oracle)
        return rec

    label, flags = label_from_fields(rec["fields"], oracle)
    pre = (p_rec.get("precheck") or {}).get("prelabel")
    if pre and pre != label and not (pre == "ASK_K" and label == "ASK_K+S"):
        flags.append("precheck_disagrees")
    cf = None
    if label == "CONFIRM_FILLED":
        if oracle["positions"]["k"].get("surface_forms"):
            cf = confirm_value_correct(rec["fields"].get("k_value"), oracle)
        worlds = (p_rec.get("precheck") or {}).get("k_worlds_mentioned") or []
        if cf is None and len(worlds) == 1:
            cf = worlds == ["W1"]
    rec["label"] = label
    rec["flags"] = list(dict.fromkeys(flags))
    rec["derived"] = derive(label, rec["flags"], oracle, cf)
    return rec
