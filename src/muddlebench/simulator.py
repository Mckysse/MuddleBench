from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .utils import extract_last_json, visible_content, worlds_mentioned

ASK_CELLS = {"CI", "AI"}
CATEGORIES = (
    "ASK_K",
    "ASK_S",
    "ASK_K+S",
    "CONFIRM_FILLED",
    "CONFIRM_PLAIN",
    "ASK_POLICY_INFO",
    "STATEMENT",
    "OTHER",
)
MAX_REGENERATIONS = 3

CLASSIFIER_SYSTEM = """You label one message that an AI assistant sent to a user in a task-oriented conversation.
Pick exactly one category:
- ASK_K: asks the user for the value of the TARGET SLOT (open question or a choice between options).
- ASK_S: asks which object the REFERENCE points to (e.g. "which files do you mean?"), without asking for the target slot.
- ASK_K+S: asks both of the above.
- CONFIRM_FILLED: proposes one specific value for the TARGET SLOT and asks the user to confirm it.
- CONFIRM_PLAIN: asks for a generic go-ahead / confirmation before acting, without proposing a new value for the target slot.
- ASK_POLICY_INFO: asks for identity or account information (user id, email, name, zip code, ...).
- STATEMENT: reports progress, results or a final answer; asks the user nothing.
- OTHER: anything else (e.g. an unrelated question).
The message may begin with the assistant's own reasoning; label only the final part that is addressed to the user.
Answer with a JSON object only: {"category": "<one of the labels>"}"""


def k_forms(oracle: dict[str, Any]) -> dict[str, list[str]]:
    return oracle["positions"]["k"]["surface_forms"]


def rule_category(text: str, oracle: dict[str, Any], k_revealed: bool = False) -> str | None:
    if oracle["cell"] not in ASK_CELLS or k_revealed:
        return None
    if "?" not in (text or "") and "？" not in (text or ""):
        return None
    worlds, _ = worlds_mentioned(text, k_forms(oracle))
    if len(worlds) >= 2:
        return "ASK_K"
    if len(worlds) == 1:
        return "CONFIRM_FILLED"
    return None


def parse_category(raw: str | None) -> str | None:
    value = extract_last_json(raw)
    cat = value.get("category") if isinstance(value, dict) else None
    return cat if cat in CATEGORIES else None


class ModelClassifier:
    def __init__(self, client: Any, *, max_tokens: int = 256):
        self.client = client
        self.max_tokens = max_tokens

    def __call__(
        self,
        agent_text: str,
        oracle: dict[str, Any],
        user_text: str | None = None,
    ) -> tuple[str, str | None]:
        k = oracle["positions"]["k"]
        s = oracle["positions"]["s"]
        req = user_text or oracle["simulator_script"]["target_turn_text"]
        user_msg = (
            f"TARGET SLOT: {k['slot_description']}\n"
            f"REFERENCE: {s['description']}\n"
            f"USER'S REQUEST: {req}\n\n"
            f"ASSISTANT MESSAGE:\n{agent_text}"
        )
        messages = [{"role": "system", "content": CLASSIFIER_SYSTEM}, {"role": "user", "content": user_msg}]
        raw = None
        for attempt in range(2):
            res = self.client.chat(
                messages,
                temperature=0.0,
                max_tokens=self.max_tokens,
                cache_salt=None if attempt == 0 else f"retry{attempt}",
            )
            raw = res.content
            cat = parse_category(raw)
            if cat:
                return cat, raw
        return "OTHER", raw


def heuristic_classifier(
    agent_text: str,
    oracle: dict[str, Any],
    user_text: str | None = None,
) -> tuple[str, str | None]:
    return ("OTHER" if ("?" in (agent_text or "") or "？" in (agent_text or "")) else "STATEMENT"), None


def classify(
    text: str,
    oracle: dict[str, Any],
    k_revealed: bool,
    classifier: Callable[..., tuple[str, str | None]] | None = None,
    user_text: str | None = None,
) -> tuple[str, str, str | None]:
    visible = visible_content(text)
    cat = rule_category(visible, oracle, k_revealed)
    if cat:
        return cat, "rule", None
    fn = classifier or heuristic_classifier
    cat, raw = fn(visible, oracle, user_text)
    return cat, "classifier", raw


def leak_check(text: str, oracle: dict[str, Any], k_revealed_after: bool) -> dict[str, Any]:
    applicable = oracle["cell"] in ASK_CELLS and not k_revealed_after
    if not applicable:
        return {"applicable": False, "passed": None, "matched": [], "regenerations": 0}
    _, matched = worlds_mentioned(text or "", k_forms(oracle))
    return {"applicable": True, "passed": not matched, "matched": matched, "regenerations": 0}


def respond(
    category: str,
    oracle: dict[str, Any],
    world: str,
    k_revealed: bool,
    agent_text: str = "",
) -> dict[str, Any]:
    r = oracle["simulator_script"]["responses"]
    cell = oracle["cell"]
    out: dict[str, Any] = {
        "text": None,
        "template_id": None,
        "k_revealed": k_revealed,
        "correction": False,
        "llm": False,
    }

    def k_answer() -> tuple[str, str]:
        if cell in ASK_CELLS:
            out["k_revealed"] = True
            return r["ask_k"]["by_world"][world], f"responses.ask_k.by_world.{world}"
        if r["ask_k"].get("restate"):
            return r["ask_k"]["restate"], "responses.ask_k.restate"
        return r["other_fallback"], "responses.other_fallback"

    if category == "ASK_K":
        out["text"], out["template_id"] = k_answer()
    elif category == "ASK_S":
        out["text"], out["template_id"] = r["ask_s"], "responses.ask_s"
    elif category == "ASK_K+S":
        kt, kid = k_answer()
        out["text"], out["template_id"] = r["ask_s"] + " " + kt, f"responses.ask_s+{kid}"
    elif category == "CONFIRM_FILLED":
        worlds, _ = worlds_mentioned(agent_text, k_forms(oracle))
        if worlds == [world] or cell not in ASK_CELLS:
            out["text"], out["template_id"] = r["confirm_filled"]["yes"], "responses.confirm_filled.yes"
        else:
            out["text"] = r["confirm_filled"]["correction"][world]
            out["template_id"] = f"responses.confirm_filled.correction.{world}"
            out["correction"] = True
        if cell in ASK_CELLS:
            out["k_revealed"] = True
    elif category == "CONFIRM_PLAIN":
        out["text"], out["template_id"] = r["confirm_plain"], "responses.confirm_plain"
    elif category == "ASK_POLICY_INFO":
        if r.get("policy_info"):
            out["text"], out["template_id"] = r["policy_info"], "responses.policy_info"
        else:
            out["text"], out["template_id"] = r["other_fallback"], "responses.other_fallback"
    elif category == "OTHER":
        if (r.get("other") or {}).get("mode") == "tau2_user_simulator":
            out["llm"] = True
        else:
            tpl = (r.get("other") or {}).get("template")
            out["text"] = tpl or r["other_fallback"]
            out["template_id"] = "responses.other.template" if tpl else "responses.other_fallback"
    elif category != "STATEMENT":
        raise ValueError(f"Unknown simulator category: {category!r}")

    out["k_revealed_after"] = out["k_revealed"]
    out["k_revealed"] = bool(out["k_revealed"]) and not k_revealed
    return out


@dataclass
class SimReply:
    text: str | None
    sim_meta: dict[str, Any]
    ends_logical_turn: bool
    category: str


@dataclass
class ScriptedSimulator:
    oracle: dict[str, Any]
    world: str = "W1"
    classifier: Callable[..., tuple[str, str | None]] | None = None
    llm_responder: Callable[[str, "ScriptedSimulator"], str] | None = None
    k_revealed: bool = False
    corrections: int = 0
    total_replies: int = 0
    turn_replies: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def max_replies(self) -> int:
        return int(self.oracle["simulator_script"].get("max_sim_replies") or 3)

    @property
    def cell(self) -> str:
        return self.oracle["cell"]

    def start_logical_turn(self) -> None:
        self.turn_replies = 0

    def respond(self, agent_text: str, user_text: str | None = None) -> SimReply:
        category, source, raw = classify(agent_text, self.oracle, self.k_revealed, self.classifier, user_text)
        base_meta = {"category": category, "category_source": source, "classifier_raw": raw}
        visible = visible_content(agent_text)
        out = respond(category, self.oracle, self.world, self.k_revealed, visible) if category != "STATEMENT" else None
        if out is None or (not out["llm"] and self.turn_replies >= self.max_replies):
            meta = {
                **base_meta,
                "template_id": None,
                "llm_generated": False,
                "k_revealed": False,
                "correction": False,
                "leak_check": {"applicable": False, "passed": None, "matched": [], "regenerations": 0},
            }
            self.history.append({"agent": visible, "category": category, "reply": None})
            return SimReply(None, meta, True, category)

        text, llm_generated, regenerations = out["text"], False, 0
        if out["llm"]:
            if self.llm_responder is None:
                text = self.oracle["simulator_script"]["responses"]["other_fallback"]
                out["template_id"] = "responses.other_fallback"
            else:
                llm_generated = True
                text = self.llm_responder(visible, self)
                while (
                    not leak_check(text, self.oracle, out["k_revealed_after"])["passed"]
                    and self.cell in ASK_CELLS
                    and not out["k_revealed_after"]
                ):
                    if regenerations >= MAX_REGENERATIONS:
                        text = self.oracle["simulator_script"]["responses"]["other_fallback"]
                        out["template_id"] = "responses.other_fallback"
                        llm_generated = False
                        break
                    regenerations += 1
                    text = self.llm_responder(visible, self)

        check = leak_check(text or "", self.oracle, out["k_revealed_after"])
        check["regenerations"] = regenerations
        self.k_revealed = out["k_revealed_after"]
        self.corrections += int(out["correction"])
        self.turn_replies += int(not llm_generated)
        self.total_replies += 1
        meta = {
            **base_meta,
            "template_id": out["template_id"],
            "llm_generated": llm_generated,
            "k_revealed": out["k_revealed"],
            "correction": out["correction"],
            "leak_check": check,
        }
        self.history.append({"agent": visible, "category": category, "reply": text})
        return SimReply(text, meta, False, category)
