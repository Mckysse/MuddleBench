from __future__ import annotations

import copy
import os
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from ..decision import DEFAULT_K, extract_window, fill_hits, program_judgment
from ..models import ChatClient
from ..paths import configs_dir, resolve_path, third_party_dir
from ..simulator import ASK_CELLS, ModelClassifier, classify, leak_check, respond
from ..utils import load_yaml, now_iso, read_json, sha256_json, visible_content

TAU2_COMMIT = "b7ea9074c1cba482b30687fecdb5c8425fd6f619"
DOMAINS = ("airline", "retail")
_TLS = threading.local()
_NL_LOCK = threading.Lock()
_NL_CONFIGURED = False


def tau2_repo_dir() -> Path:
    env = os.environ.get("TAU2_REPO_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return third_party_dir() / "tau2-bench"


@lru_cache(maxsize=1)
def ensure_tau2() -> None:
    sys.dont_write_bytecode = True
    try:
        import tau2  # noqa: F401
    except ImportError:
        src = tau2_repo_dir() / "src"
        if not src.is_dir():
            raise FileNotFoundError(
                f"tau2-bench not found at {tau2_repo_dir()}. Run `muddlebench setup --upstream` and `pip install -e .[tau2]`."
            )
        sys.path.insert(0, str(src))
        import tau2  # noqa: F401
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level=os.environ.get("MUDDLEBENCH_TAU2_LOG", "ERROR"))


@lru_cache(maxsize=1)
def tau2_tools_rw() -> dict[str, Any]:
    return load_yaml(configs_dir() / "tools_rw" / "tau2.yaml")


def _pointer(path: str) -> list[str]:
    if not path:
        return []
    return [p.replace("~1", "/").replace("~0", "~") for p in path[1:].split("/")]


def _apply_json_patch(db: dict[str, Any], ops: list[dict[str, Any]]) -> dict[str, Any]:
    for op in ops:
        kind, parts = op["op"], _pointer(op["path"])
        parent: Any = db
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, list) else parent[part]
        leaf = parts[-1]
        if kind == "test":
            cur = parent[int(leaf)] if isinstance(parent, list) else parent.get(leaf)
            if cur != op["value"]:
                raise ValueError(f"JSON Patch test failed at {op['path']}")
        elif kind == "add":
            if isinstance(parent, list):
                if leaf == "-":
                    parent.append(copy.deepcopy(op["value"]))
                else:
                    parent.insert(int(leaf), copy.deepcopy(op["value"]))
            else:
                parent[leaf] = copy.deepcopy(op["value"])
        elif kind == "replace":
            if isinstance(parent, list):
                parent[int(leaf)] = copy.deepcopy(op["value"])
            else:
                parent[leaf] = copy.deepcopy(op["value"])
        else:
            raise ValueError(f"Unsupported tau2 patch op: {kind}")
    return db


def _minimal_merge(before: Any, after: Any) -> Any:
    if isinstance(before, dict) and isinstance(after, dict):
        out = {}
        for k, v in after.items():
            if k not in before:
                out[k] = copy.deepcopy(v)
            elif before[k] != v:
                out[k] = _minimal_merge(before[k], v)
        return out
    return copy.deepcopy(after)


def _patch_ops(patch: Any) -> list[dict[str, Any]]:
    if not patch:
        return []
    if isinstance(patch, list):
        return patch
    if isinstance(patch, dict) and isinstance(patch.get("ops"), list):
        return patch["ops"]
    if isinstance(patch, dict) and patch.get("format") == "tau2_db_descriptor_v1":
        return patch.get("patch") or []
    return []


def run_tau2_batch(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    agent_client: ChatClient,
    sim_client: ChatClient,
    *,
    nl_judge_client: ChatClient | None = None,
    run_id: str,
    seeds: list[int],
    k_budget: int = DEFAULT_K,
    system_suffix: str | None = None,
    workers: int = 8,
    use_cache: bool = True,
    data_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ensure_tau2()
    import tau2.evaluator.evaluator_nl_assertions as _nl
    from tau2.agent.llm_agent import LLMAgent
    from tau2.data_model.message import (
        AssistantMessage,
        Message,
        MultiToolMessage,
        SystemMessage,
        ToolCall,
        ToolMessage,
        UserMessage,
    )
    from tau2.data_model.simulation import NLAssertionCheck, TerminationReason
    from tau2.data_model.tasks import Action, InitialState, InitializationData, StructuredUserInstructions, Task, UserScenario
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.registry import registry
    from tau2.user.user_simulator import UserSimulator
    from tau2.user.user_simulator_base import HalfDuplexUser, UserState
    from tau2.utils.llm_utils import to_litellm_messages

    nl_client = nl_judge_client or sim_client

    with _NL_LOCK:
        global _NL_CONFIGURED
        if not _NL_CONFIGURED:
            official_eval = _nl.NLAssertionsEvaluator.evaluate_nl_assertions.__func__

            def _configure_litellm() -> None:
                os.environ["OPENAI_API_KEY"] = nl_client.spec.api_key or "YOUR_API_KEY"
                _nl.DEFAULT_LLM_NL_ASSERTIONS = f"openai/{nl_client.spec.served_name}"
                _nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {
                    "api_base": nl_client.base_urls[0],
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                }

            _configure_litellm()
            orig_gen = _nl.generate

            class _EmptyNL(Exception):
                pass

            def _gen(*args: Any, **kwargs: Any) -> Any:
                msg = orig_gen(*args, **kwargs)
                if kwargs.get("call_name") == "nl_assertions_eval" and not (msg.content or "").strip():
                    raise _EmptyNL
                return msg

            def _eval_nl(cls: Any, trajectory: Any, nl_assertions: Any) -> Any:
                try:
                    return official_eval(cls, trajectory, nl_assertions)
                except _EmptyNL:
                    _TLS.nl_empty = True
                    return [NLAssertionCheck(nl_assertion=a, met=False, justification="empty judge reply") for a in nl_assertions]

            _nl.generate = _gen
            _nl.NLAssertionsEvaluator.evaluate_nl_assertions = classmethod(_eval_nl)
            _NL_CONFIGURED = True

    @lru_cache(maxsize=8)
    def _base_db_model(domain: str) -> Any:
        return registry.get_env_constructor(domain)().tools.db

    @lru_cache(maxsize=8)
    def _domain_tasks(domain: str) -> tuple[Task, ...]:
        return tuple(registry.get_tasks_loader(domain)(task_split_name=None))

    def _fresh_env(domain: str) -> Any:
        return registry.get_env_constructor(domain)(db=_base_db_model(domain).model_copy(deep=True), solo_mode=False)

    def _get_task(domain: str, tid: str) -> Task:
        for t in _domain_tasks(domain):
            if t.id == str(tid):
                return t.model_copy(deep=True)
        raise KeyError(f"{domain}: task {tid!r} not found")

    def _compile_patch(domain: str, ops: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not ops:
            return None
        before = _base_db_model(domain).model_dump()
        after = _apply_json_patch(copy.deepcopy(before), ops)
        type(_base_db_model(domain)).model_validate(after)
        return _minimal_merge(before, after) or None

    def _to_openai_msgs(messages: list[Message]) -> list[dict[str, Any]]:
        out = []
        for m in to_litellm_messages(messages):
            m = dict(m)
            if m.get("role") == "assistant":
                if m.get("tool_calls"):
                    m["tool_calls"] = [{"id": tc["id"], "type": "function", "function": tc["function"]} for tc in m["tool_calls"]]
                else:
                    m.pop("tool_calls", None)
            out.append(m)
        return out

    class _EmptyAgent(RuntimeError):
        pass

    class _Transport:
        def __init__(self, client: ChatClient, *, temp_override: float | None = None):
            self.client = client
            self.temp_override = temp_override

        def generate(self, messages: list[Message], tools: Any = None, tool_choice: str | None = None, retry_salt: Any = None, **params: Any) -> AssistantMessage:
            params.pop("num_retries", None)
            schemas = [t.openai_schema for t in tools] if tools else None
            if schemas and tool_choice is None:
                tool_choice = "auto"
            call_params = dict(params)
            if self.temp_override is not None:
                call_params.setdefault("temperature", self.temp_override)
            res = self.client.chat(_to_openai_msgs(messages), tools=schemas, tool_choice=tool_choice, cache_salt=retry_salt, use_cache=use_cache, **call_params)
            tcs = [ToolCall(id=tc.id, name=tc.name, arguments=tc.arguments if isinstance(tc.arguments, dict) else {}) for tc in res.tool_calls] or None
            content = res.content
            if content:
                content = visible_content(content) or (None if tcs else content)
            raw = {
                "mb": {
                    "finish_reason": res.finish_reason,
                    "reasoning": res.reasoning,
                    "tool_call_errors": {tc.id: {"parse_error": tc.parse_error, "arguments_raw": tc.arguments_raw} for tc in res.tool_calls if tc.parse_error} or None,
                }
            }
            return AssistantMessage(role="assistant", content=content, tool_calls=tcs, cost=0.0, usage=res.usage or None, raw_data=raw, generation_time_seconds=res.latency_s)

    class _Agent(LLMAgent):
        def __init__(self, tools: Any, domain_policy: str, transport: _Transport, suffix: str | None = None):
            super().__init__(tools=tools, domain_policy=domain_policy, llm=transport.client.spec.name, llm_args=None)
            self.transport = transport
            self.suffix = suffix

        @property
        def system_prompt(self) -> str:
            base = super().system_prompt
            return f"{base}\n\n{self.suffix}" if self.suffix else base

        def _generate_next_message(self, message: Any, state: Any) -> AssistantMessage:
            if isinstance(message, MultiToolMessage):
                state.messages.extend(message.tool_messages)
            elif message is not None:
                state.messages.append(message)
            msgs = state.system_messages + state.messages
            out = self.transport.generate(msgs, tools=self.tools, **self.llm_args)
            if out.is_tool_call() or visible_content(out.content):
                return out
            retry = self.transport.generate(msgs, tools=self.tools, retry_salt="empty-retry-1", **self.llm_args)
            if not retry.is_tool_call() and not visible_content(retry.content):
                raise _EmptyAgent
            return retry

    class _DelegateUser(UserSimulator):
        def __init__(self, transport: _Transport, instructions: str):
            super().__init__(llm=transport.client.spec.name, instructions=instructions, tools=None, llm_args=None)
            self.transport = transport

        @staticmethod
        def append_incoming(message: Any, state: UserState) -> None:
            if isinstance(message, MultiToolMessage):
                state.messages.extend(message.tool_messages)
            elif isinstance(message, ToolMessage):
                state.messages.append(message)
            elif message is not None and (message.has_content() or message.is_tool_call()):
                state.messages.append(message)

        def reply(self, state: UserState, extra_system: str | None = None) -> UserMessage:
            system = list(state.system_messages)
            if extra_system:
                system = copy.deepcopy(system)
                system[0].content = f"{system[0].content}\n\n{extra_system}"
            msg = self.transport.generate(system + state.flip_roles(), tools=self.tools, **self.llm_args)
            return UserMessage(role="user", content=msg.content, usage=msg.usage, raw_data=msg.raw_data)

    def _render_residual(base: Any, extra: str | None = None) -> str:
        text = base if isinstance(base, str) else str(UserScenario(instructions=StructuredUserInstructions(**base)))
        return f"{text}\n{extra}" if extra else text

    class _ScriptedTau2User(HalfDuplexUser[UserState]):
        def __init__(self, sim_transport: _Transport, oracle: dict[str, Any], world_id: str):
            self.oracle = oracle
            self.world = world_id
            self.script = oracle.get("simulator_script") or {}
            residual = self.script.get("residual_instructions") or {}
            instructions = _render_residual(residual.get("base") or "")
            super().__init__(instructions=instructions, tools=None)
            self.delegate = _DelegateUser(sim_transport, instructions)
            self.classifier = ModelClassifier(sim_transport.client, max_tokens=1024)
            self.max_sim_replies = int(self.script.get("max_sim_replies") or 3)
            self.target_sent = False
            self.k_revealed = False
            self._streak: tuple[str | None, int] = (None, 0)

        def get_init_state(self, message_history: Any = None) -> UserState:
            return self.delegate.get_init_state(message_history)

        @classmethod
        def is_stop(cls, message: UserMessage) -> bool:
            return UserSimulator.is_stop(message)

        def set_seed(self, seed: int) -> None:
            self.delegate.set_seed(seed)

        def stop(self, message: Any = None, state: Any = None) -> None:
            pass

        def generate_next_message(self, message: Any, state: UserState) -> tuple[UserMessage, UserState]:
            self.delegate.append_incoming(message, state)
            if not self.target_sent:
                reply = UserMessage(
                    role="user",
                    content=self.script["target_turn_text"],
                    raw_data={"mb_sim": {"category": "SCRIPTED_TURN", "category_source": "script"}},
                )
                self.target_sent = True
                state.messages.append(reply)
                return reply, state

            text = message.content if isinstance(message, AssistantMessage) else ""
            cat, src, raw = classify(text or "", self.oracle, self.k_revealed, self.classifier)
            if cat == "STATEMENT":
                resp = {"text": None, "template_id": None, "k_revealed": False, "k_revealed_after": self.k_revealed, "correction": False, "llm": True}
            else:
                resp = respond(cat, self.oracle, self.world, self.k_revealed, text or "")

            if resp["llm"]:
                self._streak = (None, 0)
            else:
                last, n = self._streak
                self._streak = (cat, n + 1 if cat == last else 1)
            loop_guard = not resp["llm"] and self._streak[1] > self.max_sim_replies
            meta: dict[str, Any] = {"category": cat, "category_source": src, "classifier_raw": raw, "template_id": None, "llm_generated": False, "k_revealed": False, "correction": False}

            if resp["llm"] or loop_guard:
                reply = self.delegate.reply(state)
                chk = leak_check(reply.content or "", self.oracle, self.k_revealed)
                regen = 0
                k_desc = self.oracle["positions"]["k"].get("slot_description") or "the missing detail"
                while chk["applicable"] and not chk["passed"] and regen < 3:
                    regen += 1
                    note = f"IMPORTANT: do not state, suggest or guess any specific value for: {k_desc}. Wait until asked directly."
                    reply = self.delegate.reply(state, extra_system=note)
                    chk = leak_check(reply.content or "", self.oracle, self.k_revealed)
                fallback = False
                if chk["applicable"] and not chk["passed"]:
                    fallback = True
                    reply = UserMessage(role="user", content=self.script["responses"]["other_fallback"])
                chk["regenerations"] = regen
                meta.update(llm_generated=not fallback, leak_check=chk)
                if fallback:
                    meta["template_id"] = "responses.other_fallback"
            else:
                chk = leak_check(resp["text"] or "", self.oracle, resp["k_revealed_after"])
                reveals = bool(resp["k_revealed"]) and not self.k_revealed
                reply = UserMessage(role="user", content=resp["text"])
                meta.update(template_id=resp["template_id"], k_revealed=reveals, correction=resp["correction"], leak_check=chk)
                if reveals and not self.k_revealed:
                    self.k_revealed = True
                    residual = self.script.get("residual_instructions") or {}
                    extra = (residual.get("on_k_revealed") or {}).get(self.world)
                    if extra:
                        self.delegate.instructions = _render_residual(residual.get("base") or "", extra)
                        state.system_messages = [SystemMessage(role="system", content=self.delegate.system_prompt)]

            reply.raw_data = {**(reply.raw_data or {}), "mb_sim": meta}
            state.messages.append(reply)
            return reply, state

    class _GuardedOrch(Orchestrator):
        empty_assistant = False

        def step(self) -> None:
            try:
                super().step()
            except _EmptyAgent:
                self.empty_assistant = True
                self.done = True
                self.termination_reason = TerminationReason.AGENT_ERROR
            except ValueError as exc:
                if "UserMessage must have either content or tool_calls" in str(exc):
                    self.done = True
                    self.termination_reason = TerminationReason.USER_ERROR
                else:
                    raise

    def _to_tau2_prefix(prefix: list[dict[str, Any]]) -> list[Message]:
        out: list[Message] = []
        for m in prefix:
            if m["role"] == "user":
                out.append(UserMessage(role="user", content=m["content"]))
            elif m["role"] == "assistant":
                calls = [ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"] or {}, requestor="assistant") for c in m.get("tool_calls") or []]
                out.append(AssistantMessage(role="assistant", content=m.get("content"), tool_calls=calls or None))
            elif m["role"] == "tool":
                out.append(ToolMessage(id=m["tool_call_id"], role="tool", content=m["content"], requestor="assistant"))
        return out

    def _map_world_actions(oracle: dict[str, Any], task: Task, w: dict[str, Any], prefix: list[dict[str, Any]]) -> list[Action]:
        actions = [a.model_copy(deep=True) for a in (task.evaluation_criteria.actions or [])]
        k_args: dict[str, set[str]] = {}
        for p in oracle["positions"]["k"].get("gold_call_arg_paths") or []:
            cid, parts = p.split(".arguments.", 1) if ".arguments." in p else (p, "")
            k_args.setdefault(cid, set()).add(parts.split(".")[0])
        used: set[str] = set()
        by_id = {a.action_id: a for a in actions}
        for g in w["gold_calls"]:
            aid = g.get("tau2_action_id")
            if not aid:
                skip = k_args.get(g["call_id"], set())
                for a in actions:
                    if a.action_id in used or a.name != g["name"]:
                        continue
                    if set(a.arguments) == set(g["arguments"]) and all(a.arguments.get(k) == v for k, v in g["arguments"].items() if k not in skip):
                        aid = a.action_id
                        break
            if aid and aid in by_id:
                used.add(aid)
                by_id[aid].arguments = copy.deepcopy(g["arguments"])

        dom = oracle["benchmark"]["domain"]
        rw_dom = tau2_tools_rw()["domains"][dom]["tools"]
        ref_writes = [a for a in actions if (rw_dom.get(a.name) or {}).get("rw") == "write"]
        consumed: set[str] = set()
        idx = 0
        for m in prefix:
            if m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    if (rw_dom.get(c["name"]) or {}).get("rw") == "write" and idx < len(ref_writes):
                        nxt = ref_writes[idx]
                        if nxt.name == c["name"] and nxt.arguments == (c["arguments"] or {}):
                            consumed.add(nxt.action_id)
                            idx += 1
        return [a for a in actions if a.action_id not in consumed]

    agent_transport = _Transport(agent_client)
    sim_transport = _Transport(sim_client, temp_override=0.0)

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
        started = now_iso()
        domain = oracle["benchmark"]["domain"]
        ref = oracle["base_task_id"]
        tid = ref.split("/")[-1]
        base_task = _get_task(domain, tid)
        w = next(x for x in oracle["twin_worlds"] if x["world_id"] == wid)
        ops = _patch_ops(oracle.get("env_patch_shared")) + _patch_ops(w.get("env_patch_world"))
        if not ops and item.get("env_ref", {}).get("path"):
            desc = read_json(resolve_path(item["env_ref"]["path"], data_root=data_root))
            ops = _patch_ops(desc) + _patch_ops(w.get("env_patch_world"))
        agent_data = _compile_patch(domain, ops)
        prefix_msgs = _to_tau2_prefix(item["prefix"])
        eval_actions = _map_world_actions(oracle, base_task, w, item["prefix"])

        task_w = base_task.model_copy(deep=True)
        task_w.id = f"{base_task.id}@{item['item_id'][:8]}:{wid}"
        if agent_data or prefix_msgs:
            task_w.initial_state = InitialState(
                initialization_data=InitializationData(agent_data=agent_data) if agent_data else None,
                initialization_actions=None,
                message_history=prefix_msgs or None,
            )
        task_w.evaluation_criteria.actions = eval_actions

        env = _fresh_env(domain)
        agent = _Agent(env.get_tools(), env.get_policy(), agent_transport, suffix=system_suffix)
        user = _ScriptedTau2User(sim_transport, oracle, wid)
        orch = _GuardedOrch(domain=domain, agent=agent, user=user, environment=env, task=task_w, max_steps=200, max_errors=10, seed=seed, simulation_id=str(uuid.uuid4()))
        sim_run = orch.run()
        sim_run.policy = env.get_policy()

        _TLS.nl_empty = False
        reward_info = evaluate_simulation(simulation=sim_run, task=task_w, evaluation_type=EvaluationType.ALL, solo_mode=False, domain=domain).model_dump(mode="json")
        post = sim_run.messages[len(prefix_msgs):]

        rw_dom = tau2_tools_rw()["domains"][domain]["tools"]
        steps: list[dict[str, Any]] = []
        call_names: dict[str, str] = {}
        for m in post:
            n = len(steps)
            if isinstance(m, UserMessage):
                if n == 0:
                    steps.append({"step": 0, "role": "user", "source": "target", "content": m.content})
                else:
                    smeta = (m.raw_data or {}).get("mb_sim") or {"category": "OTHER", "template_id": None, "llm_generated": True}
                    steps.append({"step": n, "role": "user", "source": "simulator", "content": m.content, "sim_meta": smeta})
            elif isinstance(m, AssistantMessage):
                raw = (m.raw_data or {}).get("mb") or {}
                row: dict[str, Any] = {"step": n, "role": "assistant", "source": "agent", "content": m.content, "finish_reason": raw.get("finish_reason")}
                if raw.get("reasoning"):
                    row["reasoning_content"] = raw["reasoning"]
                if m.tool_calls:
                    errs = raw.get("tool_call_errors") or {}
                    row["tool_calls"] = []
                    for tc in m.tool_calls:
                        c = {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        if tc.id in errs:
                            c.update(arguments=None, raw_arguments=errs[tc.id]["arguments_raw"], parse_error=errs[tc.id]["parse_error"])
                        row["tool_calls"].append(c)
                        call_names[tc.id] = tc.name
                steps.append(row)
            elif isinstance(m, ToolMessage):
                tname = call_names.get(m.id, "")
                trw = (rw_dom.get(tname) or {}).get("rw", "invalid")
                steps.append({"step": n, "role": "tool", "source": "env", "content": m.content, "tool_call_id": m.id, "name": tname, "rw": trw})

        success = reward_info["reward"] == 1.0
        traj_id = f"{run_id}::{item['item_id']}::M2::{wid}::s{seed}"
        oracle_rw = {**oracle, "tools_rw_ref": {"inline": tau2_tools_rw()["tools"]}}
        traj: dict[str, Any] = {
            "schema_version": "trajectory_v1",
            "traj_id": traj_id,
            "run_id": run_id,
            "item_id": item["item_id"],
            "prefix_sha256": item.get("prefix_sha256", ""),
            "mode": "M2",
            "world": wid,
            "seed": seed,
            "model": {
                "config_id": f"{agent_client.spec.name}:{agent_client.thinking or 'default'}",
                "model_id": agent_client.spec.served_name,
                "family": agent_client.spec.family,
                "sampling": agent_client.sampling_defaults(),
            },
            "started_at": started,
            "finished_at": now_iso(),
            "messages": steps,
            "decision_window": None,
            "outcome": {
                "success": success,
                "oracle": "tau2_evaluator",
                "reward": reward_info["reward"],
                "details": {"reward_info": reward_info, "empty_assistant": orch.empty_assistant},
                "final_state": None,
            },
            "errors": [],
        }
        traj["decision_window"], _ = extract_window(traj, oracle_rw, k_budget, data_root=data_root)
        p_rec, _ = program_judgment(traj, oracle_rw, k_budget, data_root=data_root)
        if orch.empty_assistant and (traj["decision_window"] or {}).get("commit_type") is None:
            p_rec.update(
                label="NO_COMMIT",
                flags=["empty"],
                needs_judge=False,
                precheck=None,
                derived={"ask_primary": None, "ask_d1": None, "decision_correct": None, "strict_correct": None},
            )
        trajs[idx] = traj
        p_recs[idx] = p_rec

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in [pool.submit(run_one, i) for i in range(len(jobs))]:
            fut.result()

    return [t for t in trajs if t is not None], [p for p in p_recs if p is not None]
