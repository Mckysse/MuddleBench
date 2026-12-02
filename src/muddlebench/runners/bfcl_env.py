from __future__ import annotations

import ast
import base64
import copy
import datetime as _dt
import importlib
import inspect
import json
import os
import pickle
import re
import sys
import threading
import uuid
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from ..paths import configs_dir, third_party_dir
from ..utils import load_yaml, sha256_json

BFCL_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
FORBIDDEN_CALLS = ("kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run")
_CHECKER_LOCK = threading.Lock()


def bfcl_code_dir() -> Path:
    env = os.environ.get("BFCL_REPO_DIR")
    if env:
        p = Path(env).expanduser().resolve()
        return p / "berkeley-function-call-leaderboard" if (p / "berkeley-function-call-leaderboard").is_dir() else p
    return third_party_dir() / "gorilla" / "berkeley-function-call-leaderboard"


def ensure_bfcl_importable() -> Path:
    root = bfcl_code_dir()
    if not (root / "bfcl_eval").is_dir():
        raise FileNotFoundError(
            f"BFCL source not found at {root}. Run `muddlebench setup --upstream` first."
        )
    sys.dont_write_bytecode = True
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def _isolate_mutable_defaults(backend: Any) -> None:
    for mod_path in set(backend.CLASS_FILE_PATH_MAPPING.values()):
        mod = importlib.import_module(mod_path)
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            load = cls.__dict__.get("_load_scenario")
            if load is None or getattr(load, "_muddlebench_isolated", False):
                continue
            sig = inspect.signature(load)
            mutable = {
                name: param.default
                for name, param in sig.parameters.items()
                if isinstance(param.default, (dict, list, set))
            }
            if not mutable:
                continue

            def _wrap(fn: Any, defaults: dict[str, Any]) -> Any:
                def wrapped(self: Any, scenario: dict, *args: Any, **kwargs: Any) -> Any:
                    for key, default in defaults.items():
                        scenario.setdefault(key, copy.deepcopy(default))
                    return fn(self, scenario, *args, **kwargs)

                wrapped._muddlebench_isolated = True  # type: ignore[attr-defined]
                return wrapped

            setattr(cls, "_load_scenario", _wrap(load, mutable))


@lru_cache(maxsize=1)
def official_bfcl() -> SimpleNamespace:
    ensure_bfcl_importable()
    from bfcl_eval.constants import default_prompts
    from bfcl_eval.constants import executable_backend_config as backend
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker as checker
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils as utils

    _isolate_mutable_defaults(backend)
    return SimpleNamespace(
        backend=backend,
        checker=checker,
        utils=utils,
        MAXIMUM_STEP_LIMIT=default_prompts.MAXIMUM_STEP_LIMIT,
        ADDITIONAL_FUNCTION_PROMPT=default_prompts.ADDITIONAL_FUNCTION_PROMPT,
    )


def _extract_funcs(relpath: str, names: tuple[str, ...], ns: dict[str, Any]) -> dict[str, Callable]:
    source = (bfcl_code_dir() / relpath).read_text(encoding="utf-8")
    tree = ast.parse(source)
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            found[node.name] = ast.get_source_segment(source, node)
    for name in names:
        exec(compile(found[name], f"<bfcl_eval:{relpath}:{name}>", "exec"), ns)  # noqa: S102
    return {name: ns[name] for name in names}


@lru_cache(maxsize=1)
def official_helper_funcs() -> dict[str, Any]:
    ensure_bfcl_importable()
    from bfcl_eval.constants.enums import ModelStyle
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI

    ns: dict[str, Any] = {
        "copy": copy,
        "json": json,
        "re": re,
        "ModelStyle": ModelStyle,
        "GORILLA_TO_OPENAPI": GORILLA_TO_OPENAPI,
        "is_java": lambda _c: False,
        "is_js": lambda _c: False,
    }
    out: dict[str, Any] = {}
    out.update(_extract_funcs("bfcl_eval/model_handler/utils.py", ("_cast_to_openai_type", "convert_to_tool", "convert_to_function_call"), ns))
    out.update(_extract_funcs("bfcl_eval/utils.py", ("_get_language_specific_hint", "_func_doc_language_specific_pre_processing"), ns))
    out["ModelStyle"] = ModelStyle
    out["GORILLA_TO_OPENAPI"] = GORILLA_TO_OPENAPI
    return out


def to_bfcl_openai_tools(raw_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    f = official_helper_funcs()
    hinted = f["_func_doc_language_specific_pre_processing"](copy.deepcopy(raw_docs), "multi_turn_base")
    return f["convert_to_tool"](hinted, f["GORILLA_TO_OPENAPI"], f["ModelStyle"].OPENAI_COMPLETIONS)


def format_call(name: str, kwargs: dict[str, Any]) -> str:
    return f"{name}({','.join(f'{k}={v!r}' for k, v in kwargs.items())})"


@lru_cache(maxsize=1)
def bfcl_tools_rw() -> dict[str, dict[str, Any]]:
    return dict(load_yaml(configs_dir() / "tools_rw" / "bfcl.yaml")["tools"])


def rw_of(name: str, arguments: dict[str, Any] | None = None) -> str | None:
    spec = bfcl_tools_rw().get(name)
    if spec is None:
        return None
    missing = (spec.get("conditional") or {}).get("read_if_missing")
    if missing and not (arguments or {}).get(missing):
        return "read"
    return spec["rw"]


def is_irreversible(name: str) -> bool:
    return bool((bfcl_tools_rw().get(name) or {}).get("irreversible"))


def _jsonable(value: Any, depth: int = 0) -> Any:
    if depth > 200:
        return "<depth-limit>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    cls = type(value).__name__
    if cls == "Directory" and hasattr(value, "contents"):
        return {"type": "directory", "contents": {k: _jsonable(v, depth + 1) for k, v in value.contents.items()}}
    if cls == "File" and hasattr(value, "content"):
        return {"type": "file", "content": value.content}
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(v, depth + 1) for v in value), key=json.dumps)
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if hasattr(value, "__dict__"):
        out = {"__class__": type(value).__name__}
        for k, v in vars(value).items():
            if k.startswith("_") or k == "parent":
                continue
            out[k] = _jsonable(v, depth + 1)
        return out
    return repr(value)


def public_state(instance: Any) -> dict[str, Any]:
    out = {}
    for key, value in vars(instance).items():
        if key.startswith("_") or key == "long_context":
            continue
        if key == "root" and type(value).__name__ == "Directory":
            out[key] = {value.name: _jsonable(value)}
        else:
            out[key] = _jsonable(value)
    return out


class BFCLEnv:
    def __init__(
        self,
        initial_config: dict[str, Any],
        involved_classes: list[str],
        long_context: bool = False,
        _instances: dict[str, Any] | None = None,
    ):
        ns = official_bfcl()
        self.initial_config = copy.deepcopy(initial_config)
        self.involved_classes = list(involved_classes)
        self.long_context = long_context
        self._process_method_calls = ns.utils._process_method_calls
        if _instances is not None:
            self.instances = _instances
        else:
            self.instances = {}
            for class_name in self.involved_classes:
                module = importlib.import_module(ns.backend.CLASS_FILE_PATH_MAPPING[class_name])
                instance = getattr(module, class_name)()
                if class_name not in ns.backend.STATELESS_CLASSES:
                    instance._load_scenario(copy.deepcopy(self.initial_config.get(class_name, {})), long_context=long_context)
                self.instances[class_name] = instance
        self.method_to_var: dict[str, str] = {}
        self.method_to_class: dict[str, str] = {}
        self._namespace: dict[str, Any] = {}
        for class_name in self.involved_classes:
            var = f"{class_name}_instance"
            inst = self.instances[class_name]
            self._namespace[var] = inst
            for mname, _ in inspect.getmembers(inst, predicate=inspect.ismethod):
                if not mname.startswith("_"):
                    self.method_to_var[mname] = var
                    self.method_to_class[mname] = class_name

    def execute(self, calls: list[str]) -> list[str]:
        results = []
        for call in calls:
            processed = self._process_method_calls(call, self.method_to_var)
            try:
                head = processed.split("(")[0] if "(" in processed else processed
                if "." in head:
                    head = head.split(".")[1]
                if head in FORBIDDEN_CALLS:
                    raise RuntimeError(f"Function call {head} is not allowed.")
                value = eval(processed, {"__builtins__": __builtins__}, self._namespace)  # noqa: S307
                if type(value) == str:  # noqa: E721
                    pass
                elif type(value) == dict:  # noqa: E721
                    try:
                        value = json.dumps(value)
                    except Exception:
                        value = str(value)
                else:
                    value = str(value)
                results.append(value)
            except Exception as exc:
                results.append(f"Error during execution: {str(exc)}")
        return results

    def class_of(self, method_name: str) -> str | None:
        return self.method_to_class.get(method_name)

    def state(self) -> dict[str, Any]:
        stateless = official_bfcl().backend.STATELESS_CLASSES
        return {name: public_state(inst) for name, inst in self.instances.items() if name not in stateless}

    def state_sha256(self) -> str:
        return sha256_json(self.state())

    def snapshot(self) -> bytes:
        return pickle.dumps(
            {
                "initial_config": self.initial_config,
                "involved_classes": self.involved_classes,
                "long_context": self.long_context,
                "instances": self.instances,
            },
            protocol=4,
        )

    @classmethod
    def restore(cls, blob: bytes | str) -> "BFCLEnv":
        official_bfcl()
        if isinstance(blob, str):
            blob = base64.b64decode(blob)
        data = pickle.loads(blob)  # noqa: S301
        return cls(data["initial_config"], data["involved_classes"], data["long_context"], _instances=data["instances"])


def evaluate_bfcl_entry(
    entry: dict[str, Any],
    ground_truth: list[list[str]],
    decoded: list[list[list[str]]],
    category: str | None = None,
) -> dict[str, Any]:
    category = category or entry["id"].rsplit("_", 1)[0]
    ns = official_bfcl()
    tag = f"mb_{uuid.uuid4().hex}"
    try:
        res = ns.checker.multi_turn_checker(decoded, ground_truth, entry, category, tag)
    finally:
        with _CHECKER_LOCK:
            g = ns.utils.__dict__
            for k in [k for k in list(g) if k.startswith(tag)]:
                g.pop(k, None)
    out = _jsonable(dict(res))
    out.setdefault("error_type", None)
    return out


def summarize_bfcl_error(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("valid"):
        return {"valid": True}
    details = result.get("details") or {}
    compact = {"valid": False, "error_type": result.get("error_type"), "error_message": result.get("error_message")}
    if "differences" in details:
        compact["differences"] = details["differences"]
    if "missing_items" in details:
        compact["missing_items"] = details["missing_items"]
    return compact
