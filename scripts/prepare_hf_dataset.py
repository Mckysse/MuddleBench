#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from muddlebench.utils import read_json, read_jsonl, sha256_json, write_json, write_jsonl  # noqa: E402

ROUTE_MAP = {"A": "route_1", "B": "route_2", "C": "route_3", "route_a": "route_1", "route_b": "route_2", "route_c": "route_3"}
RULE_MAP_S_TO_A = {
    "S_FOCAL_ARTIFACT_ANAPHORA": "A01_ENTITY_ANAPHORA",
    "S_OMITTED_FOCAL_TOPIC": "A02_ARGUMENT_ELLIPSIS",
    "S_CONSTRAINT_PATCH": "A03_CONSTRAINT_PATCH",
    "S_PREDICATE_ELLIPSIS": "A04_PREDICATE_ELLIPSIS",
    "S_ORDINAL_CARDINAL_SELECTION": "A05_ENUMERATED_SELECTION",
    "S_ONE_ANAPHORA": "A06_NONENTITY_PROFORM",
    "S_SHORT_SLOT_REPLY": "A07_WH_ANSWER_FRAGMENT",
    "S_COMPLEMENT_FOLLOWUP": "A08_COMPLEMENT_FOLLOWUP",
    "S_SLUICING": "A09_BARE_SLUICE",
    "S_ADJACENT_POLAR_REPLY": "A10_POLAR_REPLY",
    "S_CONTEXT_RESOLVED_NAME": "A11_CONTEXT_RESOLVED_NAME",
    "S_DERIVED_VALUE": "A12_DERIVED_VALUE",
    "S_SCALAR_PREFERENCE": "A13_SCALAR_PREFERENCE",
    "A_ENTITY_ANAPHORA": "A01_ENTITY_ANAPHORA",
    "A_ARGUMENT_ELLIPSIS": "A02_ARGUMENT_ELLIPSIS",
    "A_INCREMENTAL_CONSTRAINT_PATCH": "A03_CONSTRAINT_PATCH",
    "A_CONSTRAINT_PATCH": "A03_CONSTRAINT_PATCH",
    "A_ACTION_ELLIPSIA_RETRY": "A04_PREDICATE_ELLIPSIS",
    "A_ACTION_ELLIPSIS_RETRY": "A04_PREDICATE_ELLIPSIS",
    "A_PREDICATE_ELLIPSIS": "A04_PREDICATE_ELLIPSIS",
    "A_ENUMERATED_SELECTION": "A05_ENUMERATED_SELECTION",
    "A_NONENTITY_PROFORM": "A06_NONENTITY_PROFORM",
    "A_WH_ANSWER_FRAGMENT": "A07_WH_ANSWER_FRAGMENT",
    "A_COMPLEMENT_FOLLOWUP": "A08_COMPLEMENT_FOLLOWUP",
    "A_BARE_SLUICE": "A09_BARE_SLUICE",
    "A_POLAR_REPLY": "A10_POLAR_REPLY",
    "A_CONTEXT_RESOLVED_NAME": "A11_CONTEXT_RESOLVED_NAME",
    "A_DERIVED_VALUE": "A12_DERIVED_VALUE",
    "A_SCALAR_PREFERENCE": "A13_SCALAR_PREFERENCE",
}


def _rewrite_ref_path(path_str: str, env_prefix: str) -> str:
    s = str(path_str)
    if "/bfcl/env/" in s:
        fname = s.rsplit("/", 1)[-1]
        return f"{env_prefix}/env/{fname}" if env_prefix else f"env/{fname}"
    if "/tau2/env/" in s:
        fname = s.rsplit("/", 1)[-1]
        return f"{env_prefix}/env/{fname}" if env_prefix else f"env/{fname}"
    if "third_party/gorilla/" in s:
        return "third_party/gorilla/" + s.split("third_party/gorilla/", 1)[1]
    if "repo__sierra-research__tau2-bench/" in s:
        return "third_party/tau2-bench/" + s.split("repo__sierra-research__tau2-bench/", 1)[1]
    if "configs/tools_rw/" in s:
        return "configs/tools_rw/" + s.split("configs/tools_rw/", 1)[1]
    return s


def _load_lhaw_lookup(lhaw_json: Path | None) -> dict[str, list[str]]:
    if not lhaw_json or not lhaw_json.is_file():
        return {}
    rows = read_json(lhaw_json)
    out: dict[str, list[str]] = {}
    for r in rows if isinstance(rows, list) else []:
        qs: list[str] = []
        for eq in r.get("expected_questions") or []:
            for q in (eq.get("questions") if isinstance(eq, dict) else [eq]) or []:
                q_str = str(q).strip()
                if q_str and q_str not in qs:
                    qs.append(q_str)
        if not qs:
            continue
        if r.get("variant_id"):
            out[str(r["variant_id"])] = qs
        if r.get("dataset") and r.get("original_task"):
            out.setdefault(f"lhaw/{r['dataset']}/{r['original_task']}", qs)
    return out


def sanitize_env_bytes(src_env: Path) -> tuple[bytes, str]:
    obj = read_json(src_env)
    if isinstance(obj, dict) and isinstance(obj.get("base_db"), dict) and obj["base_db"].get("path"):
        obj["base_db"]["path"] = _rewrite_ref_path(str(obj["base_db"]["path"]), "")
        raw = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    else:
        raw = src_env.read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def sanitize_item_and_oracle(
    item: dict[str, Any],
    oracle: dict[str, Any],
    extra: dict[str, Any] | None,
    *,
    env_prefix: str,
    env_sha_override: str | None = None,
    lhaw_lookup: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    it = copy.deepcopy(item)
    orc = copy.deepcopy(oracle)

    if isinstance(it.get("system"), dict) and it["system"].get("ref"):
        it["system"]["ref"] = _rewrite_ref_path(it["system"]["ref"], env_prefix)

    if isinstance(it.get("tools"), list):
        for t in it["tools"]:
            if isinstance(t, dict) and t.get("ref"):
                t["ref"] = _rewrite_ref_path(t["ref"], env_prefix)
    elif isinstance(it.get("tools"), dict) and it["tools"].get("ref"):
        it["tools"]["ref"] = _rewrite_ref_path(it["tools"]["ref"], env_prefix)

    if isinstance(it.get("env_ref"), dict) and it["env_ref"].get("path"):
        it["env_ref"]["path"] = _rewrite_ref_path(it["env_ref"]["path"], env_prefix)
        if env_sha_override:
            it["env_ref"]["sha256"] = env_sha_override

    prefix_sha = sha256_json(it["prefix"])
    tools_sha = sha256_json(it["tools"])
    env_sha = (it.get("env_ref") or {}).get("sha256")
    shared_sha = sha256_json(
        {
            "system": it.get("system"),
            "tools_sha256": tools_sha,
            "env_sha256": env_sha,
            "prefix_sha256": prefix_sha,
        }
    )
    it["prefix_sha256"] = prefix_sha
    it["tools_sha256"] = tools_sha
    it["shared_context_sha256"] = shared_sha

    orc["prefix_sha256"] = prefix_sha
    orc["shared_context_sha256"] = shared_sha
    clean_oracle_text_fields(orc)

    if isinstance(orc.get("benchmark"), dict):
        orc["benchmark"].pop("source_path", None)

    if isinstance(orc.get("tools_rw_ref"), dict) and orc["tools_rw_ref"].get("path"):
        orc["tools_rw_ref"]["path"] = _rewrite_ref_path(orc["tools_rw_ref"]["path"], env_prefix)

    if (orc.get("benchmark") or {}).get("name") == "lhaw":
        var_id = (((extra or {}).get("source") or {}).get("construction") or {}).get("lhaw_variant")
        qs = lhaw_lookup.get(str(var_id)) or lhaw_lookup.get(str(orc.get("base_task_id"))) or []
        if qs:
            orc["positions"]["k"]["example_questions"] = qs[:3]

    return it, orc


def clean_oracle_text_fields(orc: dict[str, Any]) -> None:
    orc.pop("provenance", None)
    orc.pop("qc", None)
    orc.pop("extra", None)
    orc.pop("controls", None)
    orc.pop("twin_checks", None)

    if isinstance(orc.get("env_patch_shared"), dict):
        orc["env_patch_shared"].pop("description", None)
        orc["env_patch_shared"].pop("legality_check", None)

    pos = orc.get("positions") or {}
    k_pos = pos.get("k")
    if isinstance(k_pos, dict):
        sd = k_pos.get("slot_description")
        if isinstance(sd, str):
            sd = sd.replace(" \u7684 ", " parameter ").replace("\uff08", " (").replace("\uff09", ")")
            k_pos["slot_description"] = sd
        sf = k_pos.get("surface_forms")
        if isinstance(sf, dict) and isinstance(sf.get("W2"), list):
            sf["W2"] = [
                "(alternative value not specified in LHAW)" if "\u672a\u7ed9\u51fa\u7684\u5176\u4ed6\u53d6\u503c" in str(x) else x
                for x in sf["W2"]
            ]

    s_pos = pos.get("s")
    if isinstance(s_pos, dict):
        if isinstance(s_pos.get("antecedent_ref"), dict):
            s_pos["antecedent_ref"].pop("note", None)
        desc = s_pos.get("description")
        if isinstance(desc, str):
            for cn_prefix in (
                "\u76ee\u6807\u8f6e\u4e2d\u4f9d\u8d56\u4e0a\u4e0b\u6587\u7684\u7247\u6bb5",
                "\u76ee\u6807\u8f6e\u4e2d\u6307\u79f0\u5bf9\u8c61\u7684\u7247\u6bb5",
                "\u76ee\u6807\u8f6e\u4e2d\u7684\u4f9d\u8d56\u7247\u6bb5",
            ):
                desc = desc.replace(cn_prefix, "Context-dependent span in target turn")
            desc = (
                desc.replace("\uff08\u663e\u5f0f\u5f62\u5f0f", " (explicit form:")
                .replace("\uff0c\u4f9d\u8d56\u4e0a\u4e0b\u6587\u7684\u5f62\u5f0f", ", context-dependent form:")
                .replace("\uff09\u6307\u7684\u662f\u54ea\u4e2a\u5bf9\u8c61", ")")
                .replace("\uff09\u7531\u524d\u6587\u6062\u590d\u4e3a", ") resolved from context as")
                .replace("\uff09", ")")
            )
            s_pos["description"] = desc

    for w in orc.get("twin_worlds") or []:
        if isinstance(w.get("k_value"), str) and "\u672a\u7ed9\u51fa\u7684\u5176\u4ed6\u53d6\u503c" in w["k_value"]:
            w["k_value"] = "(alternative value not specified in LHAW)"
        if isinstance(w.get("expected_final_state"), dict):
            w["expected_final_state"]["ref"] = None
        if isinstance(w.get("exec_check"), dict):
            w["exec_check"] = {"passed": bool(w["exec_check"].get("passed", True))}


def sanitize_extra(extra: dict[str, Any]) -> dict[str, Any]:
    raw_route = str(extra.get("route") or "")
    s_rule = str(extra.get("s_rule") or "")
    k_rule = str(extra.get("k_rule") or "")
    src = extra.get("source") or {}
    return {
        "quad_id": extra["quad_id"],
        "route": ROUTE_MAP.get(raw_route, raw_route),
        "dataset": extra.get("dataset"),
        "base_task_id": extra.get("base_task_id"),
        "dialogue_id": extra.get("dialogue_id") or src.get("dialogue_id"),
        "s_source": extra.get("s_source"),
        "ambiguity_rule": RULE_MAP_S_TO_A.get(s_rule, s_rule.replace("S_", "A_")),
        "completeness_rule": k_rule.replace("K_", "C_"),
        "k_anchor": extra.get("k_anchor"),
        "k_stratum": extra.get("k_stratum", "main"),
        "variant_rank": extra.get("variant_rank", 0),
    }


def export_route_dir(
    src_dir: Path,
    dst_dir: Path,
    *,
    env_src_roots: list[Path],
    env_prefix: str,
    lhaw_lookup: dict[str, list[str]],
) -> dict[str, int]:
    items_raw = {r["item_id"]: r for r in read_jsonl(src_dir / "items_public.jsonl")}
    oracles_raw = read_jsonl(src_dir / "oracle_private.jsonl")
    extras_raw = {}
    if (src_dir / "extra_by_quad.jsonl").is_file():
        extras_raw = {r["quad_id"]: r for r in read_jsonl(src_dir / "extra_by_quad.jsonl")}
    else:
        for o in oracles_raw:
            if o.get("extra") and o["quad_id"] not in extras_raw:
                extras_raw[o["quad_id"]] = {"quad_id": o["quad_id"], **o["extra"]}

    clean_items: list[dict[str, Any]] = []
    clean_oracles: list[dict[str, Any]] = []
    env_payloads: dict[str, tuple[Path, bytes, str]] = {}

    for o in oracles_raw:
        raw_it = items_raw[o["item_id"]]
        orig_env_path = (raw_it.get("env_ref") or {}).get("path")
        env_sha = None
        if orig_env_path:
            fname = Path(orig_env_path).name
            if fname not in env_payloads:
                dst_env = dst_dir / "env" / fname
                for root in env_src_roots:
                    cand = root / orig_env_path
                    if cand.is_file():
                        raw_bytes, sha = sanitize_env_bytes(cand)
                        env_payloads[fname] = (dst_env, raw_bytes, sha)
                        break
            if fname in env_payloads:
                env_sha = env_payloads[fname][2]

        it_clean, orc_clean = sanitize_item_and_oracle(
            raw_it,
            o,
            extras_raw.get(o["quad_id"]),
            env_prefix=env_prefix,
            env_sha_override=env_sha,
            lhaw_lookup=lhaw_lookup,
        )
        clean_items.append(it_clean)
        clean_oracles.append(orc_clean)

    if env_payloads:
        (dst_dir / "env").mkdir(parents=True, exist_ok=True)
        def _write_env(entry: tuple[Path, bytes, str]) -> int:
            d, payload, _ = entry
            d.write_bytes(payload)
            return 1
        with ThreadPoolExecutor(max_workers=32) as ex:
            list(ex.map(_write_env, env_payloads.values()))

    clean_extras = [sanitize_extra(x) for x in extras_raw.values()]
    write_jsonl(dst_dir / "items_public.jsonl", clean_items)
    write_jsonl(dst_dir / "oracle_private.jsonl", clean_oracles)
    write_jsonl(dst_dir / "extra_by_quad.jsonl", clean_extras)
    return {"items": len(clean_items), "quads": len({o["quad_id"] for o in clean_oracles}), "env_files": len(env_payloads)}


def build_sample_cases(main_dir: Path, examples_dir: Path) -> None:
    sample_items: list[dict[str, Any]] = []
    sample_oracles: list[dict[str, Any]] = []
    sample_extras: list[dict[str, Any]] = []

    targets = (("route_1", "hammerbench"), ("route_2", "when2call"))
    for route_name, target_bench in targets:
        r_dir = main_dir / route_name
        items = {r["item_id"]: r for r in read_jsonl(r_dir / "items_public.jsonl")}
        oracles = read_jsonl(r_dir / "oracle_private.jsonl")
        extras = {r["quad_id"]: r for r in read_jsonl(r_dir / "extra_by_quad.jsonl")}
        picked_qid = None
        for o in oracles:
            if (o.get("benchmark") or {}).get("name") == target_bench:
                picked_qid = o["quad_id"]
                break
        picked_qid = picked_qid or oracles[0]["quad_id"]
        for o in [x for x in oracles if x["quad_id"] == picked_qid]:
            sample_items.append(items[o["item_id"]])
            sample_oracles.append(o)
        if picked_qid in extras:
            sample_extras.append(extras[picked_qid])

    items_dir = examples_dir / "sample_items"
    write_jsonl(items_dir / "items_public.jsonl", sample_items)
    write_jsonl(items_dir / "oracle_private.jsonl", sample_oracles)
    write_jsonl(items_dir / "extra_by_quad.jsonl", sample_extras)


def main() -> int:
    ap = argparse.ArgumentParser(description="Export sanitized MuddleBench dataset for Hugging Face release.")
    ap.add_argument("--eval-kit-dir", required=True, help="Path to frozen eval kit root")
    ap.add_argument("--extra-env-root", default=None, help="Optional extra root containing route_3 env snapshots")
    ap.add_argument("--full-5383-dir", default=None, help="Optional path to 5,383 full dataset export")
    ap.add_argument("--lhaw-json", default=None, help="Optional path to ScaleAI/lhaw test.json")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "hf_dataset"))
    ap.add_argument("--update-examples", action="store_true")
    args = ap.parse_args()

    kit_dir = Path(args.eval_kit_dir).resolve()
    env_roots = [kit_dir]
    if args.extra_env_root:
        env_roots.append(Path(args.extra_env_root).resolve())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lhaw_json = Path(args.lhaw_json).resolve() if args.lhaw_json else None
    lhaw_lookup = _load_lhaw_lookup(lhaw_json)
    if lhaw_lookup:
        write_json(REPO_ROOT / "configs" / "lhaw_questions.json", lhaw_lookup)

    card = REPO_ROOT / "hf_dataset_card" / "README.md"
    if card.is_file():
        shutil.copy2(card, out_dir / "README.md")

    main_out = out_dir / "main_1929"
    route_src_map = {
        "route_1": kit_dir / "data" / "full" / "route_A",
        "route_2": kit_dir / "data" / "full" / "route_B",
        "bfcl": kit_dir / "data" / "full" / "bfcl",
        "tau2": kit_dir / "data" / "full" / "tau2",
    }
    summary_main: dict[str, Any] = {}
    for dst_name, src_path in route_src_map.items():
        summary_main[dst_name] = export_route_dir(
            src_path,
            main_out / dst_name,
            env_src_roots=env_roots,
            env_prefix=dst_name,
            lhaw_lookup=lhaw_lookup,
        )

    splits_map: dict[str, list[str]] = {}
    for split_name in ("full", "train", "val", "test", "heldout"):
        qids: set[str] = set()
        for r_old in ("route_A", "route_B", "bfcl", "tau2"):
            p = kit_dir / "data" / split_name / r_old / "oracle_private.jsonl"
            if p.is_file():
                for row in read_jsonl(p):
                    qids.add(row["quad_id"])
        splits_map[split_name] = sorted(qids)
    write_json(main_out / "splits.json", splits_map)

    summary_5383: dict[str, Any] = {}
    if args.full_5383_dir:
        full_src = Path(args.full_5383_dir).resolve()
        full_out = out_dir / "full_5383"
        for old_r, new_r in (("route_a", "route_1"), ("route_b", "route_2"), ("route_c", "route_3")):
            r_root = full_src / old_r
            if not r_root.is_dir():
                continue
            for sub in sorted(r_root.iterdir()):
                if (sub / "oracle_private.jsonl").is_file():
                    rel_prefix = f"{new_r}/{sub.name}"
                    summary_5383[rel_prefix] = export_route_dir(
                        sub,
                        full_out / new_r / sub.name,
                        env_src_roots=env_roots,
                        env_prefix=rel_prefix,
                        lhaw_lookup=lhaw_lookup,
                    )

    if args.update_examples:
        build_sample_cases(main_out, REPO_ROOT / "examples")

    manifest = {
        "benchmark": "MuddleBench",
        "main_1929": {"splits": {k: len(v) for k, v in splits_map.items()}, "routes": summary_main},
        "full_5383": summary_5383,
    }
    write_json(out_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
