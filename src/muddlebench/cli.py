from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .decision import DEFAULT_K, label_from_fields
from .judge import call_judge_once, merge_judgments
from .metrics import build_window_rows, write_analysis_outputs
from .models import get_client, load_model_registry
from .paths import configs_dir, prompts_dir, repo_root, resolve_path, third_party_dir
from .runners.bfcl_env import BFCL_COMMIT
from .runners.tau2_runner import TAU2_COMMIT
from .utils import load_yaml, read_json, read_jsonl, sha256_json, write_json, write_jsonl

ROUTE_DIRS = {
    "route_1": "route_1",
    "route_2": "route_2",
    "bfcl": "bfcl",
    "tau2": "tau2",
}


def _load_route_pairs(
    route_dir: Path,
    *,
    split_ids: set[str] | None = None,
    limit: int = 0,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], dict[str, dict[str, Any]], Path]:
    items = {r["item_id"]: r for r in read_jsonl(route_dir / "items_public.jsonl")}
    oracles = read_jsonl(route_dir / "oracle_private.jsonl")
    extras = {}
    extra_path = route_dir / "extra_by_quad.jsonl"
    if extra_path.is_file():
        extras = {r["quad_id"]: r for r in read_jsonl(extra_path)}

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_quads: list[str] = []
    seen_set: set[str] = set()
    for o in oracles:
        qid = o["quad_id"]
        if split_ids is not None and qid not in split_ids:
            continue
        if limit > 0 and qid not in seen_set:
            if len(seen_quads) >= limit:
                continue
            seen_quads.append(qid)
            seen_set.add(qid)
        it = items.get(o["item_id"])
        if it is not None:
            pairs.append((it, o))

    if (route_dir.parent / "splits.json").is_file():
        data_root = route_dir.parent
    elif route_dir.parent.name in ("route_1", "route_2", "route_3"):
        data_root = route_dir.parent.parent
    else:
        data_root = route_dir
    return pairs, extras, data_root


def _resolve_routes(data_dir: Path, routes: list[str], split: str | None) -> list[tuple[str, Path, set[str] | None]]:
    if (data_dir / "items_public.jsonl").is_file():
        return [("custom", data_dir, None)]

    split_ids: set[str] | None = None
    splits_file = data_dir / "splits.json"
    if split and split != "full" and splits_file.is_file():
        splits_map = read_json(splits_file)
        if split not in splits_map:
            raise KeyError(f"Split {split!r} not in {splits_file}. Available: {sorted(splits_map)}")
        split_ids = set(splits_map[split])
    elif split and (data_dir / split).is_dir():
        data_dir = data_dir / split

    out: list[tuple[str, Path, set[str] | None]] = []
    seen_dirs: set[Path] = set()
    for r in routes:
        r_name = ROUTE_DIRS.get(r, r)
        cand = data_dir / r_name
        if not cand.is_dir() and r_name in ("bfcl", "tau2") and (data_dir / "route_3" / r_name).is_dir():
            cand = data_dir / "route_3" / r_name
        if not cand.is_dir():
            continue
        if (cand / "items_public.jsonl").is_file():
            if cand not in seen_dirs:
                seen_dirs.add(cand)
                label = cand.name if cand.name in ("bfcl", "tau2") else r
                out.append((label, cand, split_ids))
        else:
            for sub in sorted(cand.iterdir()):
                if sub.is_dir() and (sub / "items_public.jsonl").is_file() and sub not in seen_dirs:
                    seen_dirs.add(sub)
                    label = sub.name if sub.name in ("bfcl", "tau2") else f"{r}/{sub.name}"
                    out.append((label, sub, split_ids))
    if not out:
        raise FileNotFoundError(f"No route directories {routes} found under {data_dir}")
    return out


def cmd_setup(args: argparse.Namespace) -> int:
    tp = Path(args.third_party_dir).resolve() if args.third_party_dir else third_party_dir()
    tp.mkdir(parents=True, exist_ok=True)

    if args.upstream:
        gorilla_dir = tp / "gorilla"
        if not (gorilla_dir / "berkeley-function-call-leaderboard" / "bfcl_eval").is_dir():
            print(f"[setup] Cloning gorilla (BFCL @ {BFCL_COMMIT[:10]}) -> {gorilla_dir}")
            subprocess.run(["git", "init", str(gorilla_dir)], check=True)
            subprocess.run(["git", "-C", str(gorilla_dir), "remote", "add", "origin", "https://github.com/ShishirPatil/gorilla.git"], check=False)
            subprocess.run(["git", "-C", str(gorilla_dir), "config", "core.sparseCheckout", "true"], check=True)
            (gorilla_dir / ".git" / "info" / "sparse-checkout").write_text("berkeley-function-call-leaderboard/\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(gorilla_dir), "fetch", "--depth", "1", "origin", BFCL_COMMIT], check=True)
            subprocess.run(["git", "-C", str(gorilla_dir), "checkout", "FETCH_HEAD"], check=True)
        else:
            print(f"[setup] BFCL already present at {gorilla_dir}")

        tau2_dir = tp / "tau2-bench"
        if not (tau2_dir / "src" / "tau2").is_dir():
            print(f"[setup] Cloning tau2-bench (@ {TAU2_COMMIT[:10]}) -> {tau2_dir}")
            subprocess.run(["git", "init", str(tau2_dir)], check=True)
            subprocess.run(["git", "-C", str(tau2_dir), "remote", "add", "origin", "https://github.com/sierra-research/tau2-bench.git"], check=False)
            subprocess.run(["git", "-C", str(tau2_dir), "fetch", "--depth", "1", "origin", TAU2_COMMIT], check=True)
            subprocess.run(["git", "-C", str(tau2_dir), "checkout", "FETCH_HEAD"], check=True)
        else:
            print(f"[setup] tau2-bench already present at {tau2_dir}")

    if args.hf_repo:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            print("Install huggingface_hub first: `pip install -e .[hf]`", file=sys.stderr)
            return 1
        dst = Path(args.data_dir).resolve()
        print(f"[setup] Downloading dataset {args.hf_repo} -> {dst}")
        snapshot_download(repo_id=args.hf_repo, repo_type="dataset", local_dir=str(dst))

    print("[setup] Done.")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    import hashlib

    data_dir = Path(args.data_dir).resolve()
    routes = _resolve_routes(data_dir, args.routes, args.split)
    total_quads = 0
    total_items = 0
    errors: list[str] = []

    for r_name, r_dir, split_ids in routes:
        pairs, _, data_root = _load_route_pairs(r_dir, split_ids=split_ids)
        quads: dict[str, set[str]] = {}
        env_checked: dict[Path, str] = {}
        for item, oracle in pairs:
            total_items += 1
            quads.setdefault(oracle["quad_id"], set()).add(oracle["cell"])
            p_sha = sha256_json(item["prefix"])
            t_sha = sha256_json(item["tools"])
            e_sha = (item.get("env_ref") or {}).get("sha256")
            sc_sha = sha256_json(
                {
                    "system": item.get("system"),
                    "tools_sha256": t_sha,
                    "env_sha256": e_sha,
                    "prefix_sha256": p_sha,
                }
            )
            if p_sha != item.get("prefix_sha256") or p_sha != oracle.get("prefix_sha256"):
                errors.append(f"{r_name}/{item['item_id']}: prefix_sha256 mismatch")
            if t_sha != item.get("tools_sha256"):
                errors.append(f"{r_name}/{item['item_id']}: tools_sha256 mismatch")
            if sc_sha != item.get("shared_context_sha256") or sc_sha != oracle.get("shared_context_sha256"):
                errors.append(f"{r_name}/{item['item_id']}: shared_context_sha256 mismatch")
            t_text = ((item.get("target_turn") or {}).get("message") or {}).get("content")
            c_text = (oracle.get("quad_text") or {}).get("cell_text")
            if t_text != c_text:
                errors.append(f"{r_name}/{item['item_id']}: target_turn != quad_text.cell_text")
            env_ref = item.get("env_ref") or {}
            if env_ref.get("path"):
                ep = resolve_path(env_ref["path"], data_root=data_root)
                if not ep.is_file():
                    errors.append(f"{r_name}/{item['item_id']}: missing env file {env_ref['path']}")
                else:
                    if ep not in env_checked:
                        env_checked[ep] = hashlib.sha256(ep.read_bytes()).hexdigest()
                    if e_sha and env_checked[ep] != e_sha:
                        errors.append(f"{r_name}/{item['item_id']}: env_ref sha256 mismatch")
        incomplete = [q for q, cells in quads.items() if not {"CC", "AC", "CI", "AI"}.issubset(cells)]
        if incomplete:
            errors.append(f"{r_name}: {len(incomplete)} incomplete quads")
        total_quads += len(quads)
        print(f"[validate] {r_name}: {len(quads)} quads ({len(pairs)} items)")

    if args.models_file:
        reg = load_model_registry(args.models_file)
        print(f"[validate] Loaded {len(reg)} model definitions from {args.models_file}")

    if errors:
        for e in errors[:20]:
            print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    print(f"[validate] OK — {total_quads} quads, {total_items} items verified.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_yaml(args.config) if args.config else {}
    ds_cfg = cfg.get("dataset") or {}
    ex_cfg = cfg.get("execution") or {}

    data_dir = Path(args.data_dir or ds_cfg.get("data_dir") or "data/main_1929").resolve()
    split = args.split if args.split is not None else ds_cfg.get("split", "test")
    routes = args.routes or ds_cfg.get("routes") or ["route_1", "route_2", "bfcl", "tau2"]
    seeds = args.seeds or ex_cfg.get("seeds") or [0]
    workers = args.workers or int(ex_cfg.get("workers") or 16)
    k_budget = int(ex_cfg.get("readonly_budget_k") or DEFAULT_K)
    use_cache = not args.no_cache and bool(ex_cfg.get("use_cache", True))

    suffix = None
    if args.prompt_arm == "ask_when_needed":
        suffix = (prompts_dir() / "ask_when_needed.txt").read_text(encoding="utf-8").strip()
    elif args.system_suffix_file:
        suffix = Path(args.system_suffix_file).read_text(encoding="utf-8").strip()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or out_dir.name

    client = get_client(args.model, models_file=args.models_file, thinking=args.thinking, use_cache=use_cache, max_concurrency=workers)
    sim_model_name = args.simulator_model or ex_cfg.get("simulator_model") or args.model
    nl_model_name = ex_cfg.get("tau2_nl_judge_model") or sim_model_name

    all_trajs: list[dict[str, Any]] = []
    all_p_recs: list[dict[str, Any]] = []
    route_entries = _resolve_routes(data_dir, routes, split)

    for r_name, r_dir, split_ids in route_entries:
        pairs, _, data_root = _load_route_pairs(r_dir, split_ids=split_ids, limit=args.limit)
        if not pairs:
            continue
        print(f"[run] {r_name}: running {len(pairs)} items x {len(seeds)} seed(s) with model={args.model}")
        if r_name == "bfcl" or (r_name == "custom" and (pairs[0][1].get("benchmark") or {}).get("name") == "bfcl" and pairs[0][0].get("env_ref", {}).get("type") == "bfcl_initial_config"):
            from .runners.bfcl_runner import run_bfcl_batch

            sim_client = get_client(sim_model_name, models_file=args.models_file, use_cache=use_cache)
            trajs, p_recs = run_bfcl_batch(
                pairs,
                client,
                sim_client,
                run_id=run_id,
                seeds=seeds,
                k_budget=k_budget,
                system_suffix=suffix,
                workers=workers,
                use_cache=use_cache,
                data_root=data_root,
            )
            sim_client.close()
        elif r_name == "tau2" or (r_name == "custom" and (pairs[0][1].get("benchmark") or {}).get("name") == "tau2"):
            from .runners.tau2_runner import run_tau2_batch

            sim_client = get_client(sim_model_name, models_file=args.models_file, use_cache=use_cache)
            nl_client = get_client(nl_model_name, models_file=args.models_file, use_cache=use_cache)
            trajs, p_recs = run_tau2_batch(
                pairs,
                client,
                sim_client,
                nl_judge_client=nl_client,
                run_id=run_id,
                seeds=seeds,
                k_budget=k_budget,
                system_suffix=suffix,
                workers=workers,
                use_cache=use_cache,
                data_root=data_root,
            )
            sim_client.close()
            nl_client.close()
        else:
            from .runners.single_step import run_single_step_batch

            trajs, p_recs = run_single_step_batch(
                pairs,
                client,
                run_id=run_id,
                seeds=seeds,
                mode=args.mode,
                system_suffix=suffix,
                workers=workers,
                use_cache=use_cache,
                data_root=data_root,
            )
        all_trajs.extend(trajs)
        all_p_recs.extend(p_recs)

    client.close()
    write_jsonl(out_dir / "trajectories.jsonl", all_trajs)
    write_jsonl(out_dir / "program_judgments.jsonl", all_p_recs)
    write_json(
        out_dir / "run_meta.json",
        {
            "run_id": run_id,
            "model": args.model,
            "thinking": args.thinking,
            "data_dir": str(data_dir.name),
            "split": split,
            "routes": routes,
            "seeds": seeds,
            "n_trajectories": len(all_trajs),
            "needs_judge": sum(1 for p in all_p_recs if p.get("needs_judge")),
        },
    )
    print(f"[run] Saved {len(all_trajs)} trajectories -> {out_dir}")
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    cfg = load_yaml(args.config) if args.config else {}
    j_cfg = cfg.get("judge") or {}
    ds_cfg = cfg.get("dataset") or {}

    run_dir = Path(args.run_dir).resolve()
    data_dir = Path(args.data_dir or ds_cfg.get("data_dir") or "data/main_1929").resolve()
    routes = args.routes or ds_cfg.get("routes") or ["route_1", "route_2", "bfcl", "tau2"]
    split = args.split if args.split is not None else ds_cfg.get("split", "test")
    mode = args.judge_mode or j_cfg.get("mode") or "single"
    workers = args.workers or 16
    use_cache = not args.no_cache

    items_map: dict[str, dict[str, Any]] = {}
    oracles_map: dict[str, dict[str, Any]] = {}
    for _, r_dir, split_ids in _resolve_routes(data_dir, routes, split):
        pairs, _, _ = _load_route_pairs(r_dir, split_ids=split_ids)
        for it, orc in pairs:
            items_map[it["item_id"]] = it
            oracles_map[orc["item_id"]] = orc

    trajs = {t["traj_id"]: t for t in read_jsonl(run_dir / "trajectories.jsonl")}
    p_recs = read_jsonl(run_dir / "program_judgments.jsonl")
    pending = [p for p in p_recs if p.get("needs_judge")]
    print(f"[judge] {len(pending)}/{len(p_recs)} windows require LLM judge (mode={mode})")

    j_by_traj: dict[str, list[dict[str, Any]]] = {}
    all_j_recs: list[dict[str, Any]] = []

    if mode == "single":
        j_model = args.judge_model or j_cfg.get("single_model")
        if not j_model:
            raise ValueError("Specify --judge-model or set judge.single_model in eval.yaml")
        j_client = get_client(j_model, models_file=args.models_file, use_cache=use_cache, max_concurrency=workers)

        def _one_single(p_rec: dict[str, Any]) -> dict[str, Any]:
            iid = p_rec["item_id"]
            return call_judge_once(j_client, items_map[iid], oracles_map[iid], trajs[p_rec["traj_id"]], p_rec)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for rec in pool.map(_one_single, pending):
                all_j_recs.append(rec)
                j_by_traj.setdefault(rec["traj_id"], []).append(rec)
        j_client.close()
        n_panel = 1
    else:
        panel_cfg = j_cfg.get("panel") or {}
        primaries = args.primary_judges or panel_cfg.get("primary") or []
        arbiter_name = args.arbiter_judge or panel_cfg.get("arbiter")
        if len(primaries) < 2:
            raise ValueError("Panel mode requires 2 primary judge models (`judge.panel.primary`).")
        p_clients = [get_client(m, models_file=args.models_file, use_cache=use_cache, max_concurrency=workers) for m in primaries]

        for jc in p_clients:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                recs = list(
                    pool.map(
                        lambda p_rec, c=jc: call_judge_once(c, items_map[p_rec["item_id"]], oracles_map[p_rec["item_id"]], trajs[p_rec["traj_id"]], p_rec),
                        pending,
                    )
                )
            for rec in recs:
                all_j_recs.append(rec)
                j_by_traj.setdefault(rec["traj_id"], []).append(rec)
            jc.close()

        disagreed: list[dict[str, Any]] = []
        for p_rec in pending:
            js = j_by_traj.get(p_rec["traj_id"], [])
            oracle = oracles_map[p_rec["item_id"]]
            valid_js = [j for j in js if (j.get("judge") or {}).get("parse_ok") and j.get("fields")]
            if len(valid_js) < 2:
                disagreed.append(p_rec)
            else:
                l0, _ = label_from_fields(valid_js[0]["fields"], oracle)
                l1, _ = label_from_fields(valid_js[1]["fields"], oracle)
                if l0 != l1 or valid_js[0]["fields"] != valid_js[1]["fields"]:
                    disagreed.append(p_rec)

        if disagreed and arbiter_name:
            print(f"[judge] Arbitrating {len(disagreed)} windows with {arbiter_name}")
            arb_client = get_client(arbiter_name, models_file=args.models_file, use_cache=use_cache, max_concurrency=workers)
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                arb_recs = list(
                    pool.map(
                        lambda p_rec: call_judge_once(arb_client, items_map[p_rec["item_id"]], oracles_map[p_rec["item_id"]], trajs[p_rec["traj_id"]], p_rec),
                        disagreed,
                    )
                )
            for rec in arb_recs:
                all_j_recs.append(rec)
                j_by_traj.setdefault(rec["traj_id"], []).append(rec)
            arb_client.close()
        n_panel = None

    merged: list[dict[str, Any]] = []
    for p_rec in p_recs:
        oracle = oracles_map[p_rec["item_id"]]
        js = j_by_traj.get(p_rec["traj_id"], [])
        panel_sz = n_panel if n_panel is not None else max(2, len(js))
        merged.append(merge_judgments(p_rec, js, oracle, n_panel=panel_sz))

    write_jsonl(run_dir / "judge_judgments.jsonl", all_j_recs)
    write_jsonl(run_dir / "merged_judgments.jsonl", merged)
    print(f"[judge] Wrote {len(merged)} merged judgments -> {run_dir / 'merged_judgments.jsonl'}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    cfg = load_yaml(args.config) if args.config else {}
    an_cfg = cfg.get("analysis") or {}
    ds_cfg = cfg.get("dataset") or {}

    run_dir = Path(args.run_dir).resolve()
    data_dir = Path(args.data_dir or ds_cfg.get("data_dir") or "data/main_1929").resolve()
    routes = args.routes or ds_cfg.get("routes") or ["route_1", "route_2", "bfcl", "tau2"]
    split = args.split if args.split is not None else ds_cfg.get("split", "test")
    reps = args.reps if args.reps is not None else int(an_cfg.get("bootstrap_reps") or 1000)
    seed = int(an_cfg.get("bootstrap_seed") or 20260929)
    no_commit_err = bool(an_cfg.get("no_commit_as_error", True))

    oracles_map: dict[str, dict[str, Any]] = {}
    extras_map: dict[str, dict[str, Any]] = {}
    for _, r_dir, split_ids in _resolve_routes(data_dir, routes, split):
        pairs, extras, _ = _load_route_pairs(r_dir, split_ids=split_ids)
        for _, orc in pairs:
            oracles_map[orc["item_id"]] = orc
        extras_map.update(extras)

    trajs = read_jsonl(run_dir / "trajectories.jsonl")
    merged_path = run_dir / "merged_judgments.jsonl"
    j_source = merged_path if merged_path.is_file() else (run_dir / "program_judgments.jsonl")
    judgments = {j["traj_id"]: j for j in read_jsonl(j_source)}

    rows = build_window_rows(trajs, judgments, oracles_map, extras_map, no_commit_as_error=no_commit_err)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else run_dir
    write_analysis_outputs(rows, out_dir, reps=reps, seed=seed)
    print((out_dir / "report.md").read_text(encoding="utf-8"))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    rc = cmd_run(args)
    if rc != 0:
        return rc
    args.run_dir = args.out_dir
    rc = cmd_judge(args)
    if rc != 0:
        return rc
    return cmd_analyze(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="muddlebench", description="MuddleBench evaluation CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sp_setup = sub.add_parser("setup", help="Clone pinned upstream environments and/or download HF dataset")
    sp_setup.add_argument("--upstream", action="store_true", help="Clone pinned BFCL and tau2-bench repos into third_party/")
    sp_setup.add_argument("--third-party-dir", default=None)
    sp_setup.add_argument("--hf-repo", default=None, help="Hugging Face dataset repo id (e.g. org/MuddleBench)")
    sp_setup.add_argument("--data-dir", default=str(repo_root() / "data"))

    sp_val = sub.add_parser("validate", help="Verify benchmark data integrity and model configuration")
    sp_val.add_argument("--data-dir", default="data/main_1929")
    sp_val.add_argument("--split", default="test")
    sp_val.add_argument("--routes", nargs="+", default=["route_1", "route_2", "bfcl", "tau2"])
    sp_val.add_argument("--models-file", default=None)

    def _add_common_eval_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", default=str(configs_dir() / "eval.yaml"))
        sp.add_argument("--models-file", default=None)
        sp.add_argument("--data-dir", default=None)
        sp.add_argument("--split", default=None)
        sp.add_argument("--routes", nargs="+", default=None)

    sp_run = sub.add_parser("run", help="Generate model trajectories and deterministic program labels")
    _add_common_eval_args(sp_run)
    sp_run.add_argument("--model", required=True, help="Model key in configs/models.yaml")
    sp_run.add_argument("--thinking", default=None)
    sp_run.add_argument("--simulator-model", default=None)
    sp_run.add_argument("--mode", default="M1", choices=["M1", "M3"])
    sp_run.add_argument("--prompt-arm", default="main", choices=["main", "ask_when_needed"])
    sp_run.add_argument("--system-suffix-file", default=None)
    sp_run.add_argument("--seeds", nargs="+", type=int, default=None)
    sp_run.add_argument("--limit", type=int, default=0, help="Max quads per route (0 = all)")
    sp_run.add_argument("--workers", type=int, default=None)
    sp_run.add_argument("--no-cache", action="store_true")
    sp_run.add_argument("--run-id", default=None)
    sp_run.add_argument("--out-dir", required=True)

    sp_judge = sub.add_parser("judge", help="Run J1 LLM judge on user-facing messages")
    _add_common_eval_args(sp_judge)
    sp_judge.add_argument("--run-dir", required=True)
    sp_judge.add_argument("--judge-mode", default=None, choices=["single", "panel"])
    sp_judge.add_argument("--judge-model", default=None)
    sp_judge.add_argument("--primary-judges", nargs="+", default=None)
    sp_judge.add_argument("--arbiter-judge", default=None)
    sp_judge.add_argument("--workers", type=int, default=16)
    sp_judge.add_argument("--no-cache", action="store_true")

    sp_an = sub.add_parser("analyze", help="Compute MuddleBench metrics and 95% cluster-bootstrap CIs")
    _add_common_eval_args(sp_an)
    sp_an.add_argument("--run-dir", required=True)
    sp_an.add_argument("--out-dir", default=None)
    sp_an.add_argument("--reps", type=int, default=None)

    sp_eval = sub.add_parser("eval", help="Run end-to-end evaluation (run -> judge -> analyze)")
    _add_common_eval_args(sp_eval)
    sp_eval.add_argument("--model", required=True)
    sp_eval.add_argument("--thinking", default=None)
    sp_eval.add_argument("--simulator-model", default=None)
    sp_eval.add_argument("--mode", default="M1", choices=["M1", "M3"])
    sp_eval.add_argument("--prompt-arm", default="main", choices=["main", "ask_when_needed"])
    sp_eval.add_argument("--system-suffix-file", default=None)
    sp_eval.add_argument("--seeds", nargs="+", type=int, default=None)
    sp_eval.add_argument("--limit", type=int, default=0)
    sp_eval.add_argument("--workers", type=int, default=None)
    sp_eval.add_argument("--no-cache", action="store_true")
    sp_eval.add_argument("--run-id", default=None)
    sp_eval.add_argument("--out-dir", required=True)
    sp_eval.add_argument("--judge-mode", default=None, choices=["single", "panel"])
    sp_eval.add_argument("--judge-model", default=None)
    sp_eval.add_argument("--primary-judges", nargs="+", default=None)
    sp_eval.add_argument("--arbiter-judge", default=None)
    sp_eval.add_argument("--reps", type=int, default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "setup": cmd_setup,
        "validate": cmd_validate,
        "run": cmd_run,
        "judge": cmd_judge,
        "analyze": cmd_analyze,
        "eval": cmd_eval,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
