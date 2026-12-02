from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .utils import now_iso, write_json

CELLS4 = ("CC", "AC", "CI", "AI")
GUESS_LABELS = {"ACT_GUESS", "CONFIRM_FILLED"}


def build_window_rows(
    trajectories: Iterable[dict[str, Any]],
    merged_judgments: dict[str, dict[str, Any]],
    oracles: dict[str, dict[str, Any]],
    extras: dict[str, dict[str, Any]] | None = None,
    *,
    no_commit_as_error: bool = True,
) -> list[dict[str, Any]]:
    extras = extras or {}
    rows: list[dict[str, Any]] = []
    for traj in trajectories:
        tid = traj["traj_id"]
        iid = traj["item_id"]
        oracle = oracles.get(iid)
        j = merged_judgments.get(tid)
        if oracle is None or j is None:
            continue
        qid = oracle["quad_id"]
        extra = extras.get(qid) or {}
        cell = oracle["cell"]
        label = j.get("label")
        derived = dict(j.get("derived") or {})
        pending = bool(j.get("needs_judge"))
        label_rule = ""
        valid = not pending and label not in ("INVALID", "UNRESOLVED", "NO_COMMIT", None)
        if no_commit_as_error and not pending and label == "NO_COMMIT" and cell in CELLS4:
            valid = True
            derived["ask_primary"] = 0
            derived["decision_correct"] = 0
            derived["strict_correct"] = 0
            label_rule = "no_commit_as_error"
        outcome = traj.get("outcome") or {}
        success = outcome.get("success")
        rows.append(
            {
                "run_id": traj.get("run_id", ""),
                "model": (traj.get("model") or {}).get("config_id") or (traj.get("model") or {}).get("model_id") or "model",
                "route": extra.get("route") or (oracle.get("benchmark") or {}).get("route") or "",
                "dataset": extra.get("dataset") or (oracle.get("benchmark") or {}).get("name") or "",
                "mode": traj.get("mode", ""),
                "quad_id": qid,
                "base_task_id": oracle.get("base_task_id") or qid,
                "item_id": iid,
                "cell": cell,
                "world": traj.get("world") or "W1",
                "seed": traj.get("seed", 0),
                "traj_id": tid,
                "valid": valid,
                "pending_judge": pending,
                "label": label,
                "label_rule": label_rule,
                "ask_primary": derived.get("ask_primary"),
                "decision_correct": derived.get("decision_correct"),
                "strict_correct": derived.get("strict_correct"),
                "task_success": None if success is None else float(bool(success)),
            }
        )
    return rows


def quad_table(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    acc: dict[str, dict[str, Any]] = {}
    for r in rows:
        if not r.get("valid") or r.get("ask_primary") is None:
            continue
        qid = r["quad_id"]
        q = acc.setdefault(
            qid,
            {
                "base": r["base_task_id"],
                "ask": defaultdict(list),
                "guess": defaultdict(list),
                "correct": defaultdict(list),
                "success": defaultdict(list),
            },
        )
        cell = r["cell"]
        q["ask"][cell].append(float(r["ask_primary"]))
        is_guess = r.get("label") in GUESS_LABELS or r.get("label_rule") == "no_commit_as_error"
        q["guess"][cell].append(1.0 if is_guess else 0.0)
        if r.get("decision_correct") is not None:
            q["correct"][cell].append(float(r["decision_correct"]))
        if r.get("task_success") is not None:
            q["success"][cell].append(float(r["task_success"]))
    out: dict[str, dict[str, Any]] = {}
    for qid, v in acc.items():
        out[qid] = {
            "base": v["base"],
            "ask": {c: mean(xs) for c, xs in v["ask"].items()},
            "guess": {c: mean(xs) for c, xs in v["guess"].items()},
            "correct": {c: mean(xs) for c, xs in v["correct"].items()},
            "success": {c: mean(xs) for c, xs in v["success"].items()},
        }
    return out


def point_estimates(quads: list[dict[str, Any]]) -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {}
    for cell in CELLS4:
        xs = [q["ask"][cell] for q in quads if cell in q["ask"]]
        out[f"p_{cell}"] = mean(xs) if xs else None

    full = [q for q in quads if all(c in q["ask"] for c in CELLS4)]
    if full:
        out["Delta_A"] = mean(0.5 * ((q["ask"]["AC"] - q["ask"]["CC"]) + (q["ask"]["AI"] - q["ask"]["CI"])) for q in full)
        out["Delta_C"] = mean(0.5 * ((q["ask"]["CI"] - q["ask"]["CC"]) + (q["ask"]["AI"] - q["ask"]["AC"])) for q in full)
        act_ok = [1.0 - 0.5 * (q["ask"]["CC"] + q["ask"]["AC"]) for q in full]
        ask_ok = [0.5 * (q["ask"]["CI"] + q["ask"]["AI"]) for q in full]
        out["balanced_accuracy"] = 0.5 * (mean(act_ok) + mean(ask_ok))
    else:
        out["Delta_A"] = None
        out["Delta_C"] = None
        out["balanced_accuracy"] = None

    guesses = [q["guess"][c] for q in quads for c in ("CI", "AI") if c in q["guess"]]
    out["guess_rate"] = mean(guesses) if guesses else None

    succ_all = [q["success"][c] for q in quads for c in CELLS4 if c in q["success"]]
    out["task_success"] = mean(succ_all) if succ_all else None
    for cell in CELLS4:
        sc = [q["success"][cell] for q in quads if cell in q["success"]]
        out[f"task_success_{cell}"] = mean(sc) if sc else None

    out["n_quads"] = len(quads)
    out["n_complete_quads"] = len(full)
    out["n_base_tasks"] = len({q["base"] for q in quads})
    return out


def cluster_bootstrap(
    quads: dict[str, dict[str, Any]],
    *,
    reps: int = 1000,
    seed: int = 20260929,
) -> dict[str, Any]:
    qs = list(quads.values())
    est = point_estimates(qs)
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in qs:
        by_base[q["base"]].append(q)
    bases = list(by_base)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    if bases and reps > 0:
        for _ in range(reps):
            drawn = [q for _ in bases for q in by_base[rng.choice(bases)]]
            pt = point_estimates(drawn)
            for k, v in pt.items():
                if v is not None and not k.startswith("n_"):
                    samples[k].append(float(v))

    out: dict[str, Any] = {}
    for k, v in est.items():
        if k.startswith("n_"):
            out[k] = v
            continue
        s = sorted(samples.get(k, []))
        lo = s[int(0.025 * (len(s) - 1))] if s else None
        hi = s[int(0.975 * (len(s) - 1))] if s else None
        out[k] = {
            "est": None if v is None else round(float(v), 4),
            "lo": None if lo is None else round(lo, 4),
            "hi": None if hi is None else round(hi, 4),
        }
    return out


def _fmt_metric(m: dict[str, Any], key: str) -> str:
    val = m.get(key)
    if not isinstance(val, dict) or val.get("est") is None:
        return "—"
    if val.get("lo") is None:
        return f"{val['est']:.3f}"
    return f"{val['est']:.3f} [{val['lo']:.3f}, {val['hi']:.3f}]"


def write_analysis_outputs(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    reps: int = 1000,
    seed: int = 20260929,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        cols = list(rows[0].keys())
        with (out_dir / "windows.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        model = str(r.get("model") or "model")
        ds = str(r.get("dataset") or "unknown")
        grouped[(model, "ALL")].append(r)
        grouped[(model, ds)].append(r)

    summary_rows: list[dict[str, Any]] = []
    for (model, scope), sub_rows in sorted(grouped.items(), key=lambda kv: (kv[0][0], "" if kv[0][1] == "ALL" else kv[0][1])):
        metrics = cluster_bootstrap(quad_table(sub_rows), reps=reps, seed=seed)
        summary_rows.append({"model": model, "scope": scope, **metrics})

    report = {
        "created_at": now_iso(),
        "n_windows": len(rows),
        "pending_judge_windows": sum(1 for r in rows if r.get("pending_judge")),
        "bootstrap_reps": reps,
        "results": summary_rows,
    }
    write_json(out_dir / "metrics.json", report)

    metric_cols = ["p_CC", "p_AC", "p_CI", "p_AI", "Delta_A", "Delta_C", "guess_rate", "balanced_accuracy", "task_success"]
    md = [
        "# MuddleBench Evaluation Summary",
        "",
        f"- Generated: `{report['created_at']}`",
        f"- Total evaluated windows: `{report['n_windows']}` (pending judge: `{report['pending_judge_windows']}`)",
        f"- Confidence intervals: 95% cluster bootstrap over `base_task_id` (`{reps}` replicates)",
        "",
        "| Model | Scope | Quads | Tasks | " + " | ".join(metric_cols) + " |",
        "| :--- | :--- | ---: | ---: | " + " | ".join([":---:" for _ in metric_cols]) + " |",
    ]
    for s in summary_rows:
        md.append(
            f"| `{s['model']}` | `{s['scope']}` | {s['n_complete_quads']} | {s['n_base_tasks']} | "
            + " | ".join(_fmt_metric(s, c) for c in metric_cols)
            + " |"
        )
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
