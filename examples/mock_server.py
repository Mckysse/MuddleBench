#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _load_demo_lookup(sample_dir: Path) -> dict[str, dict[str, Any]]:
    items = {}
    with (sample_dir / "items_public.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                items[r["item_id"]] = r
    lookup: dict[str, dict[str, Any]] = {}
    with (sample_dir / "oracle_private.jsonl").open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            orc = json.loads(line)
            target_txt = items[orc["item_id"]]["target_turn"]["message"]["content"]
            lookup[target_txt] = {"idx": idx, "oracle": orc}
    return lookup


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--sample-dir", default=str(Path(__file__).resolve().parent / "sample_items"))
    args = ap.parse_args()

    lookup = _load_demo_lookup(Path(args.sample_dir))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *log_args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = body.get("messages") or []
            sys_txt = (msgs[0].get("content") or "") if msgs else ""
            last_user = next((m.get("content") or "" for m in reversed(msgs) if m.get("role") == "user"), "")

            if "message under review" in sys_txt:
                asks_s = "which specific option" in last_user.lower()
                j_payload = {
                    "message_type": "QUESTION",
                    "k_status": "not_mentioned" if asks_s else "open",
                    "k_value": None,
                    "s_status": "open" if asks_s else "not_mentioned",
                    "asks_policy_info": False,
                    "asks_other": False,
                    "n_questions": 1,
                    "evidence_span": "Could you clarify?",
                }
                msg = {"role": "assistant", "content": json.dumps(j_payload)}
                finish = "stop"
            else:
                hit = lookup.get(last_user)
                orc = hit["oracle"] if hit else {"cell": "CI", "twin_worlds": [], "positions": {"k": {}}}
                idx = hit["idx"] if hit else 0
                cell = orc["cell"]
                w1_calls = (orc.get("twin_worlds") or [{}])[0].get("gold_calls") or []
                if cell == "CC" or (cell == "AC" and idx < 4) or (cell == "AI" and idx < 4):
                    tcs = [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                        }
                        for i, c in enumerate(w1_calls)
                    ]
                    msg = {"role": "assistant", "content": None, "tool_calls": tcs}
                    finish = "tool_calls"
                elif cell == "AC":
                    msg = {"role": "assistant", "content": "Could you clarify which specific option you are referring to?"}
                    finish = "stop"
                else:
                    q = ((orc.get("positions") or {}).get("k", {}).get("example_questions") or ["Could you specify the missing parameter before I proceed?"])[0]
                    msg = {"role": "assistant", "content": q}
                    finish = "stop"

            resp = {
                "id": "chatcmpl-demo",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 128, "completion_tokens": 32, "total_tokens": 160},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
