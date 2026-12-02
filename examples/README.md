# MuddleBench Sample Cases & CPU-Only Smoke Demo

- `run_demo.sh` & `mock_server.py`: End-to-end CPU-only smoke test with zero external API calls. Starts a local mock OpenAI-compatible server on `127.0.0.1`, runs `muddlebench validate` and `muddlebench eval` (`run` -> `judge` -> `analyze`) on `sample_items/`, and writes results under `outputs/demo/`:
  ```bash
  bash examples/run_demo.sh
  ```
- `sample_items/`: Two sanitized $2 \times 2$ benchmark quadruples (8 items across `CC`, `AC`, `CI`, `AI` from `hammerbench` and `when2call`) for quick inspection:
  ```bash
  muddlebench validate --data-dir examples/sample_items
  ```
- `sample_outputs/`: Synthetic illustrative outputs (`trajectories.jsonl`, `program_judgments.jsonl`, `judge_judgments.jsonl`, `merged_judgments.jsonl`, `windows.csv`, `metrics.json`, `report.md`) showing the exact output schema of `muddlebench`:
  ```bash
  muddlebench analyze --run-dir examples/sample_outputs --data-dir examples/sample_items --out-dir /tmp/muddlebench_demo
  ```
