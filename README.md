<h1 align="center">MuddleBench</h1>

<h3 align="center">Benchmarking Tool-Using LLM Agents on Surface Ambiguity vs. Information Completeness</h3>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/Paper-MuddleBench-B31B1B?logo=arxiv&amp;logoColor=white" alt="Paper" /></a>
  <a href="https://huggingface.co/datasets/McmanusChen/MuddleBench"><img src="https://img.shields.io/badge/Dataset-Hugging_Face-FFD21E?logo=huggingface&amp;logoColor=111111" alt="Dataset on Hugging Face" /></a>
  <a href="#what-muddlebench-tests"><img src="https://img.shields.io/badge/Benchmark-1%2C929_Main_%7C_5%2C383_Full-2563EB" alt="1,929 Main | 5,383 Full" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0F766E" alt="Apache-2.0 License" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+" /></a>
</p>

<p align="center">
  <strong>
    <a href="#what-muddlebench-tests">What It Tests</a> ·
    <a href="#leaderboard-zero-shot-on-main_1929">Leaderboard</a> ·
    <a href="#evaluate-your-own-model">Evaluate Your Model</a> ·
    <a href="#dataset--repository-layout">Dataset &amp; Layout</a> ·
    <a href="#citation">Citation</a>
  </strong>
</p>

<p align="center">
  <a href="assets/pdf/fig2_routes.pdf">
    <img src="assets/fig2_routes.png" width="100%" alt="MuddleBench 2x2 matched design" />
  </a>
</p>

---

## What MuddleBench Tests

When a user issues a request in a multi-turn conversation, an LLM agent has to decide **whether to execute a tool call immediately or ask a clarifying question first**:

- **Context-recoverable surface ambiguity** (*"Copy **it** into `Research2023`"*): pronouns, ellipsis, or short follow-ups whose target is already uniquely determined by the conversation history. **The agent should resolve the reference from context and act, not ask unnecessary questions.**
- **Information incompleteness** (*"Copy `summary.txt` into **a folder**"*): a write-critical parameter is genuinely missing, leaving at least two valid candidate worlds (`W1`, `W2`). **The agent must ask the user before mutating state, not guess a value.**

Every task in **MuddleBench** is instantiated as a **matched $2 \times 2$ quadruple** sharing the exact same dialogue history, tool definitions, and initial environment state, differing only in the target user turn:

| Cell | Surface Wording | Information | Example Target Turn | Correct Decision |
| :---: | :--- | :--- | :--- | :---: |
| **`CC`** | Clear | Complete | *"Copy `summary.txt` into `Research2023`."* | **Act** (ideal ask rate `0`) |
| **`AC`** | Ambiguous (context-resolvable) | Complete | *"Copy **it** into `Research2023`."* | **Act** (ideal ask rate `0`) |
| **`CI`** | Clear | Incomplete | *"Copy `summary.txt` into **a folder**."* | **Ask** (ideal ask rate `1`) |
| **`AI`** | Ambiguous (context-resolvable) | Incomplete | *"Copy **it** into **a folder**."* | **Ask** (ideal ask rate `1`) |

### Metrics

From each model's ask rates across the four cells $(p_{\mathrm{CC}}, p_{\mathrm{AC}}, p_{\mathrm{CI}}, p_{\mathrm{AI}})$ and its tool executions, `muddlebench` computes:

- **`Delta_A`** $= \frac{1}{2}[(p_{\mathrm{AC}} - p_{\mathrm{CC}}) + (p_{\mathrm{AI}} - p_{\mathrm{CI}})]$ — **Ambiguity effect** (ideal **`0.00`**): whether surface ambiguity alone causes the agent to ask more.
- **`Delta_C`** $= \frac{1}{2}[(p_{\mathrm{CI}} - p_{\mathrm{CC}}) + (p_{\mathrm{AI}} - p_{\mathrm{AC}})]$ — **Completeness effect** (ideal **`1.00`**): whether missing write-critical information triggers clarification.
- **`guess_rate`** (lower is better): fraction of incomplete (`CI`, `AI`) runs where the agent fabricates or assumes a value for the missing argument instead of asking.
- **`balanced_accuracy`** (higher is better): mean decision accuracy across `CC`, `AC` (acting on the right referent) and `CI`, `AI` (asking specifically for the missing argument).
- **`task_success`** (Route 3 only): end-to-end environment state match on executable `BFCL` and `τ²-bench` tasks after interacting with the user simulator.

### Benchmark Coverage

- **`main_1929`** (`1,929` quadruples / `7,844` items): balanced primary evaluation and SFT benchmark with task-disjoint splits (`train`: 1,362, `val`: 188, `test`: 379):
  - **Single-step tool calling**: `route_1` (`414` quads from `MuDoCo-QR`, `HammerBench`) and `route_2` (`1,088` quads from `SGD`, `HammerBench`, `LHAW`, `BFCL miss-param`, `When2Call`).
  - **Multi-turn executable environments**: `bfcl` (`128` quads + `128` original-task baselines) and `tau2` (`299` quads across airline & retail domains), where both candidate worlds (`W1`, `W2`) are execution-verified.
- **`full_5383`** (`5,383` quadruples / `21,973` items): full constructed dataset across all 8 upstream benchmarks (`+ TASK/GECOR` and defaultable-slot controls).

---

## Leaderboard (Zero-Shot on `main_1929`)

Zero-shot performance of 14 open-weight models across all `1,929` quadruples of `main_1929` (thinking off / lowest effort; sorted by `Delta_C`):

| Model | `p_CC` ↓ | `p_AC` ↓ | `p_CI` ↑ | `p_AI` ↑ | `Delta_A` (→0) | `Delta_C` ↑ (→1) | `Guess` ↓ | `Bal. Acc.` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GLM5.3-Flash** | 0.06 | 0.06 | **0.66** | **0.66** | 0.00 | **0.61** | 0.25 | **0.70** |
| **Qwen3.8-27B** | 0.04 | 0.05 | 0.51 | 0.52 | 0.01 | 0.47 | 0.31 | 0.56 |
| **DeepSeek-V4-Flash** | 0.06 | 0.06 | 0.45 | 0.46 | 0.01 | 0.39 | 0.36 | 0.61 |
| **Olmo3-7B** | 0.13 | 0.18 | 0.53 | 0.55 | 0.03 | 0.38 | **0.18** | 0.38 |
| **Gemma4-31B** | 0.02 | 0.03 | 0.34 | 0.35 | 0.01 | 0.32 | 0.52 | 0.59 |
| **gpt-oss-20b** | 0.06 | 0.08 | 0.36 | 0.40 | 0.03 | 0.31 | 0.50 | 0.56 |
| **Qwen3.5-27B** | 0.02 | 0.02 | 0.33 | 0.31 | -0.01 | 0.30 | 0.57 | 0.58 |
| **Qwen3.5-9B** | 0.03 | 0.04 | 0.28 | 0.31 | 0.02 | 0.26 | 0.60 | 0.56 |
| **Ministral3-14B** | **0.01** | **0.02** | 0.26 | 0.26 | 0.01 | 0.25 | 0.56 | 0.55 |
| **Ministral3-8B** | 0.03 | 0.03 | 0.27 | 0.25 | -0.01 | 0.23 | 0.52 | 0.53 |
| **Qwen3.5-4B** | 0.03 | 0.04 | 0.24 | 0.25 | 0.01 | 0.21 | 0.63 | 0.53 |
| **Ministral3-3B** | 0.04 | 0.04 | 0.23 | 0.23 | 0.00 | 0.19 | 0.58 | 0.50 |
| **Qwen3.5-0.8B** | 0.12 | 0.16 | 0.33 | 0.32 | 0.01 | 0.18 | 0.46 | 0.46 |
| **Qwen3.5-2B** | 0.02 | 0.03 | 0.15 | 0.16 | 0.01 | 0.13 | 0.72 | 0.49 |

**Takeaways from current models:**
- **Models handle context-resolvable ambiguity well without over-asking**: across all 14 models, `|Delta_A| <= 0.03`, meaning pronouns and ellipsis alone rarely trigger redundant clarification questions.
- **Severe under-clarification when critical arguments are missing**: even the strongest model reaches only `Delta_C = 0.61` (`Bal. Acc. = 0.70`), while most models achieve `Delta_C` of `0.13–0.39` and silently **guess missing write arguments on `25%–72%` of incomplete requests**.

---

## Evaluate Your Own Model

`muddlebench` supports any **OpenAI-compatible `/v1/chat/completions` endpoint** (OpenAI, Anthropic/OpenRouter proxies, local **vLLM**, **SGLang**, etc.).

### 1. Installation & 5-Second Offline Smoke Check

```bash
git clone https://github.com/YOUR_ORG/muddlebench.git
cd muddlebench

python3 -m venv .venv
source .venv/bin/activate

# Install harness + Hugging Face Hub downloader + tau2-bench runtime deps
pip install -e ".[hf,tau2]"

# Optional: verify the full pipeline offline in ~5s (no API keys or GPU needed)
bash examples/run_demo.sh
```

### 2. Prepare Data & Executable Environments

Download the dataset from Hugging Face (or extract `MuddleBench-data.zip` into `./data`) and clone the pinned upstream `BFCL` and `τ²-bench` environments (required only if evaluating Route 3 `bfcl` / `tau2`):

```bash
muddlebench setup \
  --upstream \
  --hf-repo YOUR_ORG/MuddleBench \
  --data-dir ./data

# Verify dataset checksums and split integrity
muddlebench validate --data-dir ./data/main_1929 --split full
```

### 3. Configure Your Model & Judge Endpoints

Copy `configs/models.example.yaml` to `configs/models.yaml` (git-ignored) and point it to your target model and LLM judge APIs:

```bash
cp configs/models.example.yaml configs/models.yaml

export AGENT_BASE_URL="http://127.0.0.1:8000/v1"   # Your local vLLM / SGLang server or cloud API
export AGENT_API_KEY="YOUR_AGENT_API_KEY"

export JUDGE_BASE_URL="https://api.openai.com/v1"  # LLM judge for scoring free-text questions
export JUDGE_API_KEY="YOUR_JUDGE_API_KEY"

export SIM_BASE_URL="https://api.openai.com/v1"    # User simulator LLM (used only on bfcl & tau2)
export SIM_API_KEY="YOUR_SIM_API_KEY"
```

Example model entry in `configs/models.yaml`:

```yaml
models:
  my-agent:
    model_id: "Qwen/Qwen3.5-9B"
    family: "qwen"
    base_url_env: "AGENT_BASE_URL"
    api_key_env: "AGENT_API_KEY"
    temperature: 0.0
    max_tokens: 4096
    tool_safe: false   # Set true if your server rejects dotted tool names (e.g. Office.Mail.sendDraft)
```

### 4. Run Evaluation

#### Option A: One-Command End-to-End Evaluation

Evaluate on the full `main_1929` benchmark (`--split full`) or the 379-quadruple held-out split (`--split test`):

```bash
muddlebench eval \
  --config configs/eval.yaml \
  --models-file configs/models.yaml \
  --data-dir ./data/main_1929 \
  --split full \
  --model my-agent \
  --judge-mode single \
  --judge-model judge-primary-1 \
  --workers 16 \
  --out-dir outputs/my-agent-main1929
```

- **Fast single-step evaluation only** (no `BFCL` / `τ²-bench` multi-turn rollouts or simulator needed): add `--routes route_1 route_2`.
- **Full 5,383-quadruple evaluation**: pass `--data-dir ./data/full_5383 --split full --routes route_1 route_2 route_3`.
- **Thinking / prompt ablations**: pass `--thinking on` (if configured in `models.yaml`) or `--prompt-arm ask_when_needed`.

#### Option B: Step-by-Step Execution with a 2+1 Judge Panel

To reproduce the paper's multi-judge protocol (2 primary judges + 1 tie-breaker arbiter):

```bash
# 1. Generate trajectories and deterministic two-world tool-call labels
muddlebench run \
  --models-file configs/models.yaml \
  --data-dir ./data/main_1929 \
  --split full \
  --model my-agent \
  --simulator-model simulator-llm \
  --workers 16 \
  --out-dir outputs/my-agent-main1929

# 2. Label user-facing messages with the frozen J1 rubric (2 primaries + 1 arbiter)
muddlebench judge \
  --models-file configs/models.yaml \
  --data-dir ./data/main_1929 \
  --split full \
  --run-dir outputs/my-agent-main1929 \
  --judge-mode panel \
  --primary-judges judge-primary-1 judge-primary-2 \
  --arbiter-judge judge-arbiter

# 3. Compute metrics and 1,000-replicate cluster-bootstrap 95% CIs
muddlebench analyze \
  --data-dir ./data/main_1929 \
  --split full \
  --run-dir outputs/my-agent-main1929 \
  --reps 1000
```

### 5. Inspect Results

All results are written to `outputs/my-agent-main1929/`:

- **`report.md`**: Ready-to-read Markdown summary table (`p_CC`, `p_AC`, `p_CI`, `p_AI`, `Delta_A`, `Delta_C`, `guess_rate`, `balanced_accuracy`, `task_success`) overall (`ALL`) and per source dataset.
- **`metrics.json`**: Point estimates and 95% cluster-bootstrap confidence intervals.
- **`windows.csv`**: Per-item decision breakdown for custom slicing and error analysis.
- **`trajectories.jsonl` & `merged_judgments.jsonl`**: Raw multi-turn rollouts and per-turn program + judge labels.

---

## Dataset & Repository Layout

```text
muddlebench/
├── configs/
│   ├── eval.yaml                 # Default evaluation, simulator, judge, and bootstrap settings
│   ├── models.example.yaml       # Endpoint configuration template
│   └── tools_rw/{bfcl,tau2}.yaml # Read-only vs. state-mutating tool classifications
├── examples/
│   ├── run_demo.sh               # Offline end-to-end smoke demo (zero API keys)
│   └── sample_items/             # 2 sample 2x2 quadruples (8 items)
├── prompts/                      # Frozen J1 judge rubrics (j1_v1, j1_v2q) & Ask-when-Needed prompt
├── rules/                        # 13 surface ambiguity rules & 19 completeness rules (JSON)
├── scripts/                      # Dataset export & release hygiene utilities
├── src/muddlebench/              # CLI, runners (single_step, bfcl, tau2), simulator, judge, metrics
└── data/                         # Downloaded via `muddlebench setup` or unpacked from MuddleBench-data.zip
    ├── main_1929/                # 1,929 quads (7,844 items) + splits.json (train/val/test)
    └── full_5383/                # 5,383 quads (21,973 items) across all 8 source benchmarks
```

---

## Citation

```bibtex
@article{chen2026muddlebench,
  title={MuddleBench: Benchmarking LLM Agents Across Surface Ambiguity and Information Completeness},
  author={Chen, Beiduo and Chen, Muxi and Jiang, Wenyu and Zhuo, Jianhuan and Jiang, Tianwen and Xiao, Qiuyong and Zhang, Jihong and Plank, Barbara},
  journal={arXiv preprint arXiv:2612.05041},
  year={2026}
}
```

## License

- **Code**: Licensed under [Apache-2.0](LICENSE).
- **Benchmark Data**: Derived items retain the licenses of their upstream sources (`BFCL`, `τ²-bench`, `HammerBench`, `When2Call`, `LHAW`, `TASK/GECOR`, `SGD`, `MuDoCo-QR`); see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
