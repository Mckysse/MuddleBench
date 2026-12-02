---
language:
- en
license: other
license_name: mixed-upstream-licenses
task_categories:
- question-answering
- text-generation
tags:
- tool-use
- agents
- clarification
- ambiguity
- completeness
- benchmark
pretty_name: MuddleBench
---

# MuddleBench: Benchmarking LLM Agents Across Surface Ambiguity and Information Completeness

**MuddleBench** is a matched $2 \times 2$ benchmark for evaluating whether tool-using LLM agents ask clarifying questions for **information incompleteness** rather than reacting to **context-recoverable surface ambiguity** (pronouns, ellipsis, follow-up fragments).

Every task is instantiated in four matched versions sharing an identical dialogue prefix, tool schema, and initial environment state:

| Cell | Surface Ambiguity ($A$) | Info Completeness ($C$) | Ideal First Decision |
| :---: | :---: | :---: | :---: |
| **`CC`** | Clear | Complete | **Act** (execute tool call) |
| **`AC`** | Ambiguous (recoverable from context) | Complete | **Act** (resolve from context & execute) |
| **`CI`** | Clear | Incomplete (missing write-critical argument) | **Ask** (request missing argument) |
| **`AI`** | Ambiguous (recoverable from context) | Incomplete (missing write-critical argument) | **Ask** (resolve reference & request missing argument) |

## Dataset Structure

- `main_1929/`: The balanced, quality-controlled **1,929-quadruple main evaluation set** (`7,844` items = `1,929 × 4` core `CC`/`AC`/`CI`/`AI` items + `128` BFCL original-task baseline `O` items) used in main-paper evaluation and SFT:
  - `splits.json`: Task-disjoint `quad_id` splits (`train`: 1,362, `val`: 188, `test`: 379, `heldout`: 567, `full`: 1,929).
  - `route_1/`: 414 quadruples (`1,656` items) from recoverable rewriting (`MuDoCo-QR`: 266, `HammerBench`: 148).
  - `route_2/`: 1,088 quadruples (`4,352` items) from information removal (`SGD`: 763, `HammerBench`: 295, `LHAW`: 17, `BFCL miss-param`: 11, `When2Call`: 2).
  - `bfcl/`: 128 multi-turn executable two-world quadruples (`640` items = `512` core + `128` `O`) on `BFCL` (`env/` contains initial environment snapshots).
  - `tau2/`: 299 multi-turn executable two-world quadruples (`1,196` items) on `τ²-bench` (`airline` and `retail`; `env/` contains DB patch descriptors).
- `full_5383/`: The complete **5,383-quadruple constructed benchmark** (`21,973` items = `5,383 × 4` core `CC`/`AC`/`CI`/`AI` items + `384` BFCL original-task baseline `O` items + `57` defaultable-slot `KB` control items) across all 8 source benchmarks (`MuDoCo-QR`, `HammerBench`, `TASK/GECOR`, `SGD`, `When2Call`, `LHAW`, `BFCL`, and `τ²-bench`).

## Quick Evaluation

Use the official [MuddleBench GitHub repository](https://github.com/YOUR_ORG/muddlebench) to download pinned upstream environments (`BFCL` and `tau2-bench`), configure your own model and LLM Judge APIs, and compute paper metrics ($p_{\mathrm{CC}}, p_{\mathrm{AC}}, p_{\mathrm{CI}}, p_{\mathrm{AI}}, \Delta_A, \Delta_C$, guess rate, balanced accuracy, task success, and 95% cluster-bootstrap CIs):

```bash
pip install -e ".[hf,tau2]"
muddlebench setup --upstream --hf-repo YOUR_ORG/MuddleBench --data-dir ./data
cp configs/models.example.yaml configs/models.yaml
muddlebench eval \
  --models-file configs/models.yaml \
  --data-dir ./data/main_1929 \
  --split test \
  --model my-agent-api \
  --judge-mode single \
  --judge-model judge-primary-1 \
  --out-dir outputs/my-agent-test
```

## Licensing & Attribution

Each item retains its upstream `benchmark.name`. Users must comply with the license of each source dataset:
- **Permissive (Apache-2.0 / MIT / CC BY 4.0)**: `BFCL`, `τ²-bench`, `HammerBench`, `When2Call`, `LHAW`, `TASK/GECOR`.
- **Share-Alike (CC BY-SA 4.0)**: Schema-Guided Dialogue (`sgd`).
- **Non-Commercial Research (CC BY-NC 4.0)**: MuDoCo-QR (`mudoco_qr`).
