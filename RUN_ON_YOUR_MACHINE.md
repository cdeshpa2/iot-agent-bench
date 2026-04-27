# Run IoTAgentBench on your machine

This document is the only thing you need to read. Follow it top to bottom.

---

## 0. What you're about to do

Run all 6 LLMs against the 800-task benchmark, generate publication-quality figures, and compile the paper PDF — on your local machine, in about 30–60 minutes, for an estimated $30–60 in API spend.

---

## 1. Prerequisites

You need:

- **Python 3.10 or newer** (`python3 --version` to check).
- **pip** (`pip --version`).
- **A LaTeX distribution** if you want the paper to compile (TeX Live on Linux/Mac, MikTeX on Windows). If you don't have LaTeX, the experiments and figures still work — just the final `paper.pdf` step will be skipped.
- **About 100 MB of free disk** (mostly for cached LLM responses).
- **API keys for 6 providers** (Anthropic, OpenAI, Google, DeepSeek, Together, Groq).

---

## 2. Setup (5 minutes)

```bash
# 1. Unpack the tarball
tar -xzf iot-agent-bench.tar.gz
cd iot-agent-bench

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Linux / Mac
# .venv\Scripts\activate            # Windows PowerShell

# 3. Install the package and dependencies
pip install -e ".[dev]"

# 4. Create a .env file with your API keys
cp .env.example .env
# Edit .env and replace each placeholder with your real key.
# DO NOT commit .env to git. The .gitignore already covers it.
```

The `.env` file should look like:

```
ANTHROPIC_API_KEY=sk-ant-...your-real-key...
OPENAI_API_KEY=sk-...your-real-key...
GOOGLE_API_KEY=AIza...your-real-key...
DEEPSEEK_API_KEY=sk-...your-real-key...
TOGETHER_API_KEY=tgp_v1_...your-real-key...
GROQ_API_KEY=gsk_...your-real-key...
```

---

## 3. Sanity check (2 minutes, free)

Make sure the project is intact and the offline pipeline works before spending any money:

```bash
# Generate synthetic data (fallback when real datasets aren't downloaded)
python -c "from iot_agent_bench.simulators.synthetic import (
    make_synthetic_smart_home_dataset, make_synthetic_industrial_dataset)
from iot_agent_bench.config import DATA_PROCESSED
make_synthetic_smart_home_dataset(DATA_PROCESSED / 'smart_home' / 'events.parquet')
make_synthetic_industrial_dataset(DATA_PROCESSED / 'industrial' / 'turbofan.parquet')
print('OK')"

# Generate the 800 tasks
python -m iot_agent_bench.tasks.generate

# Verify ground truth (should print '800/800 pass')
python scripts/experiments/verify_gold.py | tail -5

# Run the offline mock pipeline (no API calls; should print '800/800, 100%')
python scripts/experiments/test_pipeline_mock.py 1.0
```

If any of those fail, **stop and tell me what the error was**. Don't proceed.

---

## 4. Start the simulator (one terminal, leave running)

The agents talk to a FastAPI simulator. Open a new terminal and run:

```bash
cd iot-agent-bench
source .venv/bin/activate
uvicorn iot_agent_bench.simulators.app:app --host 127.0.0.1 --port 8765
```

Leave this terminal open. Test it from another terminal: `curl http://127.0.0.1:8765/health` should return `{"status":"ok",...}`.

---

## 5. Run real evaluations (~30-60 min, $30-60)

Run each model in turn so you can watch costs accumulate. Open a new terminal (the simulator stays running in its own terminal):

```bash
cd iot-agent-bench
source .venv/bin/activate

# Cheapest first — finishes in ~5 min, costs <$1, smoke-tests the API connection
python scripts/experiments/run_eval.py --model Llama-3.1-8B --concurrency 4

# Next cheapest tier
python scripts/experiments/run_eval.py --model DeepSeek-V4       --concurrency 4
python scripts/experiments/run_eval.py --model Llama-4-Maverick  --concurrency 4
python scripts/experiments/run_eval.py --model Gemini-2.5-Flash  --concurrency 4
python scripts/experiments/run_eval.py --model GPT-5-mini        --concurrency 4

# Most expensive last
python scripts/experiments/run_eval.py --model Claude-Sonnet-4.6 --concurrency 4
```

Each command prints a summary at the end like:
```
=== Llama-3.1-8B ===
  Tasks: 800, success rate: 23.4%, total cost: $0.18, wall: 312s
  By tier: T1=42%, T2=18%, T3=23%, T4=11%, T5=29%
```

**If something breaks midway** (rate-limit, network, etc.) just re-run the same command. The runner skips already-traced tasks.

**To shrink the cost further:** add `--n-tasks 200` to any command to evaluate on a 200-task sample (uniformly distributed across tiers and domains thanks to the file ordering). Useful for the most expensive model.

---

## 6. Generate figures and compile paper

Once all 6 models have finished:

```bash
# Regenerate all 7 figures + the LaTeX results table from real numbers
python -m iot_agent_bench.visualization.figures

# Compile the paper (skip if no LaTeX installed)
cd paper
pdflatex -interaction=nonstopmode paper.tex
bibtex paper
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
cd ..
```

Open `paper/paper.pdf` to see the result.

---

## 7. Send me back the results

After the runs finish, **don't paste API keys, traces, or cache into the chat**. Send me **only**:

```
results/metrics/Claude-Sonnet-4.6.json
results/metrics/GPT-5-mini.json
results/metrics/Gemini-2.5-Flash.json
results/metrics/DeepSeek-V4.json
results/metrics/Llama-4-Maverick.json
results/metrics/Llama-3.1-8B.json
```

These are small JSON files (~5KB each). Copy-paste their contents into the next message and I'll regenerate figures, update the paper narrative with real findings, and harden the discussion section for submission.

If anything looks weird in the summary printouts (e.g. a model getting 0%, suspicious cost numbers), paste the offending summary too.

---

## Troubleshooting

**"Module not found: iot_agent_bench"** — the package didn't install. Run `pip install -e .` from the repo root.

**"Connection refused on port 8765"** — the simulator isn't running. Check the simulator terminal.

**"401 / 403 / unauthorized"** — wrong API key. Check `.env`.

**"429 / rate limit"** — drop concurrency: `--concurrency 2`. Re-run the same command; it resumes.

**"Authentication error: x-api-key header is missing" (Anthropic)** — the key in `.env` may have a stray newline. Make sure it's all on one line.

**Llama-4-Maverick fails on Together** — the model id might have changed. Check Together AI's model list and update `litellm_id` in `src/iot_agent_bench/config.py`. Same goes for any other model whose ID drifts.

**A run completes with 0% success on every tier** — the model probably refused the system prompt or the tool schemas didn't translate. Open one trace file under `results/traces/<model>/` and look at `final_answer` and `actuation_calls`. Send me a sample trace.

---

## What's where

```
iot-agent-bench/
├── README.md                         # Project overview
├── RUN_ON_YOUR_MACHINE.md           # This file
├── pyproject.toml                    # Dependencies
├── .env.example                      # Template for API keys
├── src/iot_agent_bench/              # All Python source
├── scripts/                          # Runnable scripts
│   └── experiments/
│       ├── verify_gold.py            # Ground-truth oracle test
│       ├── test_pipeline_mock.py     # Offline mock pipeline
│       └── run_eval.py               # Production evaluation runner
├── data/
│   ├── processed/                    # Synthetic + cleaned datasets
│   └── tasks/tasks.jsonl             # 800 benchmark tasks
├── paper/
│   ├── paper.tex                     # LaTeX source
│   ├── references.bib                # Bibliography
│   ├── figures/                      # 7 figures (regenerated each run)
│   └── tables/main_results.tex       # Results table
└── results/
    ├── traces/<model>/<task>.json    # Per-task agent trace
    └── metrics/<model>.json          # Aggregated metrics per model
```
