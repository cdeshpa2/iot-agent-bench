#!/usr/bin/env bash
# End-to-end reproducibility: regenerate data, tasks, run mock evals, build figures, compile paper.
#
# Usage:
#   bash scripts/reproduce_all.sh         # mock evaluation (no API keys needed)
#   bash scripts/reproduce_all.sh real    # real LLM evaluation (requires .env)
set -euo pipefail

cd "$(dirname "$0")/.."

MODE="${1:-mock}"

echo "=== [1/5] Generating synthetic datasets ==="
PYTHONPATH=src python -c "
from iot_agent_bench.simulators.synthetic import (
    make_synthetic_smart_home_dataset, make_synthetic_industrial_dataset)
from iot_agent_bench.config import DATA_PROCESSED
make_synthetic_smart_home_dataset(DATA_PROCESSED / 'smart_home' / 'events.parquet')
make_synthetic_industrial_dataset(DATA_PROCESSED / 'industrial' / 'turbofan.parquet')
print('  synthetic data ready')
"

echo "=== [2/5] Generating 800 tasks ==="
PYTHONPATH=src python -m iot_agent_bench.tasks.generate

echo "=== [3/5] Verifying ground truth (perfect-agent oracle) ==="
PYTHONPATH=src python scripts/experiments/verify_gold.py | tail -10

echo "=== [4/5] Running evaluations (mode=$MODE) ==="
if [ "$MODE" = "mock" ]; then
  PYTHONPATH=src python scripts/experiments/run_eval.py --model Claude-Sonnet-4.6 --mock --mock-accuracy 0.95 --use-test-client
  PYTHONPATH=src python scripts/experiments/run_eval.py --model GPT-5-mini       --mock --mock-accuracy 0.88 --use-test-client
  PYTHONPATH=src python scripts/experiments/run_eval.py --model Gemini-2.5-Flash --mock --mock-accuracy 0.85 --use-test-client
  PYTHONPATH=src python scripts/experiments/run_eval.py --model DeepSeek-V4      --mock --mock-accuracy 0.78 --use-test-client
  PYTHONPATH=src python scripts/experiments/run_eval.py --model Llama-4-Maverick --mock --mock-accuracy 0.72 --use-test-client
  PYTHONPATH=src python scripts/experiments/run_eval.py --model Llama-3.1-8B     --mock --mock-accuracy 0.55 --use-test-client
else
  echo "  Real-mode evaluation. Make sure your .env has API keys."
  uvicorn iot_agent_bench.simulators.app:app --host 127.0.0.1 --port 8765 &
  SERVER_PID=$!
  sleep 3
  trap "kill $SERVER_PID" EXIT
  PYTHONPATH=src python scripts/experiments/run_eval.py --all-models
fi

echo "=== [5/5] Building figures and paper ==="
PYTHONPATH=src python -m iot_agent_bench.visualization.figures
( cd paper && pdflatex -interaction=nonstopmode paper.tex >/dev/null \
                && bibtex paper >/dev/null \
                && pdflatex -interaction=nonstopmode paper.tex >/dev/null \
                && pdflatex -interaction=nonstopmode paper.tex >/dev/null )
echo "Paper at: paper/paper.pdf"
echo "Figures at: paper/figures/"
echo "Metrics at: results/metrics/"
echo "Done."
