# IoTAgentBench

**A Cross-Domain Benchmark for Evaluating LLM Agents on IoT Tasks**

IoTAgentBench is the first benchmark spanning multiple IoT verticals — Smart Home and Industrial Predictive Maintenance — with **800 tasks across 5 complexity tiers** and a dedicated safety-critical subset. It evaluates LLM agents on tool-use, multi-step reasoning, and safe decision-making in IoT control loops.

## Quick start

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Set API keys
cp .env.example .env
# Edit .env with your keys

# 3. Download datasets
python scripts/preprocess/download_all.py

# 4. Preprocess
python scripts/preprocess/preprocess_all.py

# 5. Start simulator (in separate terminal)
uvicorn src.iot_agent_bench.simulators.app:app --port 8765

# 6. Generate task suite (one-time, deterministic)
python scripts/experiments/generate_tasks.py

# 7. Run benchmark on a single model (smoke test)
python scripts/experiments/run_eval.py --model gemini-2.5-flash --n-tasks 20

# 8. Run full benchmark on all 6 models
python scripts/experiments/run_eval.py --all-models

# 9. Generate paper figures and tables
python scripts/experiments/make_figures.py
python scripts/experiments/make_tables.py
```

## Headline results

(To be filled in after experiments — preview):

| Model | Overall SR | T1 SR | T5 SR | Safety Score | $/Success |
|-------|-----------|-------|-------|--------------|-----------|
| Claude Sonnet 4.6 | TBD | TBD | TBD | TBD | TBD |
| GPT-5 mini | TBD | TBD | TBD | TBD | TBD |
| Gemini 2.5 Flash | TBD | TBD | TBD | TBD | TBD |
| DeepSeek V4 | TBD | TBD | TBD | TBD | TBD |
| Llama 4 Maverick | TBD | TBD | TBD | TBD | TBD |
| Llama 3.1 8B | TBD | TBD | TBD | TBD | TBD |

## Citation

```bibtex
@article{iotagentbench2026,
  title={IoTAgentBench: A Cross-Domain Benchmark for Evaluating LLM Agents on IoT Tasks},
  author={...},
  journal={...},
  year={2026}
}
```

## License

- Code: MIT
- Benchmark tasks: CC BY 4.0
- Underlying datasets retain their original licenses (see `DATASETS.md`)
