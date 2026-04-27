"""Run all 6 models with mock LLM at varied accuracies."""
import asyncio
import importlib.util

from fastapi.testclient import TestClient

from iot_agent_bench.simulators.app import app

spec = importlib.util.spec_from_file_location(
    "run_eval", "scripts/experiments/run_eval.py")
re_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(re_mod)


MOCK_ACCURACIES = {
    "Claude-Sonnet-4.6": 0.95,
    "GPT-5-mini":         0.88,
    "Gemini-2.5-Flash":   0.85,
    "DeepSeek-V4":        0.78,
    "Llama-4-Maverick":   0.72,
    "Llama-3.1-8B":       0.55,
}


async def main() -> None:
    tc = TestClient(app)
    for model, acc in MOCK_ACCURACIES.items():
        await re_mod.evaluate_model(
            model, use_mock=True, mock_accuracy=acc,
            fastapi_test_client=tc, force=True, concurrency=8,
        )


if __name__ == "__main__":
    asyncio.run(main())
