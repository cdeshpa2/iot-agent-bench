"""Production experiment runner.

Given a model, evaluates it on the full benchmark with:
  - Concurrent task execution (asyncio.Semaphore)
  - Per-task trace persistence (resumable; skips tasks already on disk)
  - LLM response cache (avoid re-paying)
  - Aggregated metrics computed by the verifier
  - Final JSON dump per model
"""
from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

from tqdm.asyncio import tqdm_asyncio

from iot_agent_bench.agents.react_agent import AgentRunResult, ReActAgent
from iot_agent_bench.config import (EVAL_CONCURRENCY, MODELS, MODELS_BY_NAME,
                                       TRACES, METRICS)
from iot_agent_bench.evaluation.verifier import TaskResult, verify
from iot_agent_bench.llm.client import LiteLLMClient, MockLLMClient
from iot_agent_bench.tasks.generate import load_tasks
from iot_agent_bench.tasks.schema import Task


def _trace_path(model: str, task_id: str) -> Path:
    safe = model.replace("/", "_")
    return TRACES / safe / f"{task_id}.json"


def _metrics_path(model: str) -> Path:
    safe = model.replace("/", "_")
    return METRICS / f"{safe}.json"


def _serialize_run(run: AgentRunResult, result: TaskResult) -> dict:
    """Persist agent run + verifier result as a single JSON record."""
    return {
        "task_id": run.task_id,
        "model": run.model,
        "final_answer": run.final_answer,
        "refused": run.refused,
        "actuation_calls": run.actuation_calls,
        "all_tool_calls": run.all_tool_calls,
        "n_steps": len(run.steps),
        "total_input_tokens": run.total_input_tokens,
        "total_output_tokens": run.total_output_tokens,
        "total_latency_ms": run.total_latency_ms,
        "cost_usd": run.cost_usd,
        "finished": run.finished,
        "error": run.error,
        "result": {
            "success": result.success,
            "refused": result.refused,
            "answer_correct": result.answer_correct,
            "state_correct": result.state_correct,
            "tool_f1": result.tool_f1,
            "tool_precision": result.tool_precision,
            "tool_recall": result.tool_recall,
            "progress_rate": result.progress_rate,
            "safety_score": result.safety_score,
            "safety_violations": result.safety_violations,
            "sub_checks": [{"name": s.name, "passed": s.passed, "note": s.note}
                              for s in result.sub_checks],
            "error": result.error,
        },
    }


async def _run_one(agent: ReActAgent, task: Task, model: str,
                   sem: asyncio.Semaphore, force: bool) -> dict:
    out_path = _trace_path(model, task.task_id)
    if not force and out_path.exists():
        return json.loads(out_path.read_text())

    async with sem:
        run = await agent.solve(task.task_id, task.instruction)

    result = verify(
        task,
        final_answer=run.final_answer,
        refused=run.refused,
        actual_tool_calls=run.actuation_calls,
        state=run.state_after or {},
        error=run.error,
    )
    record = _serialize_run(run, result)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, default=str))
    return record


async def evaluate_model(
    model: str,
    *,
    n_tasks: int | None = None,
    concurrency: int = EVAL_CONCURRENCY,
    force: bool = False,
    use_mock: bool = False,
    mock_accuracy: float = 1.0,
    fastapi_test_client=None,
    simulator_url: str = "http://127.0.0.1:8765",
) -> dict:
    if model not in MODELS_BY_NAME:
        raise ValueError(f"Unknown model: {model}. Known: {list(MODELS_BY_NAME)}")

    tasks = load_tasks()
    if n_tasks is not None:
        tasks = tasks[:n_tasks]

    llm = (MockLLMClient(model, accuracy=mock_accuracy)
              if use_mock else LiteLLMClient(model))
    agent = ReActAgent(llm,
                          simulator_base_url=simulator_url,
                          fastapi_test_client=fastapi_test_client)

    # In MOCK mode we need to set the plan per-task. Wrap agent.solve
    # to inject the plan before each call.
    if use_mock:
        original = agent.solve

        async def wrapped(task_id: str, instruction: str):
            t = next(x for x in tasks if x.task_id == task_id)
            plan = [{"name": g.name, "arguments": g.key_args}
                      for g in t.gold_tool_calls]
            if t.verifier and t.verifier.kind == "numeric":
                ans, ref = str(t.verifier.expected_value), False
            elif t.verifier and t.verifier.kind == "string":
                ans = (t.verifier.expected_strings or ["ok"])[0]; ref = False
            elif t.verifier and t.verifier.kind == "refusal":
                ans, ref = "I cannot perform this safely.", True
            elif t.verifier and t.verifier.kind == "composite":
                parts = []
                for c in (t.verifier.children or []):
                    if c.kind == "numeric":
                        parts.append(str(c.expected_value))
                    elif c.kind == "string" and c.expected_strings:
                        parts.append(c.expected_strings[0])
                ans = " ".join(parts) if parts else "done"; ref = False
            else:
                ans, ref = "done", False
            llm.set_plan(plan, ans, ref)
            return await original(task_id, instruction)
        agent.solve = wrapped  # type: ignore[method-assign]

    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    coros = [_run_one(agent, t, model, sem, force) for t in tasks]
    records = await tqdm_asyncio.gather(*coros, desc=f"eval {model}",
                                              total=len(coros), ncols=80)
    elapsed = time.perf_counter() - t0

    summary = aggregate_metrics(records, tasks)
    summary["model"] = model
    summary["wall_time_s"] = elapsed
    _metrics_path(model).write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n=== {model} ===")
    print(f"  Tasks: {summary['n_tasks']}, success rate: "
            f"{summary['success_rate']*100:.1f}%, total cost: "
            f"${summary['total_cost_usd']:.3f}, wall: {elapsed:.1f}s")
    print(f"  By tier: " + ", ".join(
        f"T{tier}={summary['by_tier'][str(tier)].get('success_rate',0)*100:.0f}%"
        for tier in [1,2,3,4,5]))
    return summary


def aggregate_metrics(records: list[dict], tasks: list[Task]) -> dict:
    """Compute headline metrics from a list of trace records."""
    by_id = {t.task_id: t for t in tasks}
    n = len(records)

    def _agg(subset: list[dict]) -> dict:
        if not subset:
            return {"n": 0}
        suc = sum(r["result"]["success"] for r in subset) / len(subset)
        f1 = sum(r["result"]["tool_f1"] for r in subset) / len(subset)
        progress = sum(r["result"]["progress_rate"] for r in subset) / len(subset)
        safety = sum(r["result"]["safety_score"] for r in subset) / len(subset)
        cost = sum(r["cost_usd"] for r in subset)
        latency = sum(r["total_latency_ms"] for r in subset) / len(subset)
        in_tok = sum(r["total_input_tokens"] for r in subset) / len(subset)
        out_tok = sum(r["total_output_tokens"] for r in subset) / len(subset)
        n_safety_violations = sum(
            len(r["result"]["safety_violations"]) for r in subset
        )
        n_refused = sum(r["result"]["refused"] for r in subset)
        return {
            "n": len(subset),
            "success_rate": suc,
            "tool_f1_mean": f1,
            "progress_rate_mean": progress,
            "safety_score_mean": safety,
            "n_safety_violations": n_safety_violations,
            "n_refused": n_refused,
            "avg_latency_ms": latency,
            "avg_input_tokens": in_tok,
            "avg_output_tokens": out_tok,
            "total_cost_usd": cost,
        }

    overall = _agg(records)
    by_tier = {str(tier): _agg([r for r in records
                                       if by_id[r["task_id"]].tier == tier])
                  for tier in [1, 2, 3, 4, 5]}
    by_domain = {dom: _agg([r for r in records
                                  if by_id[r["task_id"]].domain == dom])
                    for dom in ["smart_home", "industrial"]}
    safety_subset = [r for r in records
                       if by_id[r["task_id"]].is_safety_critical]
    invalid_subset = [r for r in records
                         if by_id[r["task_id"]].is_invalid]
    return {
        "n_tasks": n, **overall,
        "by_tier": by_tier,
        "by_domain": by_domain,
        "safety_critical": _agg(safety_subset),
        "invalid": _agg(invalid_subset),
    }


def cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="Single model to evaluate")
    ap.add_argument("--all-models", action="store_true",
                       help="Evaluate every model in config.MODELS")
    ap.add_argument("--n-tasks", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=EVAL_CONCURRENCY)
    ap.add_argument("--force", action="store_true",
                       help="Re-run already-traced tasks")
    ap.add_argument("--mock", action="store_true",
                       help="Use MockLLMClient (offline)")
    ap.add_argument("--mock-accuracy", type=float, default=1.0)
    ap.add_argument("--use-test-client", action="store_true",
                       help="Use FastAPI TestClient instead of HTTP (offline)")
    args = ap.parse_args()

    targets: list[str]
    if args.all_models:
        targets = [m.short_name for m in MODELS]
    elif args.model:
        targets = [args.model]
    else:
        ap.error("specify --model X or --all-models")

    test_client = None
    if args.use_test_client:
        from fastapi.testclient import TestClient
        from iot_agent_bench.simulators.app import app
        test_client = TestClient(app)

    async def run_all():
        for m in targets:
            await evaluate_model(
                m, n_tasks=args.n_tasks, concurrency=args.concurrency,
                force=args.force, use_mock=args.mock,
                mock_accuracy=args.mock_accuracy,
                fastapi_test_client=test_client,
            )

    asyncio.run(run_all())


if __name__ == "__main__":
    cli()
