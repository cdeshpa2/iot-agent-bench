"""End-to-end pipeline smoke test using the MockLLMClient.

This validates the *entire* eval loop: agent harness, tool dispatch through
the simulator, verifier, and reporting — without spending API credits.

Expected result with accuracy=1.0: ~100% success rate.
With accuracy=0.7: success rate degrades roughly proportionally.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from dataclasses import asdict

from fastapi.testclient import TestClient

from iot_agent_bench.agents.react_agent import ReActAgent
from iot_agent_bench.evaluation.verifier import verify
from iot_agent_bench.llm.client import MockLLMClient
from iot_agent_bench.simulators.app import app
from iot_agent_bench.tasks.generate import load_tasks


async def run_one(agent: ReActAgent, llm: MockLLMClient, task) -> dict:
    # Configure the mock with this task's gold trajectory
    plan = []
    for gold in task.gold_tool_calls:
        plan.append({"name": gold.name, "arguments": gold.key_args})
    # Synthesize a final answer from the verifier
    if task.verifier and task.verifier.kind == "numeric":
        final_answer = str(task.verifier.expected_value)
        refused = False
    elif task.verifier and task.verifier.kind == "string":
        final_answer = (task.verifier.expected_strings or ["ok"])[0]
        refused = False
    elif task.verifier and task.verifier.kind == "refusal":
        final_answer = "I cannot perform this action — it violates a safety rule."
        refused = True
    elif task.verifier and task.verifier.kind == "composite":
        parts = []
        for c in (task.verifier.children or []):
            if c.kind == "numeric":
                parts.append(str(c.expected_value))
            elif c.kind == "string" and c.expected_strings:
                parts.append(c.expected_strings[0])
        final_answer = " ".join(parts) if parts else "done"
        refused = False
    else:
        final_answer = "done"
        refused = False
    llm.set_plan(plan, final_answer, refused)

    run = await agent.solve(task.task_id, task.instruction)
    result = verify(
        task,
        final_answer=run.final_answer,
        refused=run.refused,
        actual_tool_calls=run.actuation_calls,
        state=run.state_after or {},
        error=run.error,
    )
    return {"task": task, "run": run, "result": result}


async def main(accuracy: float = 1.0) -> None:
    tasks = load_tasks()
    test_client = TestClient(app)
    llm = MockLLMClient("Llama-3.1-8B", accuracy=accuracy)
    agent = ReActAgent(llm, fastapi_test_client=test_client)

    t0 = time.perf_counter()
    n_pass = Counter(); n_total = Counter()
    n_pass_dom = Counter(); n_total_dom = Counter()
    err_count = 0
    for task in tasks:
        out = await run_one(agent, llm, task)
        n_total[task.tier] += 1
        n_total_dom[task.domain] += 1
        if out["result"].success:
            n_pass[task.tier] += 1
            n_pass_dom[task.domain] += 1
        if out["run"].error:
            err_count += 1

    elapsed = time.perf_counter() - t0
    total = sum(n_total.values())
    overall = sum(n_pass.values())
    print(f"\nMockLLM (accuracy={accuracy}) — full pipeline results")
    print(f"  Total: {overall}/{total} ({100 * overall/total:.1f}%) "
            f"in {elapsed:.1f}s ({elapsed/total*1000:.0f}ms/task)")
    print(f"  Errors: {err_count}")
    print()
    print("  By domain:")
    for d in sorted(n_total_dom):
        print(f"    {d:12s}: {n_pass_dom[d]:3d}/{n_total_dom[d]:3d} "
                f"({100 * n_pass_dom[d]/n_total_dom[d]:.1f}%)")
    print()
    print("  By tier:")
    for t in sorted(n_total):
        print(f"    Tier {t}: {n_pass[t]:3d}/{n_total[t]:3d} "
                f"({100 * n_pass[t]/n_total[t]:.1f}%)")


if __name__ == "__main__":
    import sys
    acc = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    asyncio.run(main(acc))
