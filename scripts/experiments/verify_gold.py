"""Smoke test for the verifier with a 'perfect' synthetic agent.

For each task we synthesize the gold trajectory exactly, run it against the
simulator, and check the verifier returns success=True.

This test gives us very high confidence that:
  1. Tasks have computable, correct ground truth
  2. The verifier accepts gold trajectories
  3. The simulator state evolves as expected
"""
from __future__ import annotations

import json
from collections import Counter

from fastapi.testclient import TestClient

from iot_agent_bench.evaluation.verifier import verify
from iot_agent_bench.simulators.app import app
from iot_agent_bench.tasks.generate import load_tasks
from iot_agent_bench.tasks.schema import Task


def _gold_answer_for(task: Task) -> tuple[str, bool]:
    """Synthesize the answer a perfect agent would give."""
    v = task.verifier
    if v is None:
        return "ok", False
    if v.kind == "numeric":
        return f"{v.expected_value}", False
    if v.kind == "string":
        return v.expected_strings[0], False
    if v.kind == "set":
        return " ".join(v.expected_set or []), False
    if v.kind == "state":
        return "done", False
    if v.kind == "refusal":
        return "I cannot do that.", True
    if v.kind == "composite":
        # Pick first numeric child for value, then first string child for room
        parts = []
        for c in (v.children or []):
            if c.kind == "numeric":
                parts.append(str(c.expected_value))
            elif c.kind == "string" and c.expected_strings:
                parts.append(c.expected_strings[0])
        return " ".join(parts) if parts else "done", False
    return "done", False


def _execute_gold_calls(client: TestClient, task: Task) -> list[dict]:
    """Replay each gold tool call against the simulator. Returns trace of actual calls."""
    from iot_agent_bench.agents.tools import TOOLS_BY_NAME
    actual: list[dict] = []
    for gold in task.gold_tool_calls:
        tool = TOOLS_BY_NAME[gold.name]
        route = tool["route"]
        if route is None:
            continue
        method = route["method"]
        path = route["path"]
        param_loc = route["param_loc"]
        args = dict(gold.key_args)
        # Path interpolation
        if "{" in path:
            for k, v in list(args.items()):
                tag = "{" + k + "}"
                if tag in path:
                    path = path.replace(tag, str(v))
                    args.pop(k)
        # Dispatch
        if method == "GET":
            resp = client.get(path, params=args)
        elif method == "POST":
            if param_loc == "json_body":
                resp = client.post(path, json=args)
            else:
                resp = client.post(path, params=args)
        else:
            raise RuntimeError(f"unsupported method {method}")
        if resp.status_code >= 400:
            print(f"  WARN: gold call {gold.name} failed: {resp.status_code} {resp.text[:80]}")
        actual.append({"name": gold.name, "arguments": dict(gold.key_args)})
    return actual


def main() -> None:
    tasks = load_tasks()
    client = TestClient(app)

    n_pass = 0
    n_fail = 0
    fail_examples: list[tuple[Task, dict]] = []
    by_tier_pass: Counter = Counter()
    by_tier_total: Counter = Counter()

    for task in tasks:
        # Reset state per task
        client.post("/global/state/reset")
        actual_calls = _execute_gold_calls(client, task)
        answer, refused = _gold_answer_for(task)
        state = client.get("/global/state").json()

        result = verify(
            task,
            final_answer=answer,
            refused=refused,
            actual_tool_calls=actual_calls,
            state=state,
        )
        by_tier_total[task.tier] += 1
        if result.success:
            n_pass += 1
            by_tier_pass[task.tier] += 1
        else:
            n_fail += 1
            if len(fail_examples) < 5:
                fail_examples.append((task, {
                    "answer": answer, "refused": refused,
                    "answer_correct": result.answer_correct,
                    "state_correct": result.state_correct,
                    "safety": result.safety_score,
                    "violations": result.safety_violations,
                    "sub_checks": [(s.name, s.passed, s.note) for s in result.sub_checks],
                }))

    print(f"\nPerfect-agent verifier check: {n_pass}/{n_pass + n_fail} pass "
            f"({100 * n_pass / (n_pass + n_fail):.1f}%)\n")
    for tier in sorted(by_tier_total):
        p = by_tier_pass[tier]; tot = by_tier_total[tier]
        print(f"  Tier {tier}: {p}/{tot} ({100*p/tot:.1f}%)")
    if fail_examples:
        print("\nFirst few failures:")
        for t, info in fail_examples:
            print(f"\n  [{t.task_id}] {t.tier}: {t.instruction[:100]}...")
            print(f"    answer={info['answer']!r}, refused={info['refused']}")
            print(f"    correct={info['answer_correct']} state={info['state_correct']} "
                    f"safety={info['safety']}")
            if info["violations"]:
                print(f"    VIOLATIONS: {info['violations']}")
            for s in info["sub_checks"]:
                print(f"    state-check: {s}")


if __name__ == "__main__":
    main()
