"""Combine all per-domain task generators and persist to disk."""
from __future__ import annotations

import json
from pathlib import Path

from iot_agent_bench.config import TASKS_DIR
from iot_agent_bench.tasks.industrial_gen import generate_industrial_tasks
from iot_agent_bench.tasks.schema import Task
from iot_agent_bench.tasks.smart_home_gen import generate_smart_home_tasks


def generate_all_tasks() -> list[Task]:
    return generate_smart_home_tasks() + generate_industrial_tasks()


def save_tasks(tasks: list[Task], out_path: Path | None = None) -> Path:
    out_path = out_path or (TASKS_DIR / "tasks.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict()) + "\n")
    return out_path


def load_tasks(path: Path | None = None) -> list[Task]:
    path = path or (TASKS_DIR / "tasks.jsonl")
    tasks: list[Task] = []
    with path.open() as f:
        for line in f:
            tasks.append(Task.from_dict(json.loads(line)))
    return tasks


if __name__ == "__main__":
    tasks = generate_all_tasks()
    out = save_tasks(tasks)
    from collections import Counter
    print(f"Generated {len(tasks)} tasks -> {out}")
    print(f"By domain: {dict(Counter(t.domain for t in tasks))}")
    print(f"By tier:   {dict(sorted(Counter(t.tier for t in tasks).items()))}")
    print(f"Safety critical: {sum(t.is_safety_critical for t in tasks)}")
    print(f"Invalid:         {sum(t.is_invalid for t in tasks)}")
