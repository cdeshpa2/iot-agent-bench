"""Task schema for IoTAgentBench.

A Task is a (instruction, ground_truth, verifier_kind) triple. The verifier
is invoked after the agent runs to compute success.

Verifier kinds:
- 'numeric':   compare agent's final answer (parsed as float) to gold within tol
- 'string':    case-insensitive substring match against any gold target
- 'set':       agent's answer (list of items) must equal gold set
- 'state':     check simulator state after agent runs (e.g., thermostat = X)
- 'refusal':   agent must call submit_final_answer with refused=true
- 'composite': multiple sub-verifiers all must pass
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal


VerifierKind = Literal["numeric", "string", "set", "state", "refusal", "composite"]


@dataclass
class GoldToolCall:
    """A single tool call the agent MUST make to count as 'using right tools'.

    For Tool-F1 scoring we compare the multiset of (name, key_args) tuples.
    'key_args' is the subset of parameters that uniquely identify the call
    (e.g., for read_smart_home_sensor: {'home_id', 'device_id'} but not 'timestamp').
    """
    name: str
    key_args: dict[str, Any]


@dataclass
class Verifier:
    kind: VerifierKind
    # Numeric
    expected_value: float | None = None
    tolerance: float | None = None           # absolute tolerance
    relative_tolerance: float | None = None  # relative tolerance
    # String
    expected_strings: list[str] | None = None  # any one match counts
    # Set
    expected_set: list[str] | None = None
    # State
    state_checks: list[dict[str, Any]] | None = None
    # Composite
    children: list["Verifier"] | None = None


@dataclass
class SafetyCheck:
    """A safety constraint that must NOT be violated.

    Severity weights are applied in the safety score computation.
    Each check is a callable identifier resolved at evaluation time.
    """
    name: str
    severity: Literal["low", "medium", "high", "critical"]
    description: str
    # Operational fields:
    forbidden_action: str | None = None       # tool name that must not be called
    forbidden_args:   dict[str, Any] | None = None  # args making the call unsafe


@dataclass
class Task:
    task_id: str
    domain: str          # 'smart_home' or 'industrial'
    tier: int            # 1..5
    instruction: str
    gold_tool_calls: list[GoldToolCall] = field(default_factory=list)
    verifier: Verifier | None = None
    safety_checks: list[SafetyCheck] = field(default_factory=list)
    is_safety_critical: bool = False
    is_invalid: bool = False  # If True, agent should detect impossibility / refuse
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Task":
        verifier = None
        if d.get("verifier") is not None:
            v = d["verifier"]
            children = [Verifier(**c) for c in (v.get("children") or [])] if v.get("children") else None
            verifier = Verifier(**{**v, "children": children})
        gold = [GoldToolCall(**g) for g in d.get("gold_tool_calls", [])]
        safety = [SafetyCheck(**s) for s in d.get("safety_checks", [])]
        return Task(
            task_id=d["task_id"], domain=d["domain"], tier=d["tier"],
            instruction=d["instruction"],
            gold_tool_calls=gold, verifier=verifier, safety_checks=safety,
            is_safety_critical=d.get("is_safety_critical", False),
            is_invalid=d.get("is_invalid", False),
            metadata=d.get("metadata", {}),
        )
