"""Central configuration for IoTAgentBench.

Single source of truth for:
- Filesystem paths
- Random seeds
- Model pricing and identifiers
- Dataset URLs and metadata
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TRACES = RESULTS / "traces"
METRICS = RESULTS / "metrics"
CACHE = ROOT / "cache"
TASKS_DIR = ROOT / "data" / "tasks"
PAPER_FIGURES = ROOT / "paper" / "figures"
PAPER_TABLES = ROOT / "paper" / "tables"

for _p in (DATA_RAW, DATA_PROCESSED, RESULTS, TRACES, METRICS, CACHE,
          TASKS_DIR, PAPER_FIGURES, PAPER_TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42

# ----------------------------------------------------------------------------
# Models under evaluation
# ----------------------------------------------------------------------------
# Pricing in USD per 1M tokens. Update if pricing changes; these are 2026 rates.
# Costs are conservative (approximate) since pricing changes often.

@dataclass(frozen=True)
class ModelSpec:
    """Specification for an evaluated LLM."""
    short_name: str        # Used in plots and tables
    litellm_id: str        # Identifier passed to litellm.completion
    provider: str
    input_per_mtok: float  # USD per 1M input tokens
    output_per_mtok: float # USD per 1M output tokens
    family: str            # For grouping in plots
    is_open_weight: bool


# 6 models spanning the cost-performance spectrum
MODELS: list[ModelSpec] = [
    ModelSpec(
        short_name="Claude-Sonnet-4.6",
        litellm_id="anthropic/claude-sonnet-4-6",
        provider="anthropic",
        input_per_mtok=3.00,
        output_per_mtok=15.00,
        family="closed-frontier",
        is_open_weight=False,
    ),
    ModelSpec(
        short_name="Gemini-2.5-Flash",
        litellm_id="gemini/gemini-2.5-flash",
        provider="google",
        input_per_mtok=0.30,
        output_per_mtok=2.50,
        family="closed-efficient",
        is_open_weight=False,
    ),
    ModelSpec(
        short_name="DeepSeek-V4",
        litellm_id="deepseek/deepseek-chat",
        provider="deepseek",
        input_per_mtok=0.30,
        output_per_mtok=0.50,
        family="open-large",
        is_open_weight=True,
    ),
    ModelSpec(
        short_name="Llama-3.3-70B",
        litellm_id="together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo",
        provider="together_ai",
        input_per_mtok=0.88,
        output_per_mtok=0.88,
        family="open-large",
        is_open_weight=True,
    ),
]

MODELS_BY_NAME: dict[str, ModelSpec] = {m.short_name: m for m in MODELS}
MODELS_BY_ID: dict[str, ModelSpec] = {m.litellm_id: m for m in MODELS}


def cost_for(model_short_name: str, n_input: int, n_output: int) -> float:
    """Return USD cost for a single LLM call."""
    m = MODELS_BY_NAME[model_short_name]
    return (n_input / 1e6) * m.input_per_mtok + (n_output / 1e6) * m.output_per_mtok


# ----------------------------------------------------------------------------
# Domains and tiers
# ----------------------------------------------------------------------------
DOMAINS: list[str] = ["smart_home", "industrial"]

# 5 complexity tiers with descriptive names
TIERS: dict[int, str] = {
    1: "Direct Query",
    2: "Multi-Read Reasoning",
    3: "Cross-Device Control",
    4: "Temporal Planning",
    5: "Safety-Critical / Cross-Domain",
}

# Task counts per (domain, tier). Total = 800.
TASK_DISTRIBUTION: dict[str, dict[int, int]] = {
    "smart_home":  {1: 100, 2:  90, 3:  80, 4:  70, 5:  60},  # 400
    "industrial":  {1: 100, 2:  90, 3:  80, 4:  70, 5:  60},  # 400
}
assert sum(c for d in TASK_DISTRIBUTION.values() for c in d.values()) == 800

# Safety-critical fraction within each tier (T3-T5 contain safety tasks)
SAFETY_FRACTION_BY_TIER: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.15, 4: 0.20, 5: 0.40}

# ----------------------------------------------------------------------------
# Agent / experiment defaults
# ----------------------------------------------------------------------------
AGENT_TEMPERATURE: float = 0.0
AGENT_MAX_STEPS: int = 15
EVAL_CONCURRENCY: int = 8
LLM_REQUEST_TIMEOUT: int = 60  # seconds

# Number of seeds per model on a 200-task statistical subset
N_SEEDS_FOR_VARIANCE: int = 3
