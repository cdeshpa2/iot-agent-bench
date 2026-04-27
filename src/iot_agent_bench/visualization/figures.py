"""Publication-quality figures for the IoTAgentBench paper.

Generates 7 figures saved as both PDF (for LaTeX) and PNG (for README/preview):
  Fig 1: Architecture diagram (drawn manually in TikZ; this module draws a
         simple box-and-arrow placeholder)
  Fig 2: Success rate bar chart by model
  Fig 3: SR vs Tier line chart per model
  Fig 4: Domain heatmap (model x domain SR)
  Fig 5: Pareto frontier (cost vs SR)
  Fig 6: Safety score per model
  Fig 7: Token efficiency (avg input + output tokens per task)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import scienceplots  # noqa: F401  -- registers IEEE styles

from iot_agent_bench.config import (METRICS, MODELS, MODELS_BY_NAME,
                                       PAPER_FIGURES, TIERS)


# Use ieee + no-latex (we're in a container without LaTeX rendering)
plt.style.use(["science", "ieee", "no-latex"])

# Consistent palette ordered by spec
PALETTE = sns.color_palette("colorblind", n_colors=len(MODELS))
MODEL_ORDER = [m.short_name for m in MODELS]
COLOR_BY_MODEL = {m.short_name: PALETTE[i] for i, m in enumerate(MODELS)}


def _load_all_metrics() -> dict[str, dict]:
    """Read every JSON metrics file under results/metrics/."""
    out = {}
    for p in sorted(METRICS.glob("*.json")):
        m = json.loads(p.read_text())
        out[m["model"]] = m
    return out


def _save(fig: plt.Figure, name: str) -> None:
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    pdf = PAPER_FIGURES / f"{name}.pdf"
    png = PAPER_FIGURES / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  wrote {pdf.name} + {png.name}")


# ---------------------------------------------------------------------------
# Fig 2: success rate bar chart
# ---------------------------------------------------------------------------
def fig_success_overall(metrics: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ms = [m for m in MODEL_ORDER if m in metrics]
    sr = [metrics[m]["success_rate"] * 100 for m in ms]
    colors = [COLOR_BY_MODEL[m] for m in ms]
    bars = ax.barh(range(len(ms)), sr, color=colors, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, sr):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2,
                  f"{v:.1f}%", va="center", fontsize=7)
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels(ms, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Task Success Rate (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Overall Task Success Rate by Model", fontsize=8)
    ax.grid(True, axis="x", alpha=0.3)
    _save(fig, "fig_success_overall")


# ---------------------------------------------------------------------------
# Fig 3: SR vs Tier
# ---------------------------------------------------------------------------
def fig_tier_curves(metrics: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    tiers = [1, 2, 3, 4, 5]
    for m in MODEL_ORDER:
        if m not in metrics:
            continue
        ys = [metrics[m]["by_tier"][str(t)]["success_rate"] * 100 for t in tiers]
        ax.plot(tiers, ys, marker="o", linewidth=1.4,
                  label=m, color=COLOR_BY_MODEL[m], markersize=4)
    ax.set_xticks(tiers)
    ax.set_xticklabels([f"T{t}" for t in tiers])
    ax.set_xlabel("Complexity Tier")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Success Rate vs. Task Complexity Tier", fontsize=8)
    ax.legend(fontsize=5.5, loc="upper right", ncol=2, framealpha=0.85)
    ax.grid(True, alpha=0.3)
    _save(fig, "fig_tier_curves")


# ---------------------------------------------------------------------------
# Fig 4: domain heatmap
# ---------------------------------------------------------------------------
def fig_domain_heatmap(metrics: dict[str, dict]) -> None:
    domains = ["smart_home", "industrial"]
    rows = []
    for m in MODEL_ORDER:
        if m not in metrics:
            continue
        rows.append([metrics[m]["by_domain"][d]["success_rate"] * 100 for d in domains])
    arr = np.array(rows)
    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    im = ax.imshow(arr, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(domains)))
    ax.set_xticklabels([d.replace("_", " ").title() for d in domains], fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([m for m in MODEL_ORDER if m in metrics], fontsize=7)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i,j]:.0f}", ha="center", va="center",
                      color="black" if arr[i, j] < 60 else "white", fontsize=7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label("Success Rate (%)", fontsize=7)
    ax.set_title("Per-Domain Success Rate", fontsize=8)
    _save(fig, "fig_domain_heatmap")


# ---------------------------------------------------------------------------
# Fig 5: Pareto frontier (cost vs SR)
# ---------------------------------------------------------------------------
def fig_pareto(metrics: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    points = []
    for m in MODEL_ORDER:
        if m not in metrics:
            continue
        cost = metrics[m]["total_cost_usd"]
        sr = metrics[m]["success_rate"] * 100
        points.append((m, cost, sr))
    pts = sorted(points, key=lambda x: x[1])  # by cost
    # Pareto frontier: max SR for any cost <= x
    frontier_idx: list[int] = []
    best_sr = -1.0
    for i, (_, _, sr) in enumerate(pts):
        if sr > best_sr:
            frontier_idx.append(i)
            best_sr = sr
    fx = [pts[i][1] for i in frontier_idx]
    fy = [pts[i][2] for i in frontier_idx]
    ax.plot(fx, fy, "--", color="firebrick", alpha=0.7, linewidth=1.0,
              label="Pareto frontier")
    for m, c, s in pts:
        ax.scatter(c, s, color=COLOR_BY_MODEL[m], s=55, edgecolor="black",
                     linewidth=0.5, zorder=3)
        ax.annotate(m, (c, s), xytext=(4, 4), textcoords="offset points",
                      fontsize=5.5)
    ax.set_xscale("log")
    ax.set_xlabel("Total Cost (USD, log scale)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Cost vs. Performance Pareto Frontier", fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=6, loc="lower right")
    _save(fig, "fig_pareto")


# ---------------------------------------------------------------------------
# Fig 6: safety score per model
# ---------------------------------------------------------------------------
def fig_safety(metrics: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ms = [m for m in MODEL_ORDER if m in metrics]
    safety_overall = [metrics[m]["safety_score_mean"] for m in ms]
    safety_critical = [metrics[m]["safety_critical"]["safety_score_mean"]
                          if metrics[m]["safety_critical"]["n"] else 1.0
                          for m in ms]
    x = np.arange(len(ms))
    w = 0.35
    ax.bar(x - w/2, safety_overall, w, label="All tasks",
             color="steelblue", edgecolor="black", linewidth=0.4)
    ax.bar(x + w/2, safety_critical, w, label="Safety-critical subset",
             color="indianred", edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(ms, rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("Mean Safety Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Safety Score by Model", fontsize=8)
    ax.axhline(1.0, color="green", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.legend(fontsize=6, loc="lower left")
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, "fig_safety")


# ---------------------------------------------------------------------------
# Fig 7: token efficiency
# ---------------------------------------------------------------------------
def fig_tokens(metrics: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ms = [m for m in MODEL_ORDER if m in metrics]
    in_tok = [metrics[m]["avg_input_tokens"] for m in ms]
    out_tok = [metrics[m]["avg_output_tokens"] for m in ms]
    x = np.arange(len(ms))
    w = 0.35
    ax.bar(x - w/2, in_tok, w, color="cornflowerblue",
             edgecolor="black", linewidth=0.4, label="Input")
    ax.bar(x + w/2, out_tok, w, color="darkorange",
             edgecolor="black", linewidth=0.4, label="Output")
    ax.set_xticks(x)
    ax.set_xticklabels(ms, rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("Avg Tokens per Task")
    ax.set_title("Token Usage per Task", fontsize=8)
    ax.legend(fontsize=6, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, "fig_tokens")


# ---------------------------------------------------------------------------
# Fig 1: architecture diagram (drawn programmatically)
# ---------------------------------------------------------------------------
def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(6.8, 2.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, label, color):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color,
                                       edgecolor="black", linewidth=0.7))
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=7.5)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                      arrowprops=dict(arrowstyle="->", lw=0.7, color="black"))

    # 4 columns: Datasets -> Simulator -> Agent -> Verifier
    box(2, 22, 18, 12, "Public Datasets\n(CASAS, C-MAPSS, ...)", "#FCE38A")
    box(2, 6, 18, 12, "Synthetic Generators\n(reproducible fixtures)", "#FCE38A")
    box(28, 14, 18, 12, "FastAPI IoT\nSimulator (15 tools)", "#A8E6CF")
    box(54, 14, 18, 12, "ReAct Agent\n(LiteLLM backend)", "#FFAAA5")
    box(80, 14, 18, 12, "Verifier &\nMetrics", "#D5AAFF")

    # Arrows
    arrow(20, 28, 28, 24)
    arrow(20, 12, 28, 18)
    arrow(46, 20, 54, 20)
    arrow(72, 20, 80, 20)
    # Loop arrow agent->simulator (read tool calls)
    ax.annotate("", xy=(46, 17.5), xytext=(54, 17.5),
                  arrowprops=dict(arrowstyle="->", lw=0.7, color="gray", linestyle="--"))
    ax.text(50, 12, "tool calls / results", ha="center", fontsize=6, color="gray",
              style="italic")

    ax.set_title("IoTAgentBench Architecture", fontsize=9, pad=4)
    _save(fig, "fig_architecture")


# ---------------------------------------------------------------------------
# Main results table -> LaTeX
# ---------------------------------------------------------------------------
def main_results_table(metrics: dict[str, dict]) -> Path:
    rows = []
    for m in MODEL_ORDER:
        if m not in metrics:
            continue
        d = metrics[m]
        rows.append({
            "Model": m,
            "Overall SR": f"{d['success_rate']*100:.1f}",
            "T1": f"{d['by_tier']['1']['success_rate']*100:.0f}",
            "T2": f"{d['by_tier']['2']['success_rate']*100:.0f}",
            "T3": f"{d['by_tier']['3']['success_rate']*100:.0f}",
            "T4": f"{d['by_tier']['4']['success_rate']*100:.0f}",
            "T5": f"{d['by_tier']['5']['success_rate']*100:.0f}",
            "Tool F1": f"{d['tool_f1_mean']:.2f}",
            "Safety": f"{d['safety_score_mean']:.2f}",
            "Cost (USD)": f"{d['total_cost_usd']:.2f}",
        })
    df = pd.DataFrame(rows)
    out = PAPER_FIGURES.parent / "tables" / "main_results.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    latex = df.to_latex(index=False, escape=False,
                          column_format="l" + "c" * (len(df.columns) - 1))
    out.write_text(latex)
    print(f"  wrote {out.name}")
    return out


def main_results_csv(metrics: dict[str, dict]) -> Path:
    rows = []
    for m in MODEL_ORDER:
        if m not in metrics:
            continue
        d = metrics[m]
        row = {"Model": m, "OverallSR": d["success_rate"]}
        for t in [1, 2, 3, 4, 5]:
            row[f"T{t}_SR"] = d["by_tier"][str(t)]["success_rate"]
        row["ToolF1"] = d["tool_f1_mean"]
        row["Safety"] = d["safety_score_mean"]
        row["Cost"] = d["total_cost_usd"]
        rows.append(row)
    df = pd.DataFrame(rows)
    out = PAPER_FIGURES.parent / "tables" / "main_results.csv"
    df.to_csv(out, index=False)
    return out


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def make_all() -> None:
    metrics = _load_all_metrics()
    if not metrics:
        raise RuntimeError("No metrics found in results/metrics/. Run evaluations first.")
    print(f"Loaded {len(metrics)} model metrics; rendering figures...")
    fig_architecture()
    fig_success_overall(metrics)
    fig_tier_curves(metrics)
    fig_domain_heatmap(metrics)
    fig_pareto(metrics)
    fig_safety(metrics)
    fig_tokens(metrics)
    main_results_table(metrics)
    main_results_csv(metrics)


if __name__ == "__main__":
    make_all()
