"""
Clean, minimal per-gate Latency vs. Generated Tokens line chart (non-cumulative,
zero Always-Slow strawman) plotting exact measured NVIDIA L40S CUDA-Graphed timings:
  - Gate 1: Fast Exit (Layer 20, 0 decode tokens -> 55.8 ms)
  - Gate 2: Slow Decision (Upper LoRA scale=1.0, CUDA Graph 56.4 tok/s -> 2.50s @ 139 tok)
  - Gate 3: Normal LLM (Base scale=0.0, CUDA Graph 59.6 tok/s -> 2.18s @ 128 tok)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    t = json.loads((ROOT / "checkpoints" / "cuda_graph_timings_l40s.json").read_text(encoding="utf-8"))
    g1_ms = t["gate1_fast_decision"]["eager_mean_ms"]
    g2 = t["gate2_slow_decision"]["cuda_graph"]
    g3 = t["gate3_normal_llm"]["cuda_graph"]

    toks_g2 = np.linspace(0, g2["mean_tokens"], 50)
    sec_g2 = (g2["mean_ttft_ms"] + (toks_g2 / g2["mean_decode_tps"]) * 1000.0) / 1000.0

    toks_g3 = np.linspace(0, g3["mean_tokens"], 50)
    sec_g3 = (g3["mean_ttft_ms"] + (toks_g3 / g3["mean_decode_tps"]) * 1000.0) / 1000.0

    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Gate 2 (Slow Decision) & Gate 3 (Normal LLM) CUDA-Graphed latency trajectories
    ax.plot(toks_g2, sec_g2, color="#2563EB", linewidth=2.2, zorder=3)
    ax.scatter([g2["mean_tokens"]], [g2["mean_total_ms"] / 1000.0], s=48, color="#2563EB", zorder=4)

    ax.plot(toks_g3, sec_g3, color="#7C3AED", linewidth=2.2, zorder=3)
    ax.scatter([g3["mean_tokens"]], [g3["mean_total_ms"] / 1000.0], s=48, color="#7C3AED", zorder=4)

    # Gate 1 Fast Exit (exits at 0 decode tokens in 55.8 ms)
    ax.scatter([0], [g1_ms / 1000.0], s=68, color="#16A34A", zorder=5)

    # Clean, strictly non-overlapping labels (zero boxes, placed cleanly away from lines)
    ax.annotate(
        f"Gate 1 · Fast Exit ({g1_ms:.0f} ms · 0 tok)",
        xy=(0, g1_ms / 1000.0),
        xytext=(14, -4),
        textcoords="offset points",
        fontsize=8.4,
        color="#15803D",
        va="center",
    )
    ax.annotate(
        f"Gate 2 · Slow Decision ({g2['mean_total_ms']/1000:.2f}s @ {int(round(g2['mean_tokens']))} tok · {g2['mean_decode_tps']:.1f} tok/s)",
        xy=(g2["mean_tokens"], g2["mean_total_ms"] / 1000.0),
        xytext=(-14, 14),
        textcoords="offset points",
        fontsize=8.3,
        color="#1D4ED8",
        ha="right",
        va="bottom",
    )
    ax.annotate(
        f"Gate 3 · Normal LLM ({g3['mean_total_ms']/1000:.2f}s @ {int(round(g3['mean_tokens']))} tok · {g3['mean_decode_tps']:.1f} tok/s)",
        xy=(g3["mean_tokens"], g3["mean_total_ms"] / 1000.0),
        xytext=(146, 1.35),
        fontsize=8.3,
        color="#6D28D9",
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#C4B5FD", lw=0.9, shrinkA=4, shrinkB=6),
    )

    # Crisp visible X & Y axis lines, small clean ticks, zero grid clutter
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    ax.set_xlim(-6, 152)
    ax.set_ylim(-0.18, 3.05)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120, 140])
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.tick_params(axis="both", labelsize=8.2, colors="#475569", length=3.5, width=0.8)

    ax.set_xlabel("Generated Output Tokens", fontsize=9, color="#1E293B", labelpad=7)
    ax.set_ylabel("Latency (Seconds)", fontsize=9, color="#1E293B", labelpad=7)

    fig.text(0.09, 0.92, "Exit Gate Timings: Fast vs. Slow Decision vs. Normal LLM", fontsize=13.2, family="serif", color="#0F172A")
    fig.text(0.09, 0.865, "Qwen3-4B (k*=20, NVIDIA L40S BF16, StaticCache CUDA Graphs, B=1)", fontsize=8.3, color="#64748B")

    plt.subplots_adjust(left=0.09, right=0.96, top=0.80, bottom=0.14)
    out_path = ROOT / "assets" / "exit_timings_chart.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=240)
    print(f"Saved clean L40S CUDA-Graphed per-gate timing chart -> {out_path}")


if __name__ == "__main__":
    main()
