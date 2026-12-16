"""
Minimal Artificial Analysis-style Pareto plot (exact visual match):
- Clean white canvas, zero gridlines, no axis spines (tiny outward ticks only)
- Pale mint-green top-left "Most attractive quadrant", faint gray bottom-right quadrant
- Thin dark dotted Pareto frontier line
- Small clean typography & short plain-text point labels (no boxes/clutter)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


def compute_pareto_hull(points: list[dict]) -> list[dict]:
    s = sorted(points, key=lambda p: p["sec"])
    hull = []
    best = -1.0
    for p in s:
        if p["acc"] > best:
            hull.append(p)
            best = p["acc"]
    return hull


def main() -> None:
    report = json.loads((ROOT / "checkpoints" / "eval_report.json").read_text(encoding="utf-8"))
    out_path = ROOT / "assets" / "pareto_artificial_analysis.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    id_pts = report["splits"]["val_id"]["pareto_sweep"]
    ood_pts = report["splits"]["val_ood_traps"]["pareto_sweep"]

    # Build clean flat list of points matching minimal Artificial Analysis style
    all_pts = []
    id_labels = {0.6: "ID Fast (65ms)", 0.4: "ID τ=0.40", 0.25: "ID τ=0.25", 0.1: "", 0.0: "", -0.2: "ID Always-Slow"}
    ood_labels = {0.6: "OOD Fast (68ms)", 0.4: "", 0.25: "OOD τ=0.25", 0.1: "OOD τ=0.10", 0.0: "OOD τ=0.00", -0.2: "OOD Always-Slow"}

    for p in id_pts:
        tau = p["tau_budget"]
        is_base = tau in (0.6, -0.2)
        all_pts.append({
            "sec": p["mean_ms"] / 1000.0,
            "acc": p["accuracy"] * 100.0,
            "label": id_labels.get(tau, ""),
            "color": "#64748B" if is_base else "#2563EB",
            "group": "id",
            "tau": tau,
        })
    for p in ood_pts:
        tau = p["tau_budget"]
        is_base = tau in (0.6, -0.2)
        all_pts.append({
            "sec": p["mean_ms"] / 1000.0,
            "acc": p["accuracy"] * 100.0,
            "label": ood_labels.get(tau, ""),
            "color": "#64748B" if is_base else "#16A34A",
            "group": "ood",
            "tau": tau,
        })

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    x_min, x_max = 0.0, 10.4
    y_min, y_max = 66.0, 79.0
    mid_x, mid_y = 5.2, 72.5

    # Exact Artificial Analysis quadrant fills (no gridlines!)
    ax.add_patch(mpatches.Rectangle((x_min, mid_y), mid_x - x_min, y_max - mid_y, facecolor="#E8F9EA", edgecolor="none", zorder=0))
    ax.add_patch(mpatches.Rectangle((mid_x, y_min), x_max - mid_x, mid_y - y_min, facecolor="#F5F6F7", edgecolor="none", zorder=0))

    # Thin dark dotted Pareto line
    hull = compute_pareto_hull(all_pts)
    ax.plot(
        [p["sec"] for p in hull],
        [p["acc"] for p in hull],
        color="#334155",
        linestyle=(0, (1.2, 2.2)),
        linewidth=1.35,
        zorder=2,
    )

    # Clean scatter dots
    for p in all_pts:
        ax.scatter([p["sec"]], [p["acc"]], s=48, color=p["color"], edgecolors="none", zorder=3)

    # Ultra-clean plain-text label offsets (no boxes, no arrows)
    offsets = {
        "ID Fast (65ms)": (7, 10, "left"),
        "ID τ=0.40": (0, 12, "center"),
        "ID τ=0.25": (0, 11, "center"),
        "ID Always-Slow": (0, -13, "center"),
        "OOD Fast (68ms)": (8, -6, "left"),
        "OOD τ=0.25": (8, -4, "left"),
        "OOD τ=0.10": (8, 2, "left"),
        "OOD τ=0.00": (8, 2, "left"),
        "OOD Always-Slow": (-4, -13, "right"),
    }
    for p in all_pts:
        lbl = p["label"]
        if not lbl:
            continue
        dx, dy, ha = offsets[lbl]
        ax.annotate(
            lbl,
            xy=(p["sec"], p["acc"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.2,
            color="#334155",
            zorder=4,
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_yticks([66, 68, 70, 72, 74, 76, 78])
    ax.tick_params(axis="both", which="major", labelsize=8, colors="#64748B", length=3.5, width=0.7, direction="out")
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)

    ax.set_xlabel("Time per Tick (Seconds)", fontsize=8.8, color="#334155", labelpad=8)
    ax.set_ylabel("Decision Accuracy (%)", fontsize=8.8, color="#334155", labelpad=8)

    # Clean serif title + compact muted subtitle & legend row (matching screenshot)
    fig.text(0.065, 0.93, "Decision Accuracy vs. Time per Tick", fontsize=14, family="serif", color="#0F172A")
    fig.text(0.065, 0.875, "Qwen3-4B Depth-Split Fusion (k*=20, NVIDIA A10G) · Mode Gate AUROC = 1.000", fontsize=8.3, color="#64748B")

    # Minimal top legend
    leg_y = 0.815
    fig.patches.append(mpatches.Rectangle((0.065, leg_y - 0.003), 0.011, 0.022, facecolor="#E8F9EA", edgecolor="#86EFAC", linewidth=0.6, transform=fig.transFigure))
    fig.text(0.081, leg_y, "Most attractive quadrant", fontsize=8.2, color="#334155")
    fig.text(0.245, leg_y, "····  Pareto line", fontsize=8.2, color="#334155")
    fig.text(0.365, leg_y, "●", fontsize=8.5, color="#2563EB")
    fig.text(0.377, leg_y, "val_id", fontsize=8.2, color="#334155")
    fig.text(0.435, leg_y, "●", fontsize=8.5, color="#16A34A")
    fig.text(0.447, leg_y, "Unseen OOD", fontsize=8.2, color="#334155")
    fig.text(0.545, leg_y, "●", fontsize=8.5, color="#64748B")
    fig.text(0.557, leg_y, "Always-Fast / Slow", fontsize=8.2, color="#334155")

    plt.subplots_adjust(left=0.065, right=0.97, top=0.76, bottom=0.14)
    plt.savefig(out_path, dpi=240)
    print(f"Saved clean minimal Pareto PNG -> {out_path}")


if __name__ == "__main__":
    main()
