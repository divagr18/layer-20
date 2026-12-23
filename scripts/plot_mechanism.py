"""Draw the README's two mechanism figures: docs/gate.png and docs/handoff.png."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

DOCS = Path(__file__).resolve().parent.parent / "docs"
BLUE, RED, OFF, INK, GREY = "#1F5FB0", "#D65F5F", "#E6EDF8", "#111111", "#444444"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "stixsans"})


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def panel(ax, x, y, w, h, letter, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc="white", ec="#C8C8C8", lw=1.6))
    ax.text(x + 0.28, y + h - 0.52, letter, fontsize=20, color=INK, va="center")
    ax.text(x + 0.72, y + h - 0.52, title, fontsize=18, color=INK, va="center")


def cell(ax, x, y, w, h, c):
    ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="white", lw=1.3))


def arrow(ax, a, b, c=INK, curve=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=c, lw=1.7, connectionstyle=f"arc3,rad={curve}"))


def gate():
    fig, ax = canvas(20, 7.4)

    # a: the attention mask that keeps options apart
    panel(ax, 0.2, 0.2, 6.3, 7.0, "a", "Read the options separately")
    seg = [0] * 5 + [1] * 2 + [2] * 2 + [3] * 2
    s, x0, top = 0.33, 1.95, 5.35
    for r, q in enumerate(seg):
        for c, k in enumerate(seg):
            seen = c <= r and (k == 0 or k == q)
            cell(ax, x0 + c * s, top - (r + 1) * s, s, s, (BLUE if k == 0 else RED) if seen else OFF)
    for name, a, n in (("prompt", 0, 5), ("option A", 5, 2), ("option B", 7, 2), ("option C", 9, 2)):
        ax.text(x0 - 0.15, top - (a + n / 2) * s, name, ha="right", va="center", fontsize=13)
        ax.text(x0 + (a + n / 2) * s, top + 0.2, name.replace("option ", ""), ha="center", va="center", fontsize=13)
    y = top - 11 * s - 0.42
    ax.text(x0 - 0.15, y, "position", ha="right", va="center", fontsize=13)
    for i, p in enumerate([0, 1, 2, 3, 4, 5, 6, 5, 6, 5, 6]):
        ax.text(x0 + (i + 0.5) * s, y, str(p), ha="center", va="center", fontsize=12, color=BLUE if i < 5 else RED)
    ax.text(3.35, 0.62, "coloured = this row can see this column", ha="center", fontsize=13, color=GREY)

    # b: the head
    panel(ax, 6.75, 0.2, 6.2, 7.0, "b", "Decide at layer 20")
    ax.text(7.98, 1.42, "hidden states", fontsize=13, va="center")
    rows = [("prompt", 5, BLUE), ("A", 2, RED), ("B", 2, RED), ("C", 2, RED)]
    ys = [4.1, 3.2, 2.65, 2.1]
    for (name, n, c), y in zip(rows, ys):
        ax.text(7.85, y, name, ha="right", va="center", fontsize=13)
        for i in range(n):
            cell(ax, 7.98 + i * 0.27, y - 0.17, 0.27, 0.34, c)
        end = 7.98 + n * 0.27
        arrow(ax, (end + 0.08, y), (9.86, y), GREY)
        cell(ax, 9.92, y - 0.17, 0.3, 0.34, c)
    ax.text(10.07, 1.42, "pooled", fontsize=13, ha="center", va="center")
    ax.add_patch(FancyBboxPatch((10.62, 1.83), 0.62, 2.55, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec=INK, lw=1.6))
    ax.text(10.93, 3.1, "compare", rotation=90, ha="center", va="center", fontsize=13)
    for y in ys:
        arrow(ax, (10.24, y), (10.62, y), GREY)
    for y, p, c in zip(ys[1:], (0.80, 0.13, 0.07), (BLUE, OFF, OFF)):
        arrow(ax, (11.24, y), (11.55, y), GREY)
        cell(ax, 11.6, y - 0.15, 0.85, 0.3, OFF)
        cell(ax, 11.6, y - 0.15, 0.85 * p, 0.3, BLUE)
    ax.text(12.02, 1.42, "score", ha="center", va="center", fontsize=13)
    ax.add_patch(FancyBboxPatch((8.7, 5.15), 2.75, 0.62, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec=INK, lw=1.6))
    ax.text(10.07, 5.46, "is this a decision?", ha="center", va="center", fontsize=13)
    arrow(ax, (10.07, 4.29), (10.07, 5.12), GREY)
    ax.text(9.85, 0.62, "28M-parameter head, reads only", ha="center", fontsize=13, color=GREY)

    # c: the three routes
    panel(ax, 13.2, 0.2, 6.6, 7.0, "c", "Take one of three routes")
    cols = [(14.0, "exit", "clear lead", OFF, "answer", "no text"), (16.0, "think", "close call", RED, "reason,", "then answer"), (18.0, "LLM", "not a decision", BLUE, "normal", "Qwen3-4B")]
    h, base = 0.098, 1.98
    for x, name, why, upper, o1, o2 in cols:
        ax.text(x + 0.5, 6.12, name, ha="center", va="center", fontsize=15, color=INK)
        ax.text(x + 0.5, 5.8, why, ha="center", va="center", fontsize=12.5, color=GREY)
        for i in range(36):
            cell(ax, x, base + i * h, 1.0, h, BLUE if i < 20 else upper)
        ax.plot([x - 0.12, x + 1.12], [base + 20 * h] * 2, color=INK, lw=2)
        ax.text(x + 0.5, 1.55, o1, ha="center", va="center", fontsize=13)
        ax.text(x + 0.5, 1.22, o2, ha="center", va="center", fontsize=13)
    ax.text(13.82, base + 20 * h, "20", ha="right", va="center", fontsize=13)
    ax.text(13.82, base + 0.08, "1", ha="right", va="center", fontsize=13)
    ax.text(13.82, base + 36 * h - 0.06, "36", ha="right", va="center", fontsize=13)
    ax.text(16.5, 0.62, "blue = Qwen's own layers     red = LoRA on     pale = not run", ha="center", fontsize=13, color=GREY)
    fig.savefig(DOCS / "gate.png", dpi=170, facecolor="white")


def handoff():
    fig, ax = canvas(15, 5.6)
    kept, again = 14, 4
    def grid(x0, upper, lower_kept, lower_again, n):
        for c in range(n):
            for r in range(9):
                low = r < 5
                cell(ax, x0 + c * 0.27, 1.5 + r * 0.31, 0.27, 0.31, (lower_kept if c < kept else lower_again) if low else upper)
        ax.plot([x0 - 0.1, x0 + n * 0.27 + 0.1], [1.5 + 5 * 0.31] * 2, color=INK, lw=2)
        ax.text(x0 - 0.18, 1.5 + 5 * 0.31, "20", ha="right", va="center", fontsize=12.5)
        ax.text(x0 - 0.18, 1.6, "1", ha="right", va="center", fontsize=12.5)
        ax.text(x0 - 0.18, 1.5 + 9 * 0.31 - 0.1, "36", ha="right", va="center", fontsize=12.5)
        ax.text(x0 + kept * 0.135, 1.22, "prompt", ha="center", va="center", fontsize=13)
        ax.text(x0 + (kept + again / 2) * 0.27, 1.22, "options", ha="center", va="center", fontsize=13)
    panel(ax, 0.2, 0.2, 7.15, 5.2, "a", "The gate stops at layer 20")
    grid(1.35, OFF, BLUE, BLUE, kept + again)
    ax.text(3.78, 0.62, "blue = computed     pale = never run", ha="center", fontsize=13, color=GREY)
    panel(ax, 7.65, 0.2, 7.15, 5.2, "b", "Thinking picks up from there")
    grid(8.8, RED, BLUE, RED, kept + again)
    ax.text(11.22, 0.62, "blue = reused     red = computed now", ha="center", fontsize=13, color=GREY)
    fig.savefig(DOCS / "handoff.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    gate()
    handoff()
