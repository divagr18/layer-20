"""Draw docs/layer20-banner.svg: a signal runs through 36 layers and either leaves at layer 20 or goes all the way."""

from pathlib import Path

HOT, DUR = "#ff7a45", 7.0
X0, STEP, W, TOP, H = 790, 17.6, 9, 118, 190
MID = TOP + H / 2


def x(i: int) -> float:
    return X0 + (i - 1) * STEP


def anim(attr: str, pairs: list[tuple[float, str]]) -> str:
    return (f'<animate attributeName="{attr}" values="{";".join(v for _, v in pairs)}" '
            f'keyTimes="{";".join(f"{t:.3f}" for t, _ in pairs)}" dur="{DUR}s" repeatCount="indefinite"/>')


def pulse(times: list[float], width: float = 0.09, peak: str = "1") -> str:
    pairs = [(0.0, "0")]
    for t in times:
        pairs += [(t - 0.004, "0"), (t, peak), (min(t + width, 0.999), "0")]
    return anim("opacity", pairs + [(1.0, "0")])


# First run leaves at layer 20; second run crosses all 36.
def first(i: int) -> float:
    return 0.03 + 0.20 * (i - 1) / 19


def second(i: int) -> float:
    return 0.50 + 0.30 * (i - 1) / 35


bars = []
for i in range(1, 37):
    if i == 20:
        continue
    lit = [first(i), second(i)] if i < 20 else [second(i)]
    fill, stroke = ("#2a2a2a", "#6a6a6a") if i < 20 else ("#0b0b0b", "#3a3a3a")
    bars.append(f'<rect x="{x(i):.1f}" y="{TOP}" width="{W}" height="{H}" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
    bars.append(f'<rect x="{x(i):.1f}" y="{TOP}" width="{W}" height="{H}" rx="3" fill="{HOT if i < 20 else "#f2f2f2"}" opacity="0">{pulse(lit)}</rect>')

gx, cx, end = x(20), x(20) + W / 2, x(36) + W
gate_t, exit_t, out_t = first(20), 0.30, second(36) + 0.02

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="500" viewBox="0 0 1600 500" role="img" aria-labelledby="title desc">
  <title id="title">Layer 20</title>
  <desc id="desc">A hybrid LLM and decision model with a built-in early exit gate. A signal runs through 36 layers: once it exits at layer 20 with a decision, once it runs to the end as a normal LLM.</desc>
  <defs>
    <pattern id="grid" width="36" height="36" patternUnits="userSpaceOnUse"><path d="M36 0H0V36" fill="none" stroke="#141414"/></pattern>
    <radialGradient id="glow"><stop offset="0" stop-color="{HOT}" stop-opacity="0.38"/><stop offset="1" stop-color="{HOT}" stop-opacity="0"/></radialGradient>
  </defs>
  <rect width="1600" height="500" fill="#000"/>
  <rect width="1600" height="500" fill="url(#grid)"/>

  <g font-family="Arial, Helvetica, sans-serif">
    <text x="82" y="224" fill="#eee" font-size="158" font-weight="500" letter-spacing="-7">Layer <tspan fill="{HOT}">20</tspan></text>
    <text x="92" y="302" fill="#c8c8c8" font-size="40" letter-spacing="-0.5">A hybrid LLM and decision model</text>
    <text x="92" y="354" fill="#c8c8c8" font-size="40" letter-spacing="-0.5">with a built-in early exit gate.</text>
  </g>

  <ellipse cx="{cx:.1f}" cy="{MID}" rx="130" ry="190" fill="url(#glow)"/>
  {chr(10).join("  " + b for b in bars).strip()}

  <path d="M{cx:.1f} {TOP + H + 14}V388" stroke="{HOT}" stroke-width="3" fill="none"/>
  <rect x="{gx - 3:.1f}" y="{TOP - 26}" width="{W + 6}" height="{H + 52}" rx="4" fill="{HOT}"/>
  <rect x="{gx - 3:.1f}" y="{TOP - 26}" width="{W + 6}" height="{H + 52}" rx="4" fill="#fff" opacity="0">{pulse([gate_t, second(20)], 0.08, "0.85")}</rect>
  <path d="M{end + 10:.1f} {MID}H{end + 36:.1f}" stroke="#8a8a8a" stroke-width="3" fill="none"/>

  <circle r="7" fill="#fff" cx="{x(1):.1f}" cy="{MID}" opacity="0">
    {anim("cx", [(0, f"{x(1):.1f}"), (first(1), f"{x(1):.1f}"), (gate_t, f"{cx:.1f}"), (exit_t, f"{cx:.1f}"), (0.45, f"{cx:.1f}"), (0.451, f"{x(1):.1f}"), (second(1), f"{x(1):.1f}"), (out_t, f"{end + 36:.1f}"), (1, f"{end + 36:.1f}")])}
    {anim("cy", [(0, f"{MID}"), (gate_t, f"{MID}"), (exit_t, "392"), (0.45, "392"), (0.451, f"{MID}"), (1, f"{MID}")])}
    {anim("opacity", [(0, "0"), (0.03, "1"), (exit_t, "1"), (exit_t + 0.01, "0"), (0.49, "0"), (0.50, "1"), (out_t, "1"), (out_t + 0.01, "0"), (1, "0")])}
  </circle>

  <g font-family="Arial, Helvetica, sans-serif" font-size="30" font-weight="500">
    <text x="{cx:.1f}" y="426" text-anchor="middle" fill="{HOT}">decision</text>
    <text x="{cx:.1f}" y="426" text-anchor="middle" fill="#fff" opacity="0">decision{anim("opacity", [(0, "0"), (exit_t, "0"), (exit_t + 0.02, "1"), (0.44, "1"), (0.48, "0"), (1, "0")])}</text>
    <text x="{end + 46:.1f}" y="{MID + 11}" fill="#9a9a9a">LLM</text>
    <text x="{end + 46:.1f}" y="{MID + 11}" fill="#fff" opacity="0">LLM{anim("opacity", [(0, "0"), (out_t, "0"), (out_t + 0.02, "1"), (0.95, "1"), (0.99, "0"), (1, "0")])}</text>
  </g>
</svg>
'''
(Path(__file__).resolve().parent.parent / "docs" / "layer20-banner.svg").write_text(svg, encoding="utf-8")
