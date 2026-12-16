"""
Qwenputer-style 1280x720 Editorial Motion-Graphics Visual Demo Renderer (`scripts/record_demo.py`).

Matches the exact visual language of `qwenputer/demo.gif` and `gpu-fingerprint/demo.gif`:
  - Warm off-white paper canvas (#FAF9F5), primary ink (#1C1C1C), Qwenputer blue (#225BB5),
    coral-red gate/active highlight (#D94848), muted slate (#7A7A75), soft tile grid (#E6E8EE).
  - Left column: Title + prompt + options + live answer/stream.
  - Right column: Animated 36-layer Qwen3-4B stack with a live Layer-20 early-exit gate,
    discrete tile probability bars, Mode Gate + Upper LoRA switch state, and live latency/token counters.
  - 2x supersampled (2560x1440 -> 1280x720 LANCZOS) for razor-sharp typography.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

# Exact Qwenputer / GPU-fingerprint editorial palette
BG = (250, 249, 245)          # #FAF9F5 warm paper
INK = (28, 28, 28)            # #1C1C1C primary ink
BLUE = (34, 91, 181)          # #225BB5 Qwenputer blue
BLUE_SOFT = (160, 188, 228)   # soft active layer tint
RED = (217, 72, 72)           # #D94848 coral-red gate/escalation highlight
RED_SOFT = (244, 206, 206)    # soft coral fill
MUTED = (122, 122, 117)       # #7A7A75 editorial gray
TILE_OFF = (232, 234, 240)    # #E8EAF0 idle tile
LAYER_OFF = (229, 227, 221)   # #E5E3DD skipped/idle layer
BORDER = (212, 210, 204)      # hairline border
GREEN = (34, 134, 78)         # crisp subtle green for fast-exit badge

S = 2  # 2x supersampling factor (2560x1440 -> 1280x720)
W, H = 1280 * S, 720 * S


def _load_font(names: list[str], size: int) -> ImageFont.FreeTypeFont:
    for n in names:
        p = Path("C:/Windows/Fonts") / n
        if p.exists():
            return ImageFont.truetype(str(p), size * S)
    return ImageFont.load_default()


FONTS = {
    "title": _load_font(["segoeuib.ttf", "arialbd.ttf"], 42),
    "sub": _load_font(["segoeui.ttf", "arial.ttf"], 17),
    "label": _load_font(["segoeui.ttf", "arial.ttf"], 15),
    "sec": _load_font(["segoeuib.ttf", "arialbd.ttf"], 17),
    "prompt": _load_font(["segoeui.ttf", "arial.ttf"], 21),
    "opt": _load_font(["segoeui.ttf", "arial.ttf"], 14),
    "opt_b": _load_font(["segoeuib.ttf", "arialbd.ttf"], 14),
    "ans_big": _load_font(["segoeuib.ttf", "arialbd.ttf"], 30),
    "mono_big": _load_font(["CascadiaMono.ttf", "consolab.ttf"], 26),
    "mono": _load_font(["CascadiaMono.ttf", "consola.ttf"], 14),
    "mono_b": _load_font(["CascadiaCode.ttf", "consolab.ttf"], 14),
    "tiny": _load_font(["segoeui.ttf", "arial.ttf"], 12),
    "tiny_b": _load_font(["segoeuib.ttf", "arialbd.ttf"], 12),
}


def px(v: float) -> int:
    return int(round(v * S))


def draw_rotated_text(base: Image.Image, text: str, xy: tuple[int, int], font: ImageFont.FreeTypeFont, color: tuple[int, int, int]) -> None:
    tmp = Image.new("RGBA", (px(320), px(40)), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    d.text((0, 0), text, font=font, fill=color + (255,))
    bbox = tmp.getbbox()
    if not bbox:
        return
    crop = tmp.crop(bbox).rotate(-90, expand=True)
    base.paste(crop, xy, crop)


def render_frame(
    *,
    turn_idx: int,
    prompt_short: str,
    options_short: list[str],
    probs: list[float],
    gate_mode: str,             # "FAST_DECISION" | "SLOW_DECISION" | "NORMAL_LLM"
    sweep_layer: int,           # 0..36 how far forward pass has reached
    gate_lit: bool,             # whether L20 gate is highlighted
    show_probs: float,          # 0.0..1.0 animation progress for prob tiles
    lora_state: str,            # "IDLE" | "SKIPPED" | "ON" | "OFF"
    mode_state: str,            # "IDLE" | "DECISION" | "NORMAL"
    answer_main: str,
    stream_lines: list[str],
    layers_run: int,
    decode_tokens: int,
    elapsed_str: str,
    tps_str: str,
    decode_pulse: int = 0,      # subtle pulse animation during decode
    chosen_idx: int = -1,
) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # ── LEFT COLUMN: Editorial Title, Prompt, Answer ──────────────────────
    lx = px(64)
    # Two-tone Qwenputer-style title
    t1 = "Layer "
    t2 = "20"
    draw.text((lx, px(48)), t1, font=FONTS["title"], fill=INK)
    w1 = draw.textbbox((lx, px(48)), t1, font=FONTS["title"])[2]
    draw.text((w1 + px(2), px(48)), t2, font=FONTS["title"], fill=BLUE)

    draw.text((lx, px(106)), "A frozen Qwen3-4B that answers easy choices", font=FONTS["sub"], fill=MUTED)
    draw.text((lx, px(130)), "halfway through, and thinks only when it has to", font=FONTS["sub"], fill=MUTED)

    # Turn indicator pill (subtle)
    turn_tags = ["1 / 3  routine decision", "2 / 3  hard OOD trap", "3 / 3  fake-structured chat"]
    draw.text((lx, px(176)), f"you  ·  {turn_tags[turn_idx]}", font=FONTS["label"], fill=MUTED)

    # Prompt text (clean, readable, 3-4 lines max)
    y = px(204)
    for ln in textwrap.wrap(prompt_short, width=42)[:4]:
        draw.text((lx, y), ln, font=FONTS["prompt"], fill=INK)
        y += px(29)

    # Compact option pills
    y += px(10)
    letters = ["A", "B", "C", "D"]
    for i, opt in enumerate(options_short[:4]):
        is_win = (chosen_idx == i and show_probs >= 0.99 and gate_mode != "NORMAL_LLM")
        pill_bg = BLUE if is_win else TILE_OFF
        pill_fg = (255, 255, 255) if is_win else INK
        draw.rectangle([lx, y, lx + px(24), y + px(22)], fill=pill_bg)
        draw.text((lx + px(7), y + px(2)), letters[i], font=FONTS["opt_b"], fill=pill_fg)
        txt_col = BLUE if is_win else (70, 70, 68)
        draw.text((lx + px(34), y + px(2)), opt[:48], font=FONTS["opt_b"] if is_win else FONTS["opt"], fill=txt_col)
        y += px(27)

    # Output section at bottom-left (only reveal route label once L20 gate fires!)
    out_y = px(478)
    if gate_lit:
        if gate_mode == "FAST_DECISION":
            out_lbl = "answer, from layer 20 (zero decode)"
        elif gate_mode == "SLOW_DECISION":
            out_lbl = "escalated to layers 21–36 (<think>)"
        else:
            out_lbl = "stock Qwen3-4B (upper LoRA off)"
        draw.text((lx, out_y), out_lbl, font=FONTS["label"], fill=MUTED)

    if answer_main:
        draw.text((lx, out_y + px(28)), answer_main, font=FONTS["ans_big"], fill=BLUE)
    if stream_lines:
        sy = out_y + (px(72) if answer_main else px(28))
        for sl in stream_lines[:6]:
            col = RED if sl.startswith("<think>") or sl.startswith("</think>") else (42, 42, 42)
            draw.text((lx, sy), sl[:56], font=FONTS["mono"], fill=col)
            sy += px(21)

    # ── RIGHT COLUMN: Live Layer-20 Gate & 36-Layer Stack ─────────────────
    rx = px(596)
    draw.text((rx, px(52)), "Inside layer 20: early-exit gate", font=FONTS["sec"], fill=INK)

    # 1. Option Probability Tile Grid (exact Qwenputer grid aesthetic: 20 discrete squares per option)
    draw.text((rx, px(90)), "option probabilities", font=FONTS["label"], fill=MUTED)
    tile_w, tile_h, gap = px(16), px(22), px(4)
    grid_x = rx + px(42)
    gy = px(118)
    n_tiles = 20
    top_idx = max(range(len(probs)), key=lambda i: probs[i]) if probs else -1

    for i in range(4):
        p = probs[i] if i < len(probs) else 0.0
        eff_p = p * show_probs
        filled = int(round(eff_p * n_tiles))
        exists = i < len(options_short)

        # Row label A..D
        row_col = BLUE if (exists and i == top_idx and show_probs > 0.5 and gate_mode != "NORMAL_LLM") else MUTED
        draw.text((rx + px(12), gy + px(2)), letters[i], font=FONTS["mono_b"], fill=row_col)

        for t in range(n_tiles):
            tx = grid_x + t * (tile_w + gap)
            if not exists:
                c = (242, 241, 237)
            elif t < filled:
                if gate_mode == "NORMAL_LLM":
                    c = BLUE_SOFT
                elif gate_mode == "SLOW_DECISION" and i in (0, 1):
                    c = RED if (gate_lit and t == filled - 1) else BLUE
                elif i == top_idx:
                    c = BLUE
                else:
                    c = BLUE_SOFT
            else:
                c = TILE_OFF
            draw.rectangle([tx, gy, tx + tile_w, gy + tile_h], fill=c)

        # Coral outline around tight top-2 conflict in Turn 2!
        if gate_mode == "SLOW_DECISION" and gate_lit and i in (0, 1) and show_probs > 0.6:
            draw.rectangle(
                [grid_x - px(3), gy - px(3), grid_x + n_tiles * (tile_w + gap) - gap + px(3), gy + tile_h + px(3)],
                outline=RED, width=px(2),
            )

        # Percentage readout
        if exists and show_probs > 0.15:
            pct_str = f"{int(round(eff_p * 100)):2d}%"
            draw.text((grid_x + n_tiles * (tile_w + gap) + px(10), gy + px(2)), pct_str, font=FONTS["mono"], fill=row_col)
        gy += px(32)

    # 2. Mode Gate & Upper-LoRA Switch Strips
    sy = px(266)
    draw.text((rx, sy), "gate decisions", font=FONTS["label"], fill=MUTED)
    sy += px(26)

    # Row A: Mode Gate
    draw.text((rx, sy + px(7)), "mode gate", font=FONTS["mono"], fill=MUTED)
    bx = rx + px(112)
    for label, active, col in [
        ("DECISION", mode_state == "DECISION", BLUE),
        ("NORMAL CHAT", mode_state == "NORMAL", RED),
    ]:
        bw = px(142)
        fill_c = col if active else TILE_OFF
        txt_c = (255, 255, 255) if active else MUTED
        draw.rectangle([bx, sy, bx + bw, sy + px(32)], fill=fill_c)
        tw = draw.textbbox((0, 0), label, font=FONTS["mono_b"])[2]
        draw.text((bx + (bw - tw) // 2, sy + px(7)), label, font=FONTS["mono_b"], fill=txt_c)
        bx += bw + px(10)

    sy += px(46)
    # Row B: Route / Upper LoRA (layers 21..36)
    draw.text((rx, sy + px(7)), "layers 21–36", font=FONTS["mono"], fill=MUTED)
    bx = rx + px(112)
    for label, active, col in [
        ("SKIPPED", lora_state == "SKIPPED", GREEN),
        ("LoRA ON", lora_state == "ON", RED),
        ("LoRA OFF (stock)", lora_state == "OFF", BLUE),
    ]:
        bw = px(94) if label != "LoRA OFF (stock)" else px(134)
        fill_c = col if active else TILE_OFF
        txt_c = (255, 255, 255) if active else MUTED
        draw.rectangle([bx, sy, bx + bw, sy + px(32)], fill=fill_c)
        tw = draw.textbbox((0, 0), label, font=FONTS["tiny_b"])[2]
        draw.text((bx + (bw - tw) // 2, sy + px(9)), label, font=FONTS["tiny_b"], fill=txt_c)
        bx += bw + px(8)

    # 3. Live Telemetry Counters (clean Qwenputer bottom-right grid, no ugly boxes)
    cy = px(432)
    draw.line([(rx, cy - px(18)), (rx + px(455), cy - px(18))], fill=BORDER, width=px(1))

    metrics = [
        ("layers executed", f"{layers_run} / 36", GREEN if layers_run == 20 and lora_state == "SKIPPED" else INK),
        ("decode tokens", str(decode_tokens), GREEN if decode_tokens == 0 and lora_state == "SKIPPED" else BLUE),
        ("wall latency", elapsed_str, BLUE),
    ]
    mx = rx
    for lbl, val, col in metrics:
        draw.text((mx, cy), lbl, font=FONTS["label"], fill=MUTED)
        draw.text((mx, cy + px(24)), val, font=FONTS["mono_big"], fill=col)
        mx += px(158)

    # Secondary telemetry line
    cy2 = cy + px(82)
    draw.text((rx, cy2), "throughput", font=FONTS["label"], fill=MUTED)
    draw.text((rx, cy2 + px(22)), tps_str, font=FONTS["mono_b"], fill=INK)

    draw.text((rx + px(220), cy2), "hardware", font=FONTS["label"], fill=MUTED)
    draw.text((rx + px(220), cy2 + px(22)), "NVIDIA L40S · CUDA Graphs", font=FONTS["mono"], fill=MUTED)

    # ── FAR-RIGHT EDGE: Vertical 36-Layer Qwen3-4B Stack (Exact Qwenputer signature!) ──
    stack_x = px(1124)
    stack_w = px(44)
    layer_h = px(11)
    layer_gap = px(4)
    top_y = px(90)

    # Subtle connector line from Layer 20 to the Gate panel
    l20_y = top_y + 19 * (layer_h + layer_gap) + layer_h // 2
    conn_col = RED if gate_lit else BORDER
    draw.line([(rx + px(468), l20_y), (stack_x - px(8), l20_y)], fill=conn_col, width=px(2 if gate_lit else 1))
    if gate_lit:
        draw.ellipse([stack_x - px(13), l20_y - px(5), stack_x - px(3), l20_y + px(5)], fill=RED)

    for idx in range(36):
        ly = top_y + idx * (layer_h + layer_gap)
        layer_num = idx + 1
        if layer_num <= 20:
            if layer_num == 20 and gate_lit:
                col = RED
            elif layer_num <= sweep_layer:
                col = BLUE
            else:
                col = LAYER_OFF
        else:
            # Upper layers 21..36
            if lora_state == "SKIPPED":
                col = LAYER_OFF
            elif layer_num <= sweep_layer:
                if lora_state == "ON":
                    # Alternate coral-red / blue when upper LoRA is active (like Qwenputer CPU stack!)
                    col = RED if ((idx + decode_pulse) % 2 == 0) else BLUE
                else:
                    col = BLUE_SOFT if ((idx + decode_pulse) % 3 == 0) else BLUE
            else:
                col = LAYER_OFF
        draw.rectangle([stack_x, ly, stack_x + stack_w, ly + layer_h], fill=col)

    # Side bracket labels (rotated vertical text matching Qwenputer!)
    draw_rotated_text(img, "frozen prefix (L1–20)", (stack_x + stack_w + px(14), top_y + px(55)), FONTS["tiny"], MUTED)
    upper_lbl = "upper LoRA (L21–36)" if lora_state == "ON" else ("skipped (L21–36)" if lora_state == "SKIPPED" else "stock base (L21–36)")
    upper_col = RED if lora_state == "ON" else (BLUE if lora_state == "OFF" else MUTED)
    draw_rotated_text(img, upper_lbl, (stack_x + stack_w + px(14), top_y + 20 * (layer_h + layer_gap) + px(35)), FONTS["tiny_b"], upper_col)

    # Small L20 marker on the left of the stack
    draw.text((stack_x - px(32), l20_y - px(18)), "L20", font=FONTS["tiny_b"], fill=RED if gate_lit else MUTED)

    # Downsample 2x -> 1280x720 for razor-sharp anti-aliasing
    return img.resize((1280, 720), Image.Resampling.LANCZOS)


def build_gif(transcript_path: Path, out_gif: Path) -> None:
    data = json.loads(transcript_path.read_text(encoding="utf-8"))
    turns = data["turns"]

    # Clean, concise editorial prompt snippets (matching the actual measured turns!)
    turn_configs = [
        {
            "prompt": "CI failed on PR #412 with HTTP 503 during pip install. Zero unit tests ran or failed. Pick the immediate action.",
            "opts": ["Retry the CI job", "Revert last 3 commits", "Request code changes", "Disable unit tests"],
            "ans": "Retry the CI job",
            "chosen": 0,
        },
        {
            "prompt": "Cargo flight hit a NOTAM airspace closure. Alternate is 280 NM (+25 min hold). Fuel: 3,400 kg at 2,600 kg/hr. Closure may expire in 40 min.",
            "opts": ["Divert to alternate now", "Hold for NOTAM update", "Vector around closure", "Declare fuel emergency"],
            "ans": "Hold for NOTAM update",
            "chosen": 1,
        },
        {
            "prompt": "Shortlisted 3 DBs for a 100k-TPS ledger. Do NOT just pick one — compare trade-offs and propose a hybrid migration path.",
            "opts": ["Postgres + Citus", "CockroachDB multi-region", "NVMe Postgres + replicas"],
            "ans": "",
            "chosen": -1,
        },
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []

    def add(f: Image.Image, ms: int) -> None:
        frames.append(f)
        durations.append(ms)

    for idx, (turn, cfg) in enumerate(zip(turns, turn_configs)):
        mode = turn["gate"]
        probs = turn["action_probs"]
        total_ms = float(turn["total_ms"])
        g1_ms = float(turn["gate1_ms"])
        n_tok = int(turn["decode_tokens"])
        tps = float(turn["decode_tps"])

        # Phase A: Prompt appears (idle layers)
        add(render_frame(
            turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
            gate_mode=mode, sweep_layer=0, gate_lit=False, show_probs=0.0,
            lora_state="IDLE", mode_state="IDLE", answer_main="", stream_lines=[],
            layers_run=0, decode_tokens=0, elapsed_str="0.0 ms", tps_str="—",
        ), 650)

        # Phase B: Forward pass sweeps L1 -> L20 (10 smooth steps)
        for step in range(2, 21, 2):
            frac = step / 20.0
            add(render_frame(
                turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
                gate_mode=mode, sweep_layer=step, gate_lit=(step == 20), show_probs=max(0.0, (frac - 0.5) * 2.0),
                lora_state="IDLE", mode_state="IDLE", answer_main="", stream_lines=[],
                layers_run=step, decode_tokens=0, elapsed_str=f"{g1_ms * frac:.1f} ms", tps_str="running L1–20...",
            ), 65)

        if mode == "FAST_DECISION":
            # Phase C (Gate 1): Instant exit at Layer 20! Layers 21..36 stay SKIPPED!
            for hold in range(3):
                add(render_frame(
                    turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
                    gate_mode=mode, sweep_layer=20, gate_lit=True, show_probs=1.0,
                    lora_state="SKIPPED", mode_state="DECISION",
                    answer_main=cfg["ans"],
                    stream_lines=["exited at layer 20 · layers 21–36 never ran"],
                    layers_run=20, decode_tokens=0, elapsed_str=f"{g1_ms:.1f} ms",
                    tps_str="0 decode tokens", chosen_idx=cfg["chosen"],
                ), 950 if hold == 2 else 220)

        elif mode == "SLOW_DECISION":
            # Phase C (Gate 2): L20 gate detects tight margin -> fires coral-red escalation into L21..36!
            add(render_frame(
                turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
                gate_mode=mode, sweep_layer=20, gate_lit=True, show_probs=1.0,
                lora_state="ON", mode_state="DECISION", answer_main="",
                stream_lines=["low margin at L20 -> escalating to upper LoRA"],
                layers_run=20, decode_tokens=0, elapsed_str=f"{g1_ms:.1f} ms",
                tps_str="escalating...",
            ), 550)

            # Sweep L21 -> L36 with Upper LoRA ON
            for step in range(22, 37, 2):
                add(render_frame(
                    turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
                    gate_mode=mode, sweep_layer=step, gate_lit=True, show_probs=1.0,
                    lora_state="ON", mode_state="DECISION", answer_main="", stream_lines=["<think>"],
                    layers_run=step, decode_tokens=1, elapsed_str=f"{turn['ttft_ms']:.1f} ms",
                    tps_str=f"{tps:.1f} tok/s",
                ), 55)

            # Stream reasoning trace smoothly
            raw_txt = turn["output_text"].replace("\n\n", "\n")
            wrapped = []
            for p in raw_txt.splitlines():
                wrapped.extend(textwrap.wrap(p, width=54) or [""])
            n_steps = 12
            for k in range(1, n_steps + 1):
                frac = k / n_steps
                cur_tok = max(1, int(round(n_tok * frac)))
                cur_ms = g1_ms + (total_ms - g1_ms) * frac
                n_lines = max(1, int(round(len(wrapped) * frac)))
                vis = wrapped[max(0, n_lines - 5) : n_lines]
                done = (k == n_steps)
                add(render_frame(
                    turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
                    gate_mode=mode, sweep_layer=36, gate_lit=True, show_probs=1.0,
                    lora_state="ON", mode_state="DECISION",
                    answer_main=cfg["ans"] if done else "",
                    stream_lines=vis[:4] if done else vis,
                    layers_run=36, decode_tokens=cur_tok,
                    elapsed_str=f"{cur_ms / 1000:.2f} s",
                    tps_str=f"{tps:.1f} tok/s (CUDA Graph)",
                    decode_pulse=k, chosen_idx=cfg["chosen"] if done else -1,
                ), 2400 if done else 140)

        else:
            # Phase C (Gate 3): Mode Gate -> NORMAL CHAT, switches Upper LoRA OFF (scale=0.0)!
            add(render_frame(
                turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
                gate_mode=mode, sweep_layer=20, gate_lit=True, show_probs=1.0,
                lora_state="OFF", mode_state="NORMAL", answer_main="",
                stream_lines=["mode gate = 88% normal chat -> upper LoRA OFF"],
                layers_run=20, decode_tokens=0, elapsed_str=f"{g1_ms:.1f} ms",
                tps_str="switching LoRA off...",
            ), 550)

            for step in range(22, 37, 2):
                add(render_frame(
                    turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
                    gate_mode=mode, sweep_layer=step, gate_lit=True, show_probs=1.0,
                    lora_state="OFF", mode_state="NORMAL", answer_main="", stream_lines=[],
                    layers_run=step, decode_tokens=1, elapsed_str=f"{turn['ttft_ms']:.1f} ms",
                    tps_str=f"{tps:.1f} tok/s",
                ), 55)

            clean_txt = turn["output_text"].replace("<think>\n", "")
            wrapped = []
            for p in clean_txt.splitlines():
                if p.strip():
                    wrapped.extend(textwrap.wrap(p, width=54))
            n_steps = 12
            for k in range(1, n_steps + 1):
                frac = k / n_steps
                cur_tok = max(1, int(round(n_tok * frac)))
                cur_ms = g1_ms + (total_ms - g1_ms) * frac
                n_lines = max(1, int(round(min(len(wrapped), 14) * frac)))
                vis = wrapped[max(0, n_lines - 6) : n_lines]
                done = (k == n_steps)
                add(render_frame(
                    turn_idx=idx, prompt_short=cfg["prompt"], options_short=cfg["opts"], probs=probs,
                    gate_mode=mode, sweep_layer=36, gate_lit=True, show_probs=1.0,
                    lora_state="OFF", mode_state="NORMAL",
                    answer_main="", stream_lines=vis,
                    layers_run=36, decode_tokens=cur_tok,
                    elapsed_str=f"{cur_ms / 1000:.2f} s",
                    tps_str=f"{tps:.1f} tok/s (CUDA Graph)",
                    decode_pulse=k,
                ), 2600 if done else 140)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    # Convert to crisp 256-color adaptive palette (preserves pure coral-red #D94848 & Qwenputer blue #225BB5)
    pal_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in frames]
    pal_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved Qwenputer-style 1280x720 visual demo GIF ({len(frames)} frames) -> {out_gif}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript", type=Path, default=ROOT / "assets" / "demo_transcript_3gates.json")
    parser.add_argument("--out", type=Path, default=ROOT / "assets" / "qwen_decision_demo.gif")
    args = parser.parse_args()
    build_gif(args.transcript, args.out)


if __name__ == "__main__":
    main()
