"""
Official Evaluation on Atlan AI Decision Bench (`atlanai/decision-bench`, bench-v4, 1,071 rows).

Strict adherence to Decision Bench public_input allowlist (ONLY `state`, `instructions`,
and presentation-ordered `options`; never gold, rationale, id, title, source, or ask).
Computes official Decision Bench metrics (Accuracy, Wilson 95% CI, 10-bin ECE, Multi-class
Brier score, Log-Loss, per-category & text-only vs. all-rows slices) across:
  - Gate 1 Early Exit E_20 (0 decode tokens, Fix 1A)
  - Multi-Depth Zero-Token Exits (E_12, E_28, E_36) + 4-Depth Adaptive Cascade
  - Stock Qwen3-4B Non-Thinking 1-Token Baseline (scale=0.0)
  - Gate 2 Always-Slow (<think>, scale=1.0)
  - 6-Router Head-to-Head + VoC Fusion (paired bootstrap 95% CI + exact McNemar p-values)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.calibrate_voc import parse_action_letter
from scripts.eval_rigorous import evaluate_six_routers, mcnemar_exact_p, paired_bootstrap_ci
from scripts.train_layer_sweep import extract_fix1a_multi_layer_hidden
from src.exit_module import FastExitModule
from src.fused_model import inject_upper_lora, set_upper_lora_scale
from src.prompt_format import (
    OPTION_LETTERS,
    collate_pretokenized_batch,
    format_slow_options_block,
    format_state_prefix,
    pretokenize_sample,
)


def wilson_95(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    rad = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return [round(max(0.0, center - rad), 4), round(min(1.0, center + rad), 4)]


def compute_calibration_metrics(probs_list: list[list[float]], targets: list[int]) -> dict[str, float]:
    """Exact official Decision Bench calibration metrics: 10-bin ECE, multi-class Brier, Log-Loss."""
    n = len(targets)
    if n == 0:
        return {}
    confs, corrects, briers, log_losses = [], [], [], []
    for probs, gold in zip(probs_list, targets):
        s = sum(probs)
        p = [x / s for x in probs] if s > 0 else [1.0 / len(probs)] * len(probs)
        pred = int(np.argmax(p))
        confs.append(float(p[pred]))
        corrects.append(1 if pred == gold else 0)
        briers.append(sum((p[i] - (1.0 if i == gold else 0.0)) ** 2 for i in range(len(p))))
        log_losses.append(-math.log(max(p[gold], 1e-12)))

    # 10-bin ECE (exact decision_bench/metrics.py formula)
    ece = 0.0
    for b in range(10):
        idx = [i for i, c in enumerate(confs) if min(int(c * 10), 9) == b]
        if idx:
            mean_c = sum(confs[i] for i in idx) / len(idx)
            mean_a = sum(corrects[i] for i in idx) / len(idx)
            ece += (len(idx) / n) * abs(mean_c - mean_a)

    acc = sum(corrects) / n
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "wilson95": wilson_95(sum(corrects), n),
        "ece": round(ece, 4),
        "brier": round(float(np.mean(briers)), 4),
        "log_loss": round(float(np.mean(log_losses)), 4),
    }


def case_to_decision_record(case: dict[str, Any]) -> dict[str, Any]:
    """Strict allowlist mapping of an official bench-v4 case (no gold/rationale/ask leaked)."""
    q = case["questions"][0]
    order = q.get("option_order", list(q["options"].keys()))
    opts_text = []
    for k in order:
        desc = q["options"][k]
        opts_text.append(f"{k}: {desc}" if (desc and desc != k) else str(k))
    gold_idx = order.index(q["gold"])
    state_json = json.dumps(case["state"], ensure_ascii=False)
    state_str = f"Instructions: {q['instructions']}\n\nState:\n{state_json}"
    return {
        "id": case["id"],
        "category": case["category"],
        "task": case["task"],
        "modality": case.get("modality", "text"),
        "has_image": bool(case.get("assets")),
        "state": state_str,
        "options": opts_text,
        "option_keys": order,
        "target_idx": gold_idx,
        "legal_mask": [True] * len(opts_text),
    }


@torch.no_grad()
def eval_stock_1tok_with_probs(
    backbone: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 8,
    max_length: int = 8192,
) -> dict[str, Any]:
    """Stock Qwen3-4B (scale=0.0) non-thinking 1-token decision + calibrated probabilities."""
    set_upper_lora_scale(backbone, 0.0)
    backbone.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in OPTION_LETTERS]
    letter_t = torch.tensor(letter_ids, dtype=torch.long, device=device)

    prompts = []
    for r in records:
        user_msg = (
            f"{format_state_prefix(r['state'])}\n"
            f"{format_slow_options_block(r['options'])}\n"
            "Respond with ONLY the single winning option letter inside <action>X</action>."
        )
        p_txt = tokenizer.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)
        prompts.append(p_txt + "<think>\n\n</think>\n<action>")

    # Measure B=1 latency on first 25 items (after a warmup call, same as Gate 1)
    lats_b1 = []
    warm = tokenizer(prompts[0], return_tensors="pt", add_special_tokens=False).to(device)
    _ = backbone.lm_head(backbone.model(**warm).last_hidden_state[:, -1, :])
    for i in range(min(25, len(prompts))):
        enc1 = tokenizer(prompts[i], return_tensors="pt", truncation=True, max_length=max_length, add_special_tokens=False).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        h_last = backbone.model(**enc1).last_hidden_state[:, -1, :]
        _ = backbone.lm_head(h_last)
        torch.cuda.synchronize()
        lats_b1.append((time.perf_counter() - t0) * 1000.0)

    probs_all: list[list[float]] = []
    ok_all: list[int] = []
    for start in range(0, len(records), batch_size):
        chunk_p = prompts[start : start + batch_size]
        chunk_r = records[start : start + batch_size]
        enc = tokenizer(chunk_p, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        h_last = backbone.model(**enc).last_hidden_state[:, -1, :]
        last_logits = backbone.lm_head(h_last)
        opt_logits = last_logits.index_select(dim=-1, index=letter_t)
        for j, r in enumerate(chunk_r):
            m = len(r["options"])
            p = torch.softmax(opt_logits[j, :m].float(), dim=-1).cpu().tolist()
            probs_all.append(p)
            ok_all.append(1 if int(np.argmax(p)) == r["target_idx"] else 0)
        torch.cuda.empty_cache()

    tokenizer.padding_side = orig_side
    return {
        "probs": probs_all,
        "ok": ok_all,
        "median_b1_ms": round(float(np.median(lats_b1)), 2) if lats_b1 else 0.0,
        "mean_b1_ms": round(float(np.mean(lats_b1)), 2) if lats_b1 else 0.0,
    }


@torch.no_grad()
def run_slow_decisions(
    backbone: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    *,
    gen_batch_size: int = 8,
    max_length: int = 8192,
    max_new_tokens: int = 384,
    instruction: str = "",
) -> tuple[list[int], list[int], list[int]]:
    set_upper_lora_scale(backbone, 1.0)
    backbone.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = []
    for r in records:
        user_msg = f"{format_state_prefix(r['state'])}\n{format_slow_options_block(r['options'])}{instruction}"
        prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True))

    preds, oks, toks = [], [], []
    for start in range(0, len(records), gen_batch_size):
        chunk_p = prompts[start : start + gen_batch_size]
        chunk_r = records[start : start + gen_batch_size]
        enc = tokenizer(chunk_p, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = backbone.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, use_cache=True)
        for j, r in enumerate(chunk_r):
            comp = gen[j, in_len:]
            n_t = int(((comp != tokenizer.eos_token_id) & (comp != tokenizer.pad_token_id)).sum().item())
            txt = tokenizer.decode(comp, skip_special_tokens=True)
            pred = parse_action_letter(txt, len(r["options"]), r["legal_mask"])
            preds.append(pred)
            oks.append(1 if pred == r["target_idx"] else 0)
            toks.append(n_t)
        torch.cuda.empty_cache()
        done = min(start + gen_batch_size, len(records))
        if done % 160 < gen_batch_size or done == len(records):
            print(f"  [Slow DecisionBench {done}/{len(records)}] acc={np.mean(oks):.4f} avg_toks={np.mean(toks):.1f}")

    tokenizer.padding_side = orig_side
    return preds, oks, toks


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--cases", type=Path, default=ROOT / "data" / "decisionbench_v4" / "cases.jsonl")
    parser.add_argument("--exit-ckpt", type=Path, default=ROOT / "checkpoints" / "stage3_calibrated_exit.pt")
    parser.add_argument("--lora-ckpt", type=Path, default=ROOT / "checkpoints" / "stage2_upper_lora.pt")
    parser.add_argument("--sweep-dir", type=Path, default=ROOT / "checkpoints" / "stage1_sweep")
    parser.add_argument("--ext-dir", type=Path, default=ROOT / "checkpoints" / "extensions")
    parser.add_argument("--out-json", type=Path, default=ROOT / "checkpoints" / "decisionbench_v4_report.json")
    parser.add_argument("--gen-batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    raw_cases = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()]
    records = [case_to_decision_record(c) for c in raw_cases]
    print(f"Loaded {len(records)} official DecisionBench v4 cases (text-only={sum(not r['has_image'] for r in records)}, image-rendered={sum(r['has_image'] for r in records)}).")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device).eval()

    lora_meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    split_k = int(lora_meta["split_k"])
    inject_upper_lora(backbone, split_k=split_k, r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    backbone.load_state_dict(lora_meta["lora_state"], strict=False)

    exit_meta = torch.load(args.exit_ckpt, map_location="cpu", weights_only=False)
    ek_main = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(device=device, dtype=torch.bfloat16).eval()
    ek_main.load_state_dict(exit_meta["state_dict"])

    extra_heads: dict[str, tuple[int, FastExitModule]] = {}
    for label, path in [
        ("k12", args.sweep_dir / "exit_k12.pt"),
        ("k28", args.ext_dir / "exit_k28.pt"),
        ("k36", args.ext_dir / "exit_k36.pt"),
    ]:
        if path.exists():
            m = torch.load(path, map_location="cpu", weights_only=False)
            mod = FastExitModule(d_model=m["d_model"], d_inner=m["d_inner"]).to(device=device, dtype=torch.bfloat16).eval()
            mod.load_state_dict(m["state_dict"])
            extra_heads[label] = (int(m["k"]), mod)
    print(f"Loaded extra depth heads: {list(extra_heads.keys())}")

    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
    pretok = []
    for r in records:
        pt = pretokenize_sample(
            encode_fn, r["state"], r["options"],
            legal_mask=r["legal_mask"], target_idx=r["target_idx"],
            is_normal_llm=False,
        )
        pretok.append(pt)

    # Measure Gate 1 (E_20) B=1 latency on first 25 items
    g1_lats = []
    b0 = collate_pretokenized_batch([pretok[0]], permute_options=False)
    h0 = extract_fix1a_multi_layer_hidden(backbone, b0, [split_k], device)[split_k]
    _ = ek_main(h0[0], b0["state_mask"].to(device), h0[1], b0["opt_tok_mask"].to(device), b0["opt_valid_mask"].to(device), b0["legal_mask"].to(device))
    torch.cuda.synchronize()
    for pt in pretok[:25]:
        b1 = collate_pretokenized_batch([pt], permute_options=False)
        sm, otm, ovm, lm = b1["state_mask"].to(device), b1["opt_tok_mask"].to(device), b1["opt_valid_mask"].to(device), b1["legal_mask"].to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hs, ho = extract_fix1a_multi_layer_hidden(backbone, b1, [split_k], device)[split_k]
        _ = ek_main(hs, sm, ho, otm, ovm, lm)
        torch.cuda.synchronize()
        g1_lats.append((time.perf_counter() - t0) * 1000.0)
    print(f"Gate 1 E_20 B=1 latency: median={np.median(g1_lats):.1f} ms, mean={np.mean(g1_lats):.1f} ms")

    # Fast pass across all 1,071 rows (E_20 + E_12/E_28/E_36 in one backbone pass)
    k_needed = sorted({split_k, *(k for k, _ in extra_heads.values())})
    items: list[dict[str, Any]] = []
    fast_probs_all: list[list[float]] = []
    extra_ok: dict[str, list[int]] = {n: [] for n in extra_heads}
    extra_conf: dict[str, list[float]] = {n: [] for n in extra_heads}

    bsz = 4
    for start in range(0, len(pretok), bsz):
        chunk_p = pretok[start : start + bsz]
        chunk_r = records[start : start + bsz]
        batch = collate_pretokenized_batch(chunk_p, permute_options=False)
        h_by_k = extract_fix1a_multi_layer_hidden(backbone, batch, k_needed, device)
        sm = batch["state_mask"].to(device)
        otm = batch["opt_tok_mask"].to(device)
        ovm = batch["opt_valid_mask"].to(device)
        lm = batch["legal_mask"].to(device)

        hs, ho = h_by_k[split_k]
        out = ek_main(hs, sm, ho, otm, ovm, lm)
        for j, r in enumerate(chunk_r):
            m = len(r["options"])
            probs = out.action_probs[j, :m].float().cpu().tolist()
            pred = int(np.argmax(probs))
            fast_probs_all.append(probs)
            items.append({
                "id": r["id"],
                "category": r["category"],
                "task": r["task"],
                "has_image": r["has_image"],
                "target_idx": r["target_idx"],
                "fast_pred": pred,
                "fast_ok": int(pred == r["target_idx"]),
                "mode_prob": float(out.mode_prob[j].item()),
                "voc": float(out.voc_pred[j].item()),
                "top1_p": float(out.u_k[j, 0].item()),
                "margin_12": float(out.u_k[j, 1].item()),
                "norm_entropy": float(out.u_k[j, 2].item()),
                "d_mahal": float(out.u_k[j, 6].item()),
            })

        for name, (ek_k, ek_mod) in extra_heads.items():
            hse, hoe = h_by_k[ek_k]
            oe = ek_mod(hse, sm, hoe, otm, ovm, lm)
            for j, r in enumerate(chunk_r):
                m = len(r["options"])
                ep = int(oe.action_probs[j, :m].argmax().item())
                extra_ok[name].append(int(ep == r["target_idx"]))
                extra_conf[name].append(float(oe.u_k[j, 0].item()))
        torch.cuda.empty_cache()

    print(f"Gate 1 E_20 done: acc={np.mean([x['fast_ok'] for x in items]):.4f} | extra={ {k: round(float(np.mean(v)),4) for k,v in extra_ok.items()} }")

    # Stock Qwen3-4B 1-Token Non-Thinking Baseline
    print("Running Stock Qwen3-4B non-thinking 1-token baseline...")
    st1 = eval_stock_1tok_with_probs(backbone, tokenizer, records, device, batch_size=args.gen_batch_size)
    print(f"Stock 1-tok done: acc={np.mean(st1['ok']):.4f} | B=1 median={st1['median_b1_ms']} ms")

    # Gate 2 Always-Slow (<think>, scale=1.0)
    print("Running Gate 2 Always-Slow (<think>) across all 1,071 rows...")
    slow_preds, slow_ok, slow_toks = run_slow_decisions(backbone, tokenizer, records, device, gen_batch_size=args.gen_batch_size)

    for i, it in enumerate(items):
        it["stock_1tok_ok"] = st1["ok"][i]
        it["slow_pred"] = slow_preds[i]
        it["slow_ok"] = slow_ok[i]
        it["slow_toks"] = slow_toks[i]

    def summarize_subset(idxs: list[int]) -> dict[str, Any]:
        sub_items = [items[i] for i in idxs]
        sub_targets = [items[i]["target_idx"] for i in idxs]
        sub_f_probs = [fast_probs_all[i] for i in idxs]
        sub_s1_probs = [st1["probs"][i] for i in idxs]
        f_ok = [x["fast_ok"] for x in sub_items]
        s_ok = [x["slow_ok"] for x in sub_items]
        st_ok = [x["stock_1tok_ok"] for x in sub_items]
        fus25 = [x["slow_ok"] if x["voc"] > 0.25 else x["fast_ok"] for x in sub_items]
        fus10 = [x["slow_ok"] if x["voc"] > 0.10 else x["fast_ok"] for x in sub_items]

        # 4-depth adaptive cascade
        cascade = {}
        if all(k in extra_ok for k in ("k12", "k28", "k36")):
            for thr in (0.75, 0.85):
                c_ok, exits = [], defaultdict(int)
                for idx in idxs:
                    if extra_conf["k12"][idx] >= thr:
                        c_ok.append(extra_ok["k12"][idx]); exits["L12"] += 1
                    elif items[idx]["top1_p"] >= thr:
                        c_ok.append(items[idx]["fast_ok"]); exits["L20"] += 1
                    elif extra_conf["k28"][idx] >= thr:
                        c_ok.append(extra_ok["k28"][idx]); exits["L28"] += 1
                    elif extra_conf["k36"][idx] >= thr:
                        c_ok.append(extra_ok["k36"][idx]); exits["L36"] += 1
                    else:
                        c_ok.append(items[idx]["slow_ok"]); exits["SLOW_THINK"] += 1
                cascade[f"conf_{thr}"] = {
                    "acc": round(float(np.mean(c_ok)), 4),
                    "wilson95": wilson_95(sum(c_ok), len(c_ok)),
                    "exits": {k: round(v / len(idxs), 4) for k, v in exits.items()},
                }

        return {
            "n": len(idxs),
            "gate1_e20_official_metrics": compute_calibration_metrics(sub_f_probs, sub_targets),
            "stock_1tok_official_metrics": compute_calibration_metrics(sub_s1_probs, sub_targets),
            "always_slow": {
                "accuracy": round(float(np.mean(s_ok)), 4),
                "wilson95": wilson_95(sum(s_ok), len(s_ok)),
                "mean_tokens": round(float(np.mean([x["slow_toks"] for x in sub_items])), 1),
            },
            "extra_depths_acc": {k: round(float(np.mean([extra_ok[k][i] for i in idxs])), 4) for k in extra_ok},
            "fusion_tau025": {
                "accuracy": round(float(np.mean(fus25)), 4),
                "wilson95": wilson_95(sum(fus25), len(fus25)),
                "esc_rate": round(float(np.mean([1 if x["voc"] > 0.25 else 0 for x in sub_items])), 4),
                "vs_slow_boot": paired_bootstrap_ci(fus25, s_ok),
                "vs_slow_mcnemar": mcnemar_exact_p(fus25, s_ok),
                "vs_stock1tok_mcnemar": mcnemar_exact_p(fus25, st_ok),
            },
            "fusion_tau010": {
                "accuracy": round(float(np.mean(fus10)), 4),
                "wilson95": wilson_95(sum(fus10), len(fus10)),
                "esc_rate": round(float(np.mean([1 if x["voc"] > 0.10 else 0 for x in sub_items])), 4),
                "vs_slow_boot": paired_bootstrap_ci(fus10, s_ok),
                "vs_slow_mcnemar": mcnemar_exact_p(fus10, s_ok),
            },
            "six_router_comparison": evaluate_six_routers(sub_items),
            "progressive_4depth_cascade": cascade,
        }

    all_idxs = list(range(len(items)))
    text_idxs = [i for i, x in enumerate(items) if not x["has_image"]]
    by_cat = {}
    for cat in sorted({x["category"] for x in items}):
        c_idxs = [i for i, x in enumerate(items) if x["category"] == cat]
        f_ok = [items[i]["fast_ok"] for i in c_idxs]
        st_ok = [items[i]["stock_1tok_ok"] for i in c_idxs]
        s_ok = [items[i]["slow_ok"] for i in c_idxs]
        fus10 = [items[i]["slow_ok"] if items[i]["voc"] > 0.10 else items[i]["fast_ok"] for i in c_idxs]
        by_cat[cat] = {
            "n": len(c_idxs),
            "e20_fast": round(float(np.mean(f_ok)), 4),
            "stock_1tok": round(float(np.mean(st_ok)), 4),
            "slow": round(float(np.mean(s_ok)), 4),
            "fusion_tau010": round(float(np.mean(fus10)), 4),
            "esc_tau010": round(float(np.mean([1 if items[i]["voc"] > 0.10 else 0 for i in c_idxs])), 4),
        }

    report = {
        "benchmark": "atlanai/decision-bench (bench-v4)",
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "latency_b1_ms": {
            "gate1_e20_median_ms": round(float(np.median(g1_lats)), 2),
            "gate1_e20_mean_ms": round(float(np.mean(g1_lats)), 2),
            "stock_1tok_median_ms": st1["median_b1_ms"],
            "stock_1tok_mean_ms": st1["mean_b1_ms"],
        },
        "all_1071_rows": summarize_subset(all_idxs),
        "text_only_949_rows": summarize_subset(text_idxs),
        "by_category": by_cat,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved official DecisionBench v4 report -> {args.out_json}")
    print("DECISIONBENCH_DONE")


if __name__ == "__main__":
    main()
