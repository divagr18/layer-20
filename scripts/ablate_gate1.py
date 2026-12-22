"""
Controlled Gate 1 ablation. All heads train on the SAME batches in one shared backbone pass:
  k20_fp32_s{42,123,777} : fixed training, 3 init seeds
  k20_bf16_s42           : same, but bf16 head weights (the old behaviour)
  k36_fp32_s42           : full-depth head with the same epoch budget

Then scores every head and the stock 1-token baseline on all splits + DecisionBench,
and times old two-pass (--legacy-root, a checkout of the old code) vs packed vs stock at B=1.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_decisionbench import case_to_decision_record, compute_calibration_metrics, eval_stock_1tok_with_probs
from scripts.eval_rigorous import eval_stock_non_thinking_single_token, mcnemar_exact_p
from scripts.train_layer_sweep import PretokDataset, calibrate_on_cal_voc
from src.cuda_graph_runner import CudaGraphedGate1
from src.exit_module import FastExitModule
from src.packed_prefix import encode_packed_batch
from src.prompt_format import collate_pretokenized_batch, pretokenize_sample
from src.voc_losses import stage1_loss

HEADS = {
    "k20_fp32_s42": (20, torch.float32, 42),
    "k20_fp32_s123": (20, torch.float32, 123),
    "k20_fp32_s777": (20, torch.float32, 777),
    "k20_bf16_s42": (20, torch.bfloat16, 42),
    "k36_fp32_s42": (36, torch.float32, 42),
}


def head_inputs(batch, device):
    return [batch[n].to(device) for n in ("state_mask", "opt_tok_mask", "opt_valid_mask", "legal_mask")]


def run_head(head, hidden, inputs):
    s_mask, o_tok, o_valid, legal = inputs
    return head(hidden[0], s_mask, hidden[1], o_tok, o_valid, legal)


def train(backbone, heads, data_dir, out_dir, args, device, extra=()):
    rows = torch.load(data_dir / "train_s1_s2.pt", weights_only=False)[: args.limit or None]
    ds = PretokDataset(list(rows) + list(extra) * args.extra_repeat)
    rng = random.Random(42)
    torch.manual_seed(42)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_pretokenized_batch(b, permute_options=True, rng=rng))
    opts = {n: torch.optim.AdamW(h.parameters(), lr=args.lr, weight_decay=0.01) for n, h in heads.items()}
    total = math.ceil(len(loader) / args.grad_accum) * args.epochs
    scheds = {n: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=total) for n, o in opts.items()}
    k_grid = sorted({HEADS[n][0] for n in heads})
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        running = dict.fromkeys(heads, 0.0)
        for h in heads.values():
            h.train()
        for step, batch in enumerate(loader, 1):
            hidden = encode_packed_batch(backbone, batch, k_grid, device)
            inputs = head_inputs(batch, device)
            targets, is_norm = batch["target_idx"].to(device), batch["is_normal_llm"].to(device)
            for n, h in heads.items():
                loss = stage1_loss(run_head(h, hidden[HEADS[n][0]], inputs), targets, is_norm, inputs[3])["loss"]
                (loss / args.grad_accum).backward()
                running[n] += loss.detach()
                if step % args.grad_accum == 0 or step == len(loader):
                    torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
                    opts[n].step()
                    opts[n].zero_grad(set_to_none=True)
                    scheds[n].step()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} elapsed {time.time()-t0:.0f}s " + " ".join(f"{n}={float(v)/step:.4f}" for n, v in running.items()), flush=True)
        torch.save({n: h.state_dict() for n, h in heads.items()}, out_dir / "heads_last.pt")
    for h in heads.values():
        h.eval()
    cal = PretokDataset(torch.load(data_dir / "cal_voc.pt", weights_only=False)[: args.limit or None])
    for n, h in heads.items():
        k = HEADS[n][0]
        cal_loader = DataLoader(cal, batch_size=args.batch_size, collate_fn=collate_pretokenized_batch)
        print("temperature", n, calibrate_on_cal_voc(backbone, {k: h}, cal_loader, [k], device), flush=True)
        torch.save({"k": k, "d_model": h.d_model, "d_inner": h.d_inner, "prompt_format": args.prompt_format, "state_dict": h.state_dict()}, out_dir / f"{n}.pt")


@torch.no_grad()
def score(backbone, heads, samples, targets, device):
    k_grid = sorted({HEADS[n][0] for n in heads})
    probs = {n: [None] * len(samples) for n in heads}
    order = sorted(range(len(samples)), key=lambda i: len(samples[i].state_ids))
    for i in range(0, len(order), 8):
        idx = order[i : i + 8]
        batch = collate_pretokenized_batch([samples[j] for j in idx])
        hidden = encode_packed_batch(backbone, batch, k_grid, device)
        inputs = head_inputs(batch, device)
        for n, h in heads.items():
            p = run_head(h, hidden[HEADS[n][0]], inputs).action_probs.float().cpu()
            for r, j in enumerate(idx):
                probs[n][j] = p[r, : len(samples[j].option_ids)].tolist()
    return {n: {"ok": [int(int(np.argmax(p)) == t) for p, t in zip(ps, targets)], "metrics": compute_calibration_metrics(ps, targets), "probs": ps} for n, ps in probs.items()}


@torch.no_grad()
def latency(backbone, head, samples, stock_prompts, tokenizer, legacy, device, n=40):
    picked = list(range(0, len(samples), max(len(samples) // n, 1)))[:n]
    dev_batch = [collate_pretokenized_batch([samples[i]]) for i in picked]

    def old(j):
        run_head(head, legacy(backbone, dev_batch[j], [20], device)[20], head_inputs(dev_batch[j], device))

    def new(j):
        run_head(head, encode_packed_batch(backbone, dev_batch[j], [20], device)[20], head_inputs(dev_batch[j], device))

    enc = [tokenizer(stock_prompts[i], return_tensors="pt", add_special_tokens=False).to(device) for i in picked]

    def stock(j):
        backbone.lm_head(backbone.model(**enc[j], use_cache=False).last_hidden_state[:, -1, :])

    fns = {"old_two_pass": old, "packed": new, "stock_1tok": stock}
    out = {name: [] for name in fns}
    for rep in range(4):  # interleaved; first repetition is warmup
        for j in range(len(picked)):
            for name, fn in fns.items():
                torch.cuda.synchronize()
                t = time.perf_counter()
                fn(j)
                torch.cuda.synchronize()
                if rep:
                    out[name].append((time.perf_counter() - t) * 1000)
    return {k: {"median_ms": round(float(np.median(v)), 2), "p95_ms": round(float(np.percentile(v, 95)), 2)} for k, v in out.items()}


def stock_prompt(tokenizer, r):
    from src.prompt_format import format_slow_options_block, format_state_prefix

    msg = f"{format_state_prefix(r['state'])}\n{format_slow_options_block(r['options'])}\nRespond with ONLY the single winning option letter inside <action>X</action>."
    return tokenizer.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True) + "<think>\n\n</think>\n<action>"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "gate1_ablation")
    ap.add_argument("--legacy-root", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init-from", type=Path, default=None, help="Start from the heads saved in this directory")
    ap.add_argument("--extra-train", type=Path, default=None, help="More decisions (jsonl) mixed into training")
    ap.add_argument("--extra-repeat", type=int, default=8)
    ap.add_argument("--extra-eval", type=Path, nargs="*", default=[], help="More jsonl files to score on")
    ap.add_argument("--score-only", action="store_true", help="Load the saved heads from --out-dir instead of training")
    ap.add_argument("--heads", nargs="+", choices=list(HEADS), default=list(HEADS))
    ap.add_argument("--prompt-format", choices=["raw", "chat"], default="raw")
    ap.add_argument("--pretok-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Smoke test: cap rows per split")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    backbone = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval().requires_grad_(False)

    heads = {}
    for n in args.heads:
        _, dtype, seed = HEADS[n]
        torch.manual_seed(seed)
        heads[n] = FastExitModule(d_model=backbone.config.hidden_size, dropout=0.05).to(device=device, dtype=dtype)
        src = args.out_dir if args.score_only else args.init_from
        if src:
            heads[n].load_state_dict(torch.load(src / f"{n}.pt", map_location="cpu", weights_only=False)["state_dict"])
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    to_sample = lambda r: pretokenize_sample(encode, r["state"], r["options"], legal_mask=r.get("legal_mask"), target_idx=int(r["target_idx"]), prompt_format=args.prompt_format)
    if args.score_only:
        for h in heads.values():
            h.eval()
    else:
        extra = [to_sample(r) for r in read(args.extra_train)[: args.limit or None]] if args.extra_train else []
        train(backbone, heads, args.pretok_dir or args.data / "pretokenized", args.out_dir, args, device, extra)

    # The shipped checkpoint is stored in bf16, so score that conversion too
    HEADS["k20_fp32_s42_saved_bf16"] = HEADS["k20_fp32_s42"]
    ship = FastExitModule(d_model=backbone.config.hidden_size).to(device=device, dtype=torch.bfloat16).eval()
    ship.load_state_dict(heads["k20_fp32_s42"].state_dict())
    heads["k20_fp32_s42_saved_bf16"] = ship

    splits = {s: [r for r in read(args.data / "processed" / f"{s}.jsonl") if not r.get("is_normal_llm") and int(r.get("target_idx", -1)) >= 0] for s in ("val_id", "val_ood_traps", "val_ood_easy")}
    splits["decisionbench"] = [case_to_decision_record(c) for c in read(args.data / "decisionbench_v4" / "cases.jsonl")]
    splits |= {f.stem: read(f) for f in args.extra_eval}

    spec = importlib.util.spec_from_file_location("legacy_sweep", args.legacy_root / "scripts" / "train_layer_sweep.py")
    legacy_mod = importlib.util.module_from_spec(spec)
    sys.modules["legacy_sweep"] = legacy_mod
    spec.loader.exec_module(legacy_mod)

    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "prompt_format": args.prompt_format, "epochs": args.epochs, "splits": {}, "latency_b1": {}}
    for name, rows in splits.items():
        rows = rows[: args.limit or None]
        samples = [to_sample(r) for r in rows]
        targets = [int(r["target_idx"]) for r in rows]
        res = score(backbone, heads, samples, targets, device)
        if name == "decisionbench":
            st = eval_stock_1tok_with_probs(backbone, tok, rows, device)
            stock_ok, stock_metrics = st["ok"], compute_calibration_metrics(st["probs"], targets)
        else:
            stock_ok = eval_stock_non_thinking_single_token(backbone, tok, rows, device)["correct_flags"]
            stock_metrics = {"n": len(rows), "accuracy": round(float(np.mean(stock_ok)), 4)}
        report["splits"][name] = {
            "stock_1tok": stock_metrics,
            "heads": {n: r["metrics"] for n, r in res.items()},
            "mcnemar": {
                **{f"k20_fp32_s42_vs_{o}": mcnemar_exact_p(res["k20_fp32_s42"]["ok"], res[o]["ok"]) for o in ("k20_bf16_s42", "k36_fp32_s42") if o in res},
                "k20_vs_stock": mcnemar_exact_p(res["k20_fp32_s42"]["ok"], stock_ok),
            },
            "correct": {"stock_1tok": stock_ok, **{n: r["ok"] for n, r in res.items()}},
            "probs": {n: [[round(x, 5) for x in p] for p in r["probs"]] for n, r in res.items()},
        }
        if name in ("val_id", "decisionbench"):
            report["latency_b1"][name] = latency(backbone, ship, samples, [stock_prompt(tok, r) for r in rows], tok, legacy_mod.extract_fix1a_multi_layer_hidden, device)
        print(name, json.dumps({k: v for k, v in report["splits"][name].items() if k not in ("correct", "probs")}), report["latency_b1"].get(name), flush=True)
        (args.out_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")

        if name == "val_id":
            fit = [s for s in samples if len(s.state_ids) <= 256 and len(s.option_ids) <= 8 and max(map(len, s.option_ids)) <= 48][:60]
            g1 = CudaGraphedGate1(backbone, ship, 20, device=device)
            eager = [g1.run(s.state_ids, s.option_ids, s.legal_mask) for s in fit]
            try:
                g1.capture()
                graph = [g1.run(s.state_ids, s.option_ids, s.legal_mask) for s in fit]
                report["cuda_graph_gate1"] = {"captured": True, "eager_padded_median_ms": round(float(np.median([r.latency_ms for r in eager])), 2), "graph_median_ms": round(float(np.median([r.latency_ms for r in graph])), 2), "same_choice": float(np.mean([a.action_idx == b.action_idx for a, b in zip(eager, graph)]))}
            except Exception as exc:
                report["cuda_graph_gate1"] = {"captured": False, "error": repr(exc)}
            print(report["cuda_graph_gate1"], flush=True)
            (args.out_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    print("ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
