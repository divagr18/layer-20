"""
Train Extension 1 (Multi-Depth Exits k in {28, 36} to complete the 4-exit cascade
{12, 20, 28, 36} + answer Challenge 1: E_20 vs full-depth zero-token E_36) AND
Extension 2 (Latent-Space Deliberation at Layer 20 with R=4 recurrent steps, 0 tokens!)
in ONE single frozen 36-layer pass over train_s1_s2.pt!

Usage:
  python -u scripts/train_depth_and_latent.py --model Qwen/Qwen3-4B --epochs 4 --batch-size 4 --grad-accum 16
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_layer_sweep import (
    PretokDataset,
    calibrate_on_cal_voc,
    compute_auroc,
    extract_fix1a_multi_layer_hidden,
)
from src.exit_module import FastExitModule
from src.prompt_format import collate_pretokenized_batch
from src.voc_losses import fit_temperature_scaling, stage1_loss


@torch.no_grad()
def evaluate_all(backbone, models_map, loader, k_grid, device):
    for _, ek, _ in models_map.values():
        ek.eval()
    stats = {name: {"ok": 0, "n": 0, "err_s": [], "err_y": []} for name in models_map}
    for batch in loader:
        h_by_k = extract_fix1a_multi_layer_hidden(backbone, batch, k_grid, device)
        s_mask = batch["state_mask"].to(device)
        o_tmask = batch["opt_tok_mask"].to(device)
        o_valid = batch["opt_valid_mask"].to(device)
        legal = batch["legal_mask"].to(device)
        targets = batch["target_idx"].to(device)
        is_norm = batch["is_normal_llm"].to(device)
        valid_dec = (legal.sum(-1) >= 2) & (targets >= 0) & (is_norm < 0.5)
        if not valid_dec.any():
            continue

        for name, (k, ek, r_steps) in models_map.items():
            hs, ho = h_by_k[k]
            out = ek(hs, s_mask, ho, o_tmask, o_valid, legal, latent_steps_override=r_steps)
            preds = out.action_probs[valid_dec].argmax(dim=-1)
            ok = preds == targets[valid_dec]
            stats[name]["ok"] += int(ok.sum().item())
            stats[name]["n"] += int(valid_dec.sum().item())
            stats[name]["err_s"].extend((1.0 - out.u_k[valid_dec, 0]).cpu().tolist())
            stats[name]["err_y"].extend((~ok).long().cpu().tolist())

    return {
        name: {
            "acc": round(st["ok"] / max(st["n"], 1), 4),
            "err_auroc": round(compute_auroc(st["err_s"], st["err_y"]), 4),
            "n": st["n"],
        }
        for name, st in stats.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "pretokenized")
    parser.add_argument("--init-k20", type=Path, default=ROOT / "checkpoints" / "stage1_sweep" / "exit_k20.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "extensions")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM

    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device).eval()
    for p in backbone.parameters():
        p.requires_grad = False

    d_model = backbone.config.hidden_size
    k_grid = [20, 28, 36]

    # Extension 1: k=28 and k=36 (full-depth zero-token exit!)
    ek_28 = FastExitModule(d_model=d_model, d_inner=1024, dropout=0.05).to(device=device, dtype=torch.bfloat16)
    ek_36 = FastExitModule(d_model=d_model, d_inner=1024, dropout=0.05).to(device=device, dtype=torch.bfloat16)

    # Extension 2: Layer 20 + Recurrent Latent Deliberation (warm-started from trained exit_k20!)
    ek_lat = FastExitModule(d_model=d_model, d_inner=1024, dropout=0.05, latent_steps=4).to(device=device, dtype=torch.bfloat16)
    if args.init_k20.exists():
        meta = torch.load(args.init_k20, map_location="cpu", weights_only=False)
        ek_lat.load_state_dict(meta["state_dict"], strict=False)
        print(f"Warm-started LatentDeliberation(k=20, R=4) from {args.init_k20}")

    trainable_heads = {"k28": (28, ek_28), "k36": (36, ek_36), "k20_latent": (20, ek_lat)}
    opts = {name: torch.optim.AdamW(mod.parameters(), lr=args.lr, weight_decay=0.01) for name, (_, mod) in trainable_heads.items()}

    train_ds = PretokDataset(torch.load(args.data_dir / "train_s1_s2.pt", weights_only=False))
    cal_ds = PretokDataset(torch.load(args.data_dir / "cal_voc.pt", weights_only=False))
    val_ds = PretokDataset(torch.load(args.data_dir / "val_id.pt", weights_only=False))

    rng = random.Random(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_pretokenized_batch(b, permute_options=True, rng=rng))
    cal_loader = DataLoader(cal_ds, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: collate_pretokenized_batch(b))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: collate_pretokenized_batch(b))

    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheds = {name: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1)) for name, opt in opts.items()}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        for _, mod in trainable_heads.values():
            mod.train()
        running = {name: 0.0 for name in trainable_heads}

        for step, batch in enumerate(train_loader, start=1):
            h_by_k = extract_fix1a_multi_layer_hidden(backbone, batch, k_grid, device)
            s_mask = batch["state_mask"].to(device)
            o_tmask = batch["opt_tok_mask"].to(device)
            o_valid = batch["opt_valid_mask"].to(device)
            legal = batch["legal_mask"].to(device)
            targets = batch["target_idx"].to(device)
            is_norm = batch["is_normal_llm"].to(device)

            for name, (k, mod) in trainable_heads.items():
                hs, ho = h_by_k[k]
                if name == "k20_latent":
                    # Random depth supervision R in {1, 2, 4} so the same recurrent block works at any budget!
                    r_step = rng.choice([1, 2, 4])
                    out = mod(hs, s_mask, ho, o_tmask, o_valid, legal, latent_steps_override=r_step)
                else:
                    out = mod(hs, s_mask, ho, o_tmask, o_valid, legal)
                losses = stage1_loss(out, targets, is_norm, legal, label_smoothing=0.05, mode_weight=0.5)
                (losses["loss"] / args.grad_accum).backward()
                running[name] += float(losses["loss"].item())

                if step % args.grad_accum == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opts[name].step()
                    opts[name].zero_grad(set_to_none=True)
                    scheds[name].step()

        eval_map = {
            "k28": (28, ek_28, None),
            "k36": (36, ek_36, None),
            "k20_lat_R1": (20, ek_lat, 1),
            "k20_lat_R2": (20, ek_lat, 2),
            "k20_lat_R4": (20, ek_lat, 4),
        }
        val_m = evaluate_all(backbone, eval_map, val_loader, k_grid, device)
        print(f"\nEpoch {epoch}/{args.epochs} ({time.time()-t0:.1f}s):")
        for name, m in val_m.items():
            print(f"  {name:12s} | val_id={m}")

    # Calibrate temperatures on cal_voc
    calibrate_on_cal_voc(backbone, {28: ek_28, 36: ek_36}, cal_loader, [28, 36], device)
    calibrate_on_cal_voc(backbone, {20: ek_lat}, cal_loader, [20], device)

    torch.save({"k": 28, "d_model": d_model, "d_inner": 1024, "state_dict": ek_28.state_dict()}, args.out_dir / "exit_k28.pt")
    torch.save({"k": 36, "d_model": d_model, "d_inner": 1024, "state_dict": ek_36.state_dict()}, args.out_dir / "exit_k36.pt")
    torch.save({"k": 20, "d_model": d_model, "d_inner": 1024, "latent_steps": 4, "state_dict": ek_lat.state_dict()}, args.out_dir / "exit_k20_latent.pt")

    final_val = evaluate_all(
        backbone,
        {"k28": (28, ek_28, None), "k36": (36, ek_36, None), "k20_lat_R1": (20, ek_lat, 1), "k20_lat_R2": (20, ek_lat, 2), "k20_lat_R4": (20, ek_lat, 4)},
        val_loader,
        k_grid,
        device,
    )
    (args.out_dir / "extensions_summary.json").write_text(json.dumps(final_val, indent=2), encoding="utf-8")
    print(f"Saved extension checkpoints & summary -> {args.out_dir}")


if __name__ == "__main__":
    main()
