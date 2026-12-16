"""
Stage 1 (AWS g6e.xlarge, 1x L40S 48GB): Simultaneous 4-Layer Parallel Sweep & E_k Training.

Runs ONE shared frozen forward pass through layers `0 .. max(k_grid)-1` under
`torch.no_grad()` implementing Fix 1A (shared `<STATE>` KV prefix + parallel
independent option encoding at identical RoPE positions) and trains 4 parallel
`FastExitModule` heads simultaneously at k in {8, 12, 16, 20}!

Post-Stage-1 Calibration (strictly on held-out `cal_voc`):
  - Fits scalar calibration temperature T_cal for each k.
  - Fits & freezes Mahalanobis OOD buffers (mu_dec, Sigma_dec^-1) for each k.
  - Evaluates ID accuracy, Mode Gate AUROC, and OOD trap uncertainty AUROC to select k*.

Usage:
  python scripts/train_layer_sweep.py --model Qwen/Qwen3-4B --k-grid 8 12 16 20 --epochs 6
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.exit_module import FastExitModule
from src.prompt_format import PretokenizedSample, collate_pretokenized_batch
from src.voc_losses import fit_temperature_scaling, stage1_loss


class PretokDataset(Dataset):
    def __init__(self, samples: list[PretokenizedSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> PretokenizedSample:
        return self.samples[idx]


def compute_auroc(scores: list[float], labels: list[int]) -> float:
    """Dependency-free exact ROC-AUC via rank statistic."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    for rank, (_, y) in enumerate(pairs, start=1):
        if y == 1:
            rank_sum += rank
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _get_kv_from_cache(cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compatibility helper across transformers 4.x and 5.x DynamicCache APIs."""
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer = cache.layers[layer_idx]
        if hasattr(layer, "keys") and hasattr(layer, "values"):
            return layer.keys, layer.values
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    kv = cache[layer_idx]
    return kv[0], kv[1]


@torch.no_grad()
def extract_fix1a_multi_layer_hidden(
    backbone: nn.Module,
    batch: dict[str, Any],
    k_grid: list[int],
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor | None]]:
    """
    Single frozen forward pass through layers `0 .. max(k_grid)-1` returning
    Fix 1A (H_state_k, H_opts_k) for every candidate split layer k in k_grid!

    Each option m attends strictly to its own sample's `<STATE>` KV prefix + itself
    at identical RoPE positions [T_s, T_s + L_m) -> exact permutation equivariance.
    """
    from transformers.cache_utils import DynamicCache

    model = backbone.model
    max_k = max(k_grid)
    k_set = set(k_grid)

    state_ids = batch["state_ids"].to(device)
    state_mask = batch["state_mask"].to(device)
    opt_ids = batch["opt_ids"].to(device)            # [B, M, L]
    opt_tok_mask = batch["opt_tok_mask"].to(device)  # [B, M, L]
    opt_valid = batch["opt_valid_mask"].to(device)   # [B, M]

    bsz, t_s = state_ids.shape
    m_max = opt_ids.shape[1]
    l_max = opt_ids.shape[2] if m_max > 0 else 0

    # 1. Shared <STATE> prefill across layers 0 .. max_k - 1
    h_state = model.embed_tokens(state_ids)
    pos_s = torch.arange(t_s, device=device).unsqueeze(0).expand(bsz, -1)
    pos_emb_s = model.rotary_emb(h_state, pos_s)
    cache_pos_s = torch.arange(t_s, device=device)

    dtype = h_state.dtype
    q_idx = torch.arange(t_s, device=device).unsqueeze(1)
    k_idx = torch.arange(t_s, device=device).unsqueeze(0)
    mask_s = torch.zeros((bsz, 1, t_s, t_s), dtype=dtype, device=device)
    mask_s = mask_s.masked_fill(~(k_idx <= q_idx)[None, None, :, :], torch.finfo(dtype).min)
    mask_s = mask_s.masked_fill(~state_mask[:, None, None, :], torch.finfo(dtype).min)

    state_kv = DynamicCache()
    h_state_by_k: dict[int, torch.Tensor] = {}

    for layer_idx in range(max_k):
        out = model.layers[layer_idx](
            h_state,
            attention_mask=mask_s,
            position_ids=pos_s,
            past_key_values=state_kv,
            use_cache=True,
            cache_position=cache_pos_s,
            position_embeddings=pos_emb_s,
        )
        h_state = out[0] if isinstance(out, tuple) else out
        if (layer_idx + 1) in k_set:
            h_state_by_k[layer_idx + 1] = h_state

    if m_max == 0 or l_max == 0 or not opt_valid.any():
        return {k: (h_state_by_k[k], None) for k in k_grid}

    # 2. Parallel option encoding (flattened over active (b, m) pairs)
    flat_b, flat_m = torch.where(opt_valid)
    n_active = flat_b.shape[0]
    flat_opt_ids = opt_ids[flat_b, flat_m]          # [N_act, L]
    flat_opt_mask = opt_tok_mask[flat_b, flat_m]    # [N_act, L]
    flat_state_mask = state_mask[flat_b]            # [N_act, T_s]

    h_opt = model.embed_tokens(flat_opt_ids)
    # Identical RoPE positions [T_s, T_s + L) for every option regardless of slot m!
    pos_o = torch.arange(t_s, t_s + l_max, device=device).unsqueeze(0).expand(n_active, -1)
    pos_emb_o = model.rotary_emb(h_opt, pos_o)
    cache_pos_o = torch.arange(t_s, t_s + l_max, device=device)

    # Causal mask over [state (T_s) | option (L)]
    q_o = torch.arange(l_max, device=device).unsqueeze(1) + t_s
    k_o = torch.arange(t_s + l_max, device=device).unsqueeze(0)
    mask_o = torch.zeros((n_active, 1, l_max, t_s + l_max), dtype=dtype, device=device)
    mask_o = mask_o.masked_fill(~(k_o <= q_o)[None, None, :, :], torch.finfo(dtype).min)
    combined_pad = torch.cat([flat_state_mask, flat_opt_mask], dim=1)
    mask_o = mask_o.masked_fill(~combined_pad[:, None, None, :], torch.finfo(dtype).min)

    h_opts_by_k: dict[int, torch.Tensor] = {}
    for layer_idx in range(max_k):
        # Build per-layer read-only KV cache sliced to flat_b
        layer_kv = DynamicCache()
        k_past, v_past = _get_kv_from_cache(state_kv, layer_idx)
        layer_kv.update(k_past[flat_b].contiguous(), v_past[flat_b].contiguous(), layer_idx)
        out = model.layers[layer_idx](
            h_opt,
            attention_mask=mask_o,
            position_ids=pos_o,
            past_key_values=layer_kv,
            use_cache=True,
            cache_position=cache_pos_o,
            position_embeddings=pos_emb_o,
        )
        h_opt = out[0] if isinstance(out, tuple) else out
        if (layer_idx + 1) in k_set:
            packed = h_opt.new_zeros((bsz, m_max, l_max, h_opt.shape[-1]))
            packed[flat_b, flat_m] = h_opt
            h_opts_by_k[layer_idx + 1] = packed

    return {k: (h_state_by_k[k], h_opts_by_k[k]) for k in k_grid}


@torch.no_grad()
def evaluate_layer_heads(
    backbone: nn.Module,
    heads: dict[int, FastExitModule],
    loader: DataLoader,
    k_grid: list[int],
    device: torch.device,
) -> dict[int, dict[str, float]]:
    for ek in heads.values():
        ek.eval()

    stats = {
        k: {
            "dec_correct": 0,
            "dec_total": 0,
            "mode_scores": [],
            "mode_labels": [],
            "err_scores": [],
            "err_labels": [],
        }
        for k in k_grid
    }
    for batch in loader:
        hidden_by_k = extract_fix1a_multi_layer_hidden(backbone, batch, k_grid, device)
        s_mask = batch["state_mask"].to(device)
        o_tmask = batch["opt_tok_mask"].to(device)
        o_valid = batch["opt_valid_mask"].to(device)
        legal = batch["legal_mask"].to(device)
        targets = batch["target_idx"].to(device)
        is_norm = batch["is_normal_llm"].to(device)

        for k in k_grid:
            h_s, h_o = hidden_by_k[k]
            out = heads[k](h_s, s_mask, h_o, o_tmask, o_valid, legal)

            st = stats[k]
            st["mode_scores"].extend(out.mode_prob.float().cpu().tolist())
            st["mode_labels"].extend((is_norm > 0.5).long().cpu().tolist())

            valid_dec = (legal.sum(-1) >= 2) & (targets >= 0) & (is_norm < 0.5)
            if valid_dec.any():
                preds = out.action_probs[valid_dec].argmax(dim=-1)
                t_v = targets[valid_dec]
                correct = preds == t_v
                st["dec_correct"] += int(correct.sum().item())
                st["dec_total"] += int(valid_dec.sum().item())
                # Uncertainty score for error/trap detection: 1 - top1_prob
                err_score = (1.0 - out.u_k[valid_dec, 0]).cpu().tolist()
                err_lbl = (~correct).long().cpu().tolist()
                st["err_scores"].extend(err_score)
                st["err_labels"].extend(err_lbl)

    report: dict[int, dict[str, float]] = {}
    for k, st in stats.items():
        acc = st["dec_correct"] / max(st["dec_total"], 1)
        report[k] = {
            "decision_acc": round(acc, 4),
            "mode_auroc": round(compute_auroc(st["mode_scores"], st["mode_labels"]), 4),
            "error_detect_auroc": round(compute_auroc(st["err_scores"], st["err_labels"]), 4),
            "n_decisions": st["dec_total"],
        }
    return report


@torch.no_grad()
def calibrate_on_cal_voc(
    backbone: nn.Module,
    heads: dict[int, FastExitModule],
    cal_loader: DataLoader,
    k_grid: list[int],
    device: torch.device,
) -> dict[int, float]:
    """Fit scalar T_cal and frozen Mahalanobis OOD buffers strictly on held-out cal_voc."""
    for ek in heads.values():
        ek.eval()

    raw_logits_buf = {k: [] for k in k_grid}
    legal_buf = {k: [] for k in k_grid}
    targets_buf = {k: [] for k in k_grid}
    h_ctx_buf = {k: [] for k in k_grid}

    max_m_global = 0
    for batch in cal_loader:
        hidden_by_k = extract_fix1a_multi_layer_hidden(backbone, batch, k_grid, device)
        s_mask = batch["state_mask"].to(device)
        o_tmask = batch["opt_tok_mask"].to(device)
        o_valid = batch["opt_valid_mask"].to(device)
        legal = batch["legal_mask"].to(device)
        targets = batch["target_idx"].to(device)
        max_m_global = max(max_m_global, legal.shape[1])

        for k in k_grid:
            h_s, h_o = hidden_by_k[k]
            out = heads[k](h_s, s_mask, h_o, o_tmask, o_valid, legal)
            raw_logits_buf[k].append(out.raw_action_logits.float().cpu())
            legal_buf[k].append(legal.cpu())
            targets_buf[k].append(targets.cpu())
            h_ctx_buf[k].append(out.h_ctx.float().cpu())

    temps: dict[int, float] = {}
    for k in k_grid:
        # Pad batches to uniform max_m_global before concatenation
        padded_logits = []
        padded_legal = []
        for lg, lm in zip(raw_logits_buf[k], legal_buf[k]):
            pad = max_m_global - lg.shape[1]
            if pad > 0:
                lg = nn.functional.pad(lg, (0, pad), value=0.0)
                lm = nn.functional.pad(lm, (0, pad), value=False)
            padded_logits.append(lg)
            padded_legal.append(lm)

        all_logits = torch.cat(padded_logits, dim=0)
        all_legal = torch.cat(padded_legal, dim=0)
        all_targets = torch.cat(targets_buf[k], dim=0)
        all_h_ctx = torch.cat(h_ctx_buf[k], dim=0)

        t_cal = fit_temperature_scaling(all_logits, all_legal, all_targets)
        heads[k].temperature.fill_(t_cal)
        heads[k].fit_mahalanobis(all_h_ctx, reg=1e-2)
        temps[k] = round(t_cal, 4)
    return temps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "pretokenized")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "stage1_sweep")
    parser.add_argument("--k-grid", type=int, nargs="+", default=[8, 12, 16, 20])
    parser.add_argument("--d-inner", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM

    print(f"Loading frozen backbone {args.model} in BF16 (low_cpu_mem_usage=True)...")
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    d_model = backbone.config.hidden_size
    heads = {
        k: FastExitModule(d_model=d_model, d_inner=args.d_inner, d_proj=512, n_ctx_queries=4, n_heads=8, dropout=0.05)
        .to(device=device, dtype=torch.bfloat16)
        for k in args.k_grid
    }
    opts = {
        k: torch.optim.AdamW(heads[k].parameters(), lr=args.lr, weight_decay=0.01)
        for k in args.k_grid
    }

    train_ds = PretokDataset(torch.load(args.data_dir / "train_s1_s2.pt", weights_only=False))
    cal_ds = PretokDataset(torch.load(args.data_dir / "cal_voc.pt", weights_only=False))
    val_ds = PretokDataset(torch.load(args.data_dir / "val_id.pt", weights_only=False))

    rng = random.Random(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_pretokenized_batch(b, permute_options=True, rng=rng),
    )
    cal_loader = DataLoader(
        cal_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_pretokenized_batch(b, permute_options=False),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_pretokenized_batch(b, permute_options=False),
    )

    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheds = {
        k: torch.optim.lr_scheduler.CosineAnnealingLR(opts[k], T_max=max(total_steps, 1))
        for k in args.k_grid
    }

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        for ek in heads.values():
            ek.train()
        running = {k: 0.0 for k in args.k_grid}

        for step, batch in enumerate(train_loader, start=1):
            hidden_by_k = extract_fix1a_multi_layer_hidden(backbone, batch, args.k_grid, device)
            s_mask = batch["state_mask"].to(device)
            o_tmask = batch["opt_tok_mask"].to(device)
            o_valid = batch["opt_valid_mask"].to(device)
            legal = batch["legal_mask"].to(device)
            targets = batch["target_idx"].to(device)
            is_norm = batch["is_normal_llm"].to(device)

            for k in args.k_grid:
                h_s, h_o = hidden_by_k[k]
                out = heads[k](h_s, s_mask, h_o, o_tmask, o_valid, legal)
                losses = stage1_loss(out, targets, is_norm, legal, label_smoothing=0.05, mode_weight=0.5)
                (losses["loss"] / args.grad_accum).backward()
                running[k] += float(losses["loss"].item())

                if step % args.grad_accum == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(heads[k].parameters(), 1.0)
                    opts[k].step()
                    opts[k].zero_grad(set_to_none=True)
                    scheds[k].step()

        val_metrics = evaluate_layer_heads(backbone, heads, val_loader, args.k_grid, device)
        dt = time.time() - t0
        print(f"\nEpoch {epoch}/{args.epochs} ({dt:.1f}s):")
        for k in args.k_grid:
            avg_l = running[k] / max(len(train_loader), 1)
            print(f"  k={k:2d} | train_loss={avg_l:.4f} | val_id={val_metrics[k]}")

    print("\nFitting T_cal and frozen Mahalanobis OOD stats on held-out cal_voc...")
    temps = calibrate_on_cal_voc(backbone, heads, cal_loader, args.k_grid, device)
    final_val = evaluate_layer_heads(backbone, heads, val_loader, args.k_grid, device)

    summary = {"model": args.model, "k_grid": args.k_grid, "temperatures": temps, "val_id": final_val}
    for k in args.k_grid:
        ckpt_path = args.out_dir / f"exit_k{k}.pt"
        torch.save({"k": k, "d_model": d_model, "d_inner": args.d_inner, "state_dict": heads[k].state_dict()}, ckpt_path)
    (args.out_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved sweep summary and checkpoints to {args.out_dir}")


if __name__ == "__main__":
    main()
