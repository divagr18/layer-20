"""
Gate 2 on DecisionBench, one answer per case, saved so routing can be worked out later without a GPU.

  --variant lora      Gate 2 as shipped
  --variant reversed  same cases with the options in reverse order (does the answer follow the content or the slot?)
  --variant stock     stock Qwen thinking, no LoRA, with a larger token budget
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.calibrate_voc import parse_action_letter
from scripts.eval_decisionbench import case_to_decision_record, run_slow_decisions
from src.fused_model import inject_upper_lora, set_upper_lora_scale
from src.prompt_format import format_slow_options_block, format_state_prefix


# Gate 2 learned its answer format in training; stock Qwen has to be told it.
STOCK_INSTRUCTION = "\nThink it through, then finish with ONLY the single winning option letter inside <action>X</action>."


def reverse_options(r: dict) -> dict:
    n = len(r["options"])
    mask = r["legal_mask"]
    return {**r, "options": r["options"][::-1], "legal_mask": mask[::-1] if mask is not None else None, "target_idx": n - 1 - r["target_idx"]}


@torch.no_grad()
def retry_unread(model, tok, asked, rows, device, args) -> list[dict]:
    """Rerun cases whose answer could not be read. If it still cannot, keep the model's own reasoning, close it,
    and take its most likely legal letter (the same read-out the no-thinking baseline gets)."""
    todo = sorted((i for i, r in enumerate(rows) if r["pred_idx"] < 0), key=lambda i: len(asked[i]["state"]))[: args.limit or None]
    set_upper_lora_scale(model, 0.0 if args.variant == "stock" else 1.0)
    tok.padding_side = "left"
    instruction = STOCK_INSTRUCTION if args.variant == "stock" else ""
    saved = []
    for start in range(0, len(todo), args.batch_size):
        ids = todo[start : start + args.batch_size]
        msgs = [f"{format_state_prefix(asked[i]['state'])}\n{format_slow_options_block(asked[i]['options'])}{instruction}" for i in ids]
        prompts = [tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=8192).to(device)
        gen = model.generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)[:, enc["input_ids"].shape[1] :]
        for j, i in enumerate(ids):
            r, n = asked[i], len(asked[i]["options"])
            text = tok.decode(gen[j], skip_special_tokens=True)
            pred, forced = parse_action_letter(text, n, r["legal_mask"]), False
            if pred < 0:
                forced = True
                full = prompts[j] + text.split("</think>")[0].rstrip() + "\n</think>\n\n<action>"
                fin = tok(full, return_tensors="pt", add_special_tokens=False).to(device)
                logits = model(**fin, logits_to_keep=1).logits[0, -1].float()
                letters = [tok.encode(chr(65 + k), add_special_tokens=False)[0] for k in range(n)]
                legal = r["legal_mask"] or [True] * n
                pred = max((k for k in range(n) if legal[k]), key=lambda k: float(logits[letters[k]]))
            n_tok = int((gen[j] != tok.pad_token_id).sum())
            rows[i] = {**rows[i], "ok": int(pred == r["target_idx"]), "tokens": n_tok, "hit_token_limit": n_tok >= args.max_new_tokens - 1,
                       "pred_idx": n - 1 - pred if args.variant == "reversed" else pred, "forced": forced}
            saved.append({"id": rows[i]["id"], "forced": forced, "text": text})
        print(f"  [retry {len(saved)}/{len(todo)}] forced={sum(x['forced'] for x in saved)} acc={np.mean([rows[i]['ok'] for i in todo[: len(saved)]]):.4f}", flush=True)
        torch.cuda.empty_cache()
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--variant", choices=["lora", "reversed", "stock"], required=True)
    ap.add_argument("--lora-ckpt", type=Path, default=ROOT / "checkpoints" / "stage2_upper_lora.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "gate2_eval")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retry-unread", action="store_true", help="Redo only the unreadable answers in an existing {variant}.json; writes {variant}_full.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    cases = [json.loads(l) for l in (ROOT / "data/decisionbench_v4/cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    records = [case_to_decision_record(c) for c in cases][: args.limit or None]
    asked = [reverse_options(r) for r in records] if args.variant == "reversed" else records

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
    if args.variant != "stock":
        meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
        inject_upper_lora(model, split_k=int(meta["split_k"]), r=int(meta["rank"]), alpha=float(meta["alpha"]), dropout=0.0)
        result = model.load_state_dict(meta["lora_state"], strict=False)
        assert not result.unexpected_keys and not [k for k in result.missing_keys if "lora" in k.lower()], "LoRA weights did not load"
        model.to(device)

    if args.retry_unread:
        out = json.loads((args.out_dir / f"{args.variant}.json").read_text(encoding="utf-8"))
        cases_all = [case_to_decision_record(c) for c in cases]
        asked_all = [reverse_options(r) for r in cases_all] if args.variant == "reversed" else cases_all
        saved = retry_unread(model, tok, asked_all, out["rows"], device, args)
        out.update(accuracy=float(np.mean([r["ok"] for r in out["rows"]])), mean_tokens=float(np.mean([r["tokens"] for r in out["rows"]])),
                   unread=sum(r["pred_idx"] < 0 for r in out["rows"]), forced=sum(r.get("forced", False) for r in out["rows"]))
        (args.out_dir / f"{args.variant}_full.json").write_text(json.dumps(out), encoding="utf-8")
        (args.out_dir / f"{args.variant}_retry_text.jsonl").write_text("\n".join(json.dumps(x) for x in saved), encoding="utf-8")
        print("RETRY_DONE", {k: v for k, v in out.items() if k != "rows"}, flush=True)
        return

    # Similar lengths together: less padding, faster
    order = sorted(range(len(asked)), key=lambda i: len(asked[i]["state"]))
    t0 = time.time()
    preds, oks, toks = run_slow_decisions(model, tok, [asked[i] for i in order], device, gen_batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, instruction=STOCK_INSTRUCTION if args.variant == "stock" else "")
    rows = [None] * len(asked)
    for pos, i in enumerate(order):
        n, p = len(asked[i]["options"]), preds[pos]
        rows[i] = {
            "id": records[i]["id"], "category": records[i]["category"], "n_options": n, "ok": oks[pos], "tokens": toks[pos],
            "pred_idx": (n - 1 - p if args.variant == "reversed" and p >= 0 else p), "hit_token_limit": toks[pos] >= args.max_new_tokens - 1,
        }
    out = {"variant": args.variant, "n": len(rows), "accuracy": float(np.mean(oks)), "mean_tokens": float(np.mean(toks)),
           "hit_token_limit": float(np.mean([r["hit_token_limit"] for r in rows])), "minutes": (time.time() - t0) / 60, "rows": rows}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.variant}.json").write_text(json.dumps(out), encoding="utf-8")
    print("GATE2_DONE", {k: v for k, v in out.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
