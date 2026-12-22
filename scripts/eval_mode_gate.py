"""
Does Gate 1 still tell decisions apart from ordinary requests?

The hard part is ordinary requests that arrive with an options list ("compare these three"), so those are
reported separately from plain chat, where having no options already gives the answer away.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_decisionbench import case_to_decision_record
from src.exit_module import FastExitModule
from src.packed_prefix import encode_packed_batch
from src.prompt_format import collate_pretokenized_batch, pretokenize_sample


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    neg = np.sort(neg)
    return float((np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean() / (2 * len(neg)))


def groups() -> dict[str, list[dict]]:
    val, ood = read(ROOT / "data/processed/val_id.jsonl"), read(ROOT / "data/processed/val_ood_traps.jsonl")
    normal = lambda r: bool(r.get("is_normal_llm"))
    return {
        "chat_no_options": read(ROOT / "data/processed/val_normal_llm.jsonl") + [r for r in val if normal(r) and not r["options"]],
        "chat_with_options": [r for r in val if normal(r) and r["options"]],
        "chat_with_options_unseen_domain": [r for r in ood if normal(r)],
        "decision": [r for r in val if not normal(r)],
        "decision_unseen_domain": [r for r in ood if not normal(r)],
        "decisionbench": [case_to_decision_record(c) for c in read(ROOT / "data/decisionbench_v4/cases.jsonl")],
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=Path, nargs="+", required=True)
    ap.add_argument("--prompt-format", choices=("raw", "chat"), default="chat")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16).to(device).eval()
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    heads = {}
    for p in args.heads:
        d = torch.load(p, map_location="cpu", weights_only=False)
        h = FastExitModule(d_model=d["d_model"], d_inner=d["d_inner"]).to(device, torch.bfloat16).eval()
        h.load_state_dict(d["state_dict"])
        heads[p.stem] = (int(d["k"]), h)

    scores: dict[str, dict[str, list[float]]] = {n: {} for n in heads}
    for g, recs in groups().items():
        recs = recs[: args.limit or None]
        s = [pretokenize_sample(encode, r["state"], r["options"] or None, legal_mask=r.get("legal_mask") or None, target_idx=int(r["target_idx"]), is_normal_llm=bool(r.get("is_normal_llm")), prompt_format=args.prompt_format) for r in recs]
        order = sorted(range(len(s)), key=lambda i: len(s[i].state_ids))
        got = {n: [0.0] * len(s) for n in heads}
        for a in range(0, len(order), args.batch_size):
            idx = order[a : a + args.batch_size]
            b = collate_pretokenized_batch([s[i] for i in idx], permute_options=False)
            hidden = encode_packed_batch(model, b, sorted({k for k, _ in heads.values()}), device)
            m = [b[n].to(device) for n in ("state_mask", "opt_tok_mask", "opt_valid_mask", "legal_mask")]
            for n, (k, h) in heads.items():
                h_s, h_o = hidden[k]
                for i, p in zip(idx, h(h_s, m[0], h_o, m[1], m[2], m[3]).mode_prob.float().tolist()):
                    got[n][i] = p
        for n in heads:
            scores[n][g] = got[n]
        print("scored", g, len(s), flush=True)

    report = {}
    for n, g in scores.items():
        g = {k: np.array(v) for k, v in g.items()}
        report[n] = {
            "sent_to_right_place": {k: {"n": len(v), "rate": round(float(((v > 0.5) if k.startswith("chat") else (v <= 0.5)).mean()), 4)} for k, v in g.items()},
            "auroc_with_options": round(auroc(g["chat_with_options"], g["decision"]), 4),
            "auroc_with_options_unseen_domain": round(auroc(g["chat_with_options_unseen_domain"], g["decision_unseen_domain"]), 4),
        }
        print("MODE", n, json.dumps(report[n]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": report, "scores": scores}))
    print("MODE_DONE")


if __name__ == "__main__":
    main()
