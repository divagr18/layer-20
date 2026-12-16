"""
Package and upload Qwen3-4B-Layer20 weights + model card to PRIVATE Hugging Face
(`divagr1925/Qwen3-4B-Layer20`) and PRIVATE ModelScope (`Spartan1925/Qwen3-4B-Layer20`) repos.

Usage:
  python scripts/upload_releases.py --stage-only
  python scripts/upload_releases.py --hf --private
  python scripts/upload_releases.py --modelscope --private
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = ROOT / "release" / "Qwen3-4B-Layer20"

HF_FRONTMATTER = """---
license: apache-2.0
base_model: Qwen/Qwen3-4B
base_model_relation: adapter
library_name: transformers
pipeline_tag: text-generation
tags:
  - qwen3
  - early-exit
  - decision-model
  - layer-20
  - lora
  - cuda-graphs
---
"""

MS_FRONTMATTER = """---
license: apache-2.0
base_model: Qwen/Qwen3-4B
base_model_relation: adapter
library_name: transformers
pipeline_tag: text-generation
tags:
  - qwen3
  - early-exit
  - decision-model
  - layer-20
  - lora
  - cuda-graphs
frameworks:
  - pytorch
tasks:
  - text-generation
---
"""

CARD_BODY = """
<p align="center">
  <img src="layer20-banner.svg" alt="Layer 20: a frozen Qwen3-4B that answers easy choices halfway through, and thinks only when it has to." width="100%">
</p>

[Code on GitHub](https://github.com/divagr18/layer-20) · [Base model: Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) · Apache-2.0

**Layer 20 turns a frozen Qwen3-4B into a hybrid decision and normal language model using an 83 MB plugin.** Base weights are never modified. A 54 MB read-only side head attached at layer 20 (out of 36) scores any dynamic list of choices with zero decoding; a 29 MB switchable LoRA on layers 20–35 handles hard `<think>` reasoning; and on normal open-ended prompts the gate switches the upper LoRA off so stock Qwen3-4B runs untouched.

<p align="center">
  <img src="demo.gif" alt="Layer 20 live 3-gate demo on NVIDIA L40S." width="100%">
</p>

## Benchmarks

### Internal evaluation (`val_id`, unseen OOD traps, Easy OOD)

| Method | `val_id` (`n=2,406`) | Public-only (`n=1,930`) | `val_ood_traps` (`n=344`) | `val_ood_easy` (`n=159`) | L40S `B=1` latency |
|---|---|---|---|---|---|
| Stock Qwen3-4B 1-tok (non-thinking) | 69.8 | 69.7 | 67.4 | **74.2** | 46.3 ms |
| Early exit `E_36` (full depth, 0 tok) | 67.8 | — | 67.4 | 72.3 | 103.1 ms |
| **Gate 1 `E_20` (layer 20, 0 tok)** | 70.0 | 69.2 | 69.2 | 70.4 | **55.8–60.6 ms** |
| Gate 2 Always-Slow (`<think>`) | 71.4 | 71.8 | 73.3 | 65.4 | 2,496 ms (CG) |
| **Layer 20 Fusion (25% esc)** | **73.0** | **72.8** | 72.1 | 69.8 | ~670 ms avg |
| **Layer 20 Fusion (40% esc)** | **73.3** | — | **75.6** | 67.3 | ~1,030 ms avg |

On full `val_id`, Layer 20 Fusion beats Always-Slow with statistical significance at 25% escalation (`+1.66 pts`, `p = 0.0228`) and 40% escalation (`+1.95 pts`, `p = 0.00112`). Normal-prompt fallback (`scale = 0.0`) is bitwise `torch.equal` (`max_abs_diff = 0.0`) to unmodified stock `Qwen/Qwen3-4B` with `+1.39 ms` TTFT overhead on L40S.

### External zero-shot evaluation: Atlan DecisionBench v4 (`n = 1,071`)

| Model / Path | Accuracy (all 1,071) | Text-only (949) | ECE (10-bin) | Log-Loss | Median latency |
|---|---|---|---|---|---|
| **Gate 1 `E_20` (0 tok)** | 68.0 | 68.0 | **0.055** | **0.827** | **98.0 ms** (A10G) |
| Stock Qwen3-4B 1-tok (non-thinking) | 75.0 | 76.0 | 0.219 | 2.224 | 139.2 ms (A10G) |
| **Margin-routed Fusion (40% esc)** | **76.3** | **76.8** | — | — | — |
| **Gate 2 Always-Slow (`<think>`)** | **78.8** | 78.4 | — | — | — |

<p align="center">
  <img src="exit-timings.png" alt="Measured NVIDIA L40S StaticCache CUDA Graph timings across Gate 1, Gate 2, and Gate 3." width="100%">
</p>

## Quickstart

```bash
git clone https://github.com/divagr18/layer-20 && cd layer-20
pip install -r requirements.txt
hf download divagr1925/Qwen3-4B-Layer20 --local-dir checkpoints
python scripts/demo.py --showcase --cuda-graphs
```

## Model details

| | |
|---|---|
| Base | `Qwen/Qwen3-4B`, base weights frozen and unchanged |
| Primary exit head | `stage3_calibrated_exit.pt` (`28.0M` params, `54 MB` bf16, layer 20 of 36, `T_cal = 0.9531`) |
| Switchable upper LoRA | `stage2_upper_lora.pt` (`14.7M` params, `29 MB` bf16, `r = 16, α = 32`, layers 20–35 only) |
| Optional depth / latent heads | `extensions/exit_k12.pt`, `exit_k28.pt`, `exit_k36.pt`, `exit_k20_latent.pt` |
| Normal fallback | Bitwise `torch.equal` (`0.0` diff) vs stock `Qwen/Qwen3-4B` when `scale = 0.0` |
| CUDA Graphs (L40S `B=1`) | Gate 1 `55.8 ms` (`0` tok) · Gate 2 `56.4 tok/s` (`3.05×`) · Gate 3 `59.6 tok/s` (`2.62×`) |

## Citation

Author: [Divyansh Agrawal](https://orcid.org/0009-0003-0739-2473) (ORCID: [0009-0003-0739-2473](https://orcid.org/0009-0003-0739-2473)).

```bibtex
@misc{agrawal2026layer20_model,
  author    = {Agrawal, Divyansh},
  title     = {{Qwen3-4B-Layer20}},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/divagr1925/Qwen3-4B-Layer20},
  license   = {Apache-2.0},
  note      = {Model artifact on frozen Qwen/Qwen3-4B. Author ORCID: https://orcid.org/0009-0003-0739-2473}
}
```

For the MIT-licensed source code, cite [divagr18/layer-20](https://github.com/divagr18/layer-20).
"""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_release() -> Path:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    ext_out = RELEASE_DIR / "extensions"
    ext_out.mkdir(parents=True, exist_ok=True)

    file_map = {
        ROOT / "checkpoints" / "stage3_calibrated_exit.pt": RELEASE_DIR / "stage3_calibrated_exit.pt",
        ROOT / "checkpoints" / "stage2_upper_lora.pt": RELEASE_DIR / "stage2_upper_lora.pt",
        ROOT / "checkpoints" / "stage1_sweep" / "exit_k12.pt": ext_out / "exit_k12.pt",
        ROOT / "checkpoints" / "extensions" / "exit_k28.pt": ext_out / "exit_k28.pt",
        ROOT / "checkpoints" / "extensions" / "exit_k36.pt": ext_out / "exit_k36.pt",
        ROOT / "checkpoints" / "extensions" / "exit_k20_latent.pt": ext_out / "exit_k20_latent.pt",
        ROOT / "docs" / "layer20-banner.svg": RELEASE_DIR / "layer20-banner.svg",
        ROOT / "docs" / "demo.gif": RELEASE_DIR / "demo.gif",
        ROOT / "docs" / "exit-timings.png": RELEASE_DIR / "exit-timings.png",
    }

    checksums: dict[str, str] = {}
    for src, dst in file_map.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing release asset: {src}")
        shutil.copy2(src, dst)
        rel = dst.relative_to(RELEASE_DIR).as_posix()
        checksums[rel] = sha256_file(dst)

    config = {
        "name": "Qwen3-4B-Layer20",
        "base_model": "Qwen/Qwen3-4B",
        "license": "apache-2.0",
        "split_k": 20,
        "num_hidden_layers": 36,
        "hidden_size": 2560,
        "exit_module": {
            "file": "stage3_calibrated_exit.pt",
            "d_model": 2560,
            "d_inner": 1024,
            "params": 28000000,
            "calibrated_temperature": 0.9531,
            "recommended_zero_shot_router": "top2_margin",
        },
        "upper_lora": {
            "file": "stage2_upper_lora.pt",
            "layers": "20..35",
            "rank": 16,
            "alpha": 32.0,
            "params": 14700000,
            "normal_fallback_scale": 0.0,
            "bitwise_torch_equal_to_base": True,
        },
        "files_sha256": checksums,
    }
    (RELEASE_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (RELEASE_DIR / "README.md").write_text(HF_FRONTMATTER + CARD_BODY, encoding="utf-8")
    print(f"Staged release directory -> {RELEASE_DIR} ({len(file_map) + 2} files)")
    return RELEASE_DIR


def upload_hf(repo_id: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()
    print(f"HF authenticated as: {me['name']}")
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    (RELEASE_DIR / "README.md").write_text(HF_FRONTMATTER + CARD_BODY, encoding="utf-8")
    api.upload_folder(
        folder_path=str(RELEASE_DIR),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Qwen3-4B-Layer20 weights, model card, and visuals",
    )
    print(f"Uploaded to Hugging Face ({'PRIVATE' if private else 'PUBLIC'}): https://huggingface.co/{repo_id}")


def upload_modelscope(repo_id: str, private: bool) -> None:
    os.environ.setdefault("MODELSCOPE_ENDPOINT", "https://www.modelscope.ai")
    from modelscope.hub.api import HubApi
    from modelscope.hub.constants import ModelVisibility

    token = os.environ.get("MODELSCOPE_API_TOKEN") or os.environ.get("MODELSCOPE_API_KEY")
    if not token:
        env_p = ROOT / ".env"
        if env_p.exists():
            for ln in env_p.read_text(encoding="utf-8").splitlines():
                if ln.startswith("MODELSCOPE_API_KEY="):
                    token = ln.split("=", 1)[1].strip().strip('"').strip("'")
    if not token:
        raise RuntimeError("Set MODELSCOPE_API_TOKEN or MODELSCOPE_API_KEY before uploading to ModelScope.")

    api = HubApi()
    api.login(token)
    vis = ModelVisibility.PRIVATE if private else ModelVisibility.PUBLIC
    try:
        api.create_model(model_id=repo_id, visibility=vis, license="Apache License 2.0", chinese_name="Qwen3-4B-Layer20")
    except Exception as exc:
        print(f"create_model note (may already exist): {exc}")

    # Write ModelScope-flavored frontmatter cleanly before uploading, then restore HF frontmatter
    (RELEASE_DIR / "README.md").write_text(MS_FRONTMATTER + CARD_BODY, encoding="utf-8")
    try:
        api.upload_folder(
            repo_id=repo_id,
            folder_path=str(RELEASE_DIR),
            commit_message="Upload Qwen3-4B-Layer20 weights, model card, and visuals",
            repo_type="model",
        )
    finally:
        (RELEASE_DIR / "README.md").write_text(HF_FRONTMATTER + CARD_BODY, encoding="utf-8")
    print(f"Uploaded to ModelScope ({'PRIVATE' if private else 'PUBLIC'}): https://www.modelscope.ai/models/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--hf", action="store_true")
    parser.add_argument("--hf-repo", default="divagr1925/Qwen3-4B-Layer20")
    parser.add_argument("--modelscope", action="store_true")
    parser.add_argument("--ms-repo", default="Spartan1925/Qwen3-4B-Layer20")
    parser.add_argument("--public", action="store_true", help="Default is PRIVATE")
    args = parser.parse_args()

    stage_release()
    if args.stage_only:
        return
    private = not args.public
    if args.hf:
        upload_hf(args.hf_repo, private=private)
    if args.modelscope:
        upload_modelscope(args.ms_repo, private=private)


if __name__ == "__main__":
    main()
