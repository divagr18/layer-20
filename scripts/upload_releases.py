"""
Package and upload Qwen3-4B-Layer20 weights + model card to Hugging Face
(`divagr1925/Qwen3-4B-Layer20`) and ModelScope (`Spartan1925/Qwen3-4B-Layer20`) repos.

Usage:
  python scripts/upload_releases.py --stage-only
  python scripts/upload_releases.py --hf --public
  python scripts/upload_releases.py --modelscope --public
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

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
  - hybrid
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
  - hybrid
frameworks:
  - pytorch
tasks:
  - text-generation
---
"""

def card_body() -> str:
    """The model card is the GitHub README, pointing at the images uploaded next to it."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blob = "https://github.com/divagr18/layer-20/blob/main/"
    return "\n" + text.replace('src="docs/', 'src="').replace("](src/", f"]({blob}src/").replace("](CITATION.cff)", f"]({blob}CITATION.cff)")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_release() -> Path:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    ext_out = RELEASE_DIR / "extras"
    ext_out.mkdir(parents=True, exist_ok=True)

    new = ROOT / "checkpoints" / "retrained_2026-12-22"
    file_map = {
        ROOT / "checkpoints" / "release_chat" / "exit_k20_chat.pt": RELEASE_DIR / "exit_k20_chat.pt",
        ROOT / "checkpoints" / "release_chat" / "stage2_upper_lora.pt": RELEASE_DIR / "stage2_upper_lora.pt",
        # Repeat trainings behind the reported averages, and the Gate 2 trained on more data (no better)
        new / "gate1_chat_b5" / "k20_fp32_s123.pt": ext_out / "exit_k20_chat_seed123.pt",
        new / "gate1_chat_b5" / "k20_fp32_s777.pt": ext_out / "exit_k20_chat_seed777.pt",
        new / "gate2_b5" / "g2_b5.pt": ext_out / "upper_lora_more_data.pt",
        ROOT / "docs" / "layer20-banner.svg": RELEASE_DIR / "layer20-banner.svg",
        ROOT / "docs" / "demo.gif": RELEASE_DIR / "demo.gif",
        ROOT / "docs" / "gate.png": RELEASE_DIR / "gate.png",
        ROOT / "docs" / "handoff.png": RELEASE_DIR / "handoff.png",
    }

    checksums: dict[str, str] = {}
    for src, dst in file_map.items():
        if not src.exists():
            raise FileNotFoundError(f"Missing release asset: {src}")
        if dst.parent == ext_out and dst.name.startswith("exit_"):
            d = torch.load(src, map_location="cpu", weights_only=False)
            d["state_dict"] = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in d["state_dict"].items()}
            torch.save({**d, "prompt_format": "chat"}, dst)
        else:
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
            "file": "exit_k20_chat.pt",
            "d_model": 2560,
            "d_inner": 1024,
            "params": 28000000,
            "prompt_format": "chat",
            "router": "top2_margin",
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
    (RELEASE_DIR / "README.md").write_text(HF_FRONTMATTER + card_body(), encoding="utf-8")
    print(f"Staged release directory -> {RELEASE_DIR} ({len(file_map) + 2} files)")
    return RELEASE_DIR


def upload_hf(repo_id: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()
    print(f"HF authenticated as: {me['name']}")
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    (RELEASE_DIR / "README.md").write_text(HF_FRONTMATTER + card_body(), encoding="utf-8")
    api.upload_folder(
        folder_path=str(RELEASE_DIR),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update Layer 20 weights, model card and demo",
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

    # create_model leaves an existing repo's visibility alone, so set it explicitly
    from modelscope_hub.api import HubApi as SettingsApi

    SettingsApi(endpoint=os.environ["MODELSCOPE_ENDPOINT"], token=token).update_repo_settings(repo_id, "model", visibility="private" if private else "public")

    # Write ModelScope-flavored frontmatter cleanly before uploading, then restore HF frontmatter
    (RELEASE_DIR / "README.md").write_text(MS_FRONTMATTER + card_body(), encoding="utf-8")
    try:
        api.upload_folder(
            repo_id=repo_id,
            folder_path=str(RELEASE_DIR),
            commit_message="Update Layer 20 weights, model card and demo",
            repo_type="model",
        )
    finally:
        (RELEASE_DIR / "README.md").write_text(HF_FRONTMATTER + card_body(), encoding="utf-8")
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
