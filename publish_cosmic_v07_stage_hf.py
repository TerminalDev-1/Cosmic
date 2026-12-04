#!/usr/bin/env python3
"""
publish_cosmic_v07_stage_hf.py - Publish a Cosmic v0.7 4B stage checkpoint to Hugging Face.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

  python publish_cosmic_v07_stage_hf.py 150 README_v07_150m_hf.md            # card + tokenizer + source + both checkpoints
  python publish_cosmic_v07_stage_hf.py 200 README_v07_200m_hf.md --card-only
Repo: VoidOSS/Cosmic-v0.7-4B-<min>-min
"""
import os
import sys

from huggingface_hub import HfApi

BASE = r"C:\Users\User\smol_exp\cosmic"


def main():
    minutes, card = sys.argv[1], sys.argv[2]
    card_only = "--card-only" in sys.argv
    repo = f"VoidOSS/Cosmic-v0.7-4B-{minutes}-min"
    api = HfApi()
    api.create_repo(repo_id=repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=os.path.join(BASE, card), path_in_repo="README.md", repo_id=repo, repo_type="model")
    print("CARD_OK", flush=True)
    if card_only:
        return
    small = [("cosmic_bpe_6144.cbpe", "cosmic_bpe_6144.cbpe"), ("Cargo.toml", "Cargo.toml"), ("build.rs", "build.rs"),
             ("build_cosmic_gpu.bat", "build_cosmic_gpu.bat"), (os.path.join("cuda", "cosmic_gpu.cu"), "cuda/cosmic_gpu.cu")]
    small += [(os.path.join("src", f), f"src/{f}") for f in os.listdir(os.path.join(BASE, "src")) if f.endswith(".rs")]
    for local, remote in small:
        p = os.path.join(BASE, local)
        if os.path.exists(p):
            api.upload_file(path_or_fileobj=p, path_in_repo=remote, repo_id=repo, repo_type="model")
    print("SMALL_FILES_OK", flush=True)
    for name, tag in ((f"cosmic_v07_4b_omni_{minutes}m_cb4.ccosmic-cb", "CB4"), (f"cosmic_v07_4b_omni_{minutes}m.ccosmic", "FULL")):
        print(f"Uploading {name} ...", flush=True)
        api.upload_file(path_or_fileobj=os.path.join(BASE, name), path_in_repo=name, repo_id=repo, repo_type="model")
        print(f"{tag}_UPLOAD_OK", flush=True)


if __name__ == "__main__":
    main()
