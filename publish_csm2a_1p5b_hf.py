#!/usr/bin/env python3
"""
publish_csm2a_1p5b_hf.py - Publish the final CSM2A-1.5B checkpoint (run 7 stage 5) to Hugging Face.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)
Run on gpupc (logged in as VoidOSS). Staging dir holds the card, source files and prompts; checkpoints sit in smol_exp\cosmic.
Repo: VoidOSS/CSM-V (the former teaser repo, Talmeez 2026-12-06)
"""
import os
from huggingface_hub import HfApi

STAGE = r"C:\Users\User\smol_exp\hf_csm2a"
CK = r"C:\Users\User\smol_exp\cosmic"
NAME = "CSM2A-1.5B-2026-12-06-1731"
REPO = "VoidOSS/CSM-V"


def main():
    api = HfApi()
    api.create_repo(repo_id=REPO, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=os.path.join(STAGE, "README.md"), path_in_repo="README.md", repo_id=REPO, repo_type="model")
    print("CARD_OK", flush=True)
    for root, _, files in os.walk(STAGE):
        for f in files:
            if f == "README.md" and root == STAGE:
                continue
            p = os.path.join(root, f)
            rel = os.path.relpath(p, STAGE).replace("\\", "/")
            api.upload_file(path_or_fileobj=p, path_in_repo=rel, repo_id=REPO, repo_type="model")
    print("SMALL_FILES_OK", flush=True)
    for name, tag in ((NAME + "_cb4.ccosmic-cb", "CB4"), (NAME + ".ccosmic", "FULL")):
        print(f"Uploading {name} ...", flush=True)
        api.upload_file(path_or_fileobj=os.path.join(CK, name), path_in_repo=name, repo_id=REPO, repo_type="model")
        print(f"{tag}_UPLOAD_OK", flush=True)


if __name__ == "__main__":
    main()
