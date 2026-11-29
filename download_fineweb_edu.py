"""
Stream 100% REAL educational English articles from HuggingFaceFW/fineweb-edu (sample-10BT)
into clean LF-newline train (120M chars) and unseen val (4M chars) files on gpupc.
"""
import os
from datasets import load_dataset

os.makedirs("../data", exist_ok=True)
train_path = "../data/fineweb_edu_train_120m.txt"
val_path = "../data/fineweb_edu_val_4m.txt"

if os.path.exists(train_path) and os.path.getsize(train_path) > 100_000_000 and os.path.exists(val_path):
    print(f"Already cached: {train_path} & {val_path}")
    raise SystemExit(0)

print("Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...")
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

VAL_TARGET = 4_000_000
TRAIN_TARGET = 120_000_000

val_chars = 0
train_chars = 0
val_docs = 0
train_docs = 0

with open(val_path, "w", encoding="utf-8", newline="\n") as fv, \
     open(train_path, "w", encoding="utf-8", newline="\n") as ft:
    for row in ds:
        txt = row.get("text", "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(txt) < 200:
            continue
        doc = txt + "\n\n"
        if val_chars < VAL_TARGET:
            fv.write(doc)
            val_chars += len(doc)
            val_docs += 1
        elif train_chars < TRAIN_TARGET:
            ft.write(doc)
            train_chars += len(doc)
            train_docs += 1
        else:
            break

print(f"DONE! Val: {val_docs} docs ({val_chars/1e6:.2f}M chars) | Train: {train_docs} docs ({train_chars/1e6:.2f}M chars)")
