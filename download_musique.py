#!/usr/bin/env python3
"""
Download MuSiQue answerable subset.
Saves musique_ans_v1.0_train.jsonl and musique_ans_v1.0_dev.jsonl.

Source: bdsaglam/musique on HuggingFace (mirrors the official StonyBrookNLP release).
Only answerable=True rows are written, matching the musique_ans_v1.0 distribution.
"""
import json, os, sys

_HF_CANDIDATES = ["bdsaglam/musique", "mattercalm/musique"]


def download_via_hf(train_out, dev_out):
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: pip install datasets"); sys.exit(1)

    ds = None
    for hf_id in _HF_CANDIDATES:
        print(f"Trying HuggingFace dataset: {hf_id} ...")
        try:
            ds = load_dataset(hf_id)
            print(f"  Loaded successfully.")
            break
        except Exception as e:
            print(f"  Failed: {str(e)[:100]}")

    if ds is None:
        print("\nCould not download automatically.")
        print("Manual: https://github.com/StonyBrookNLP/musique -> Releases -> musique_ans_v1.0.zip")
        sys.exit(1)

    for split, path in [("train", train_out), ("validation", dev_out)]:
        c = 0
        with open(path, "w", encoding="utf-8") as f:
            for item in ds[split]:
                if not item.get("answerable", True):
                    continue
                f.write(json.dumps(dict(item)) + "\n")
                c += 1
        print(f"  {split}: {c} answerable examples -> {path}")


def verify(train_path, dev_path):
    for path, name in [(train_path, "train"), (dev_path, "dev")]:
        if not os.path.exists(path):
            print(f"WARNING: {path} missing"); continue
        n2 = sum(1 for ln in open(path, encoding="utf-8") if json.loads(ln)["id"].startswith("2hop"))
        total = sum(1 for _ in open(path, encoding="utf-8"))
        print(f"  {name}: {total} total, {n2} 2-hop examples")


if __name__ == "__main__":
    tr, dv = "musique_ans_v1.0_train.jsonl", "musique_ans_v1.0_dev.jsonl"
    if os.path.exists(tr) and os.path.exists(dv):
        print("Files already exist. Verifying..."); verify(tr, dv); sys.exit(0)
    download_via_hf(tr, dv)
    verify(tr, dv)
