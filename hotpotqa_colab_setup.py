"""
Run this file once at the top of your Colab session.
It mounts Drive, copies files, installs packages, and verifies the GPU.

Usage in Colab:
    !python hotpotqa_colab_setup.py
OR paste each cell individually (see comments below).
"""

# ============================================================
# CELL 1 — Mount Google Drive
# ============================================================
from google.colab import drive
drive.mount("/content/drive")

# ============================================================
# CELL 2 — Copy script to /content/
# ============================================================
import shutil

DRIVE_DIR = "/content/drive/MyDrive/421-Project"

shutil.copy(f"{DRIVE_DIR}/hotpotqa_baselines.py", "/content/hotpotqa_baselines.py")
print("Copied hotpotqa_baselines.py")

# NOTE: HotpotQA is loaded directly from HuggingFace inside the script —
# no need to upload any JSONL files.  Internet access is on by default in Colab.

# ============================================================
# CELL 3 — Install packages
# ============================================================
import subprocess
subprocess.run([
    "pip", "install", "-q",
    "transformers>=4.30.0",
    "accelerate>=0.26.0",
    "rank-bm25>=0.2.2",
    "datasets>=3.0.0",
], check=True)
print("Packages installed.")

# ============================================================
# CELL 4 — Verify GPU
# ============================================================
import torch
assert torch.cuda.is_available(), "No GPU found — change runtime to GPU!"
print(f"GPU ready: {torch.cuda.get_device_name(0)}")
