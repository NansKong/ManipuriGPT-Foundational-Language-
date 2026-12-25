"""Dataset Miner Audit & Verification Utility."""
import json
from pathlib import Path
from collections import Counter

RAW_PATH = Path("d:/ManipuriGPT/datasets/sft/raw/sft_mined_30k_raw.jsonl")

if RAW_PATH.exists():
    counts = Counter()
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            counts[rec["task_type"]] += 1
    print("=== Raw Mined Dataset Status ===")
    for task, count in sorted(counts.items()):
        print(f"  {task:30s}: {count:6d}")
    print(f"  {'TOTAL':30s}: {sum(counts.values()):6d}")
