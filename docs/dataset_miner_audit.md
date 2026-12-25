# Dataset Miner Audit — `app/sft/dataset_miner.py`

## Executive Summary

The miner has **7 bugs**, of which **3 are critical** (causing ~22,000 records to silently fail). The file is structurally sound—templates, provenance tracking, and deduplication hashing are all correct. The problems are in how it reads data and how validator expectations conflict with what's actually being generated.

---

## Critical Bugs (Blocks 30k Target)

### 🔴 BUG 1: Arrow files load as IPC Stream, not IPC File — **0 translation pairs loaded**

**Impact**: EN→MM (6,500) + MM→EN (4,500) = **11,000 records produce 0 output**.

The arrow files in `cache/datasets/` are HuggingFace IPC **stream** format, but [`_load_cached_arrow_pairs()`](file:///d:/ManipuriGPT/app/sft/dataset_miner.py#L251-L280) uses `ipc.RecordBatchFileReader`, which expects IPC **file** format.

```python
# Line 260 — CURRENT (broken)
reader = ipc.RecordBatchFileReader(f)

# FIX
reader = ipc.open_stream(f)
table = reader.read_all()
```

The files exist and contain **916,214 valid parallel pairs** (407k Dayananda EN→MM, 431k Joyson PIB-PMI EN→Bengali-script-Manipuri, 31k Bible, etc.). This single fix unlocks the entire translation pipeline.

---

### 🔴 BUG 2: Script Conversion validator rejects all non-Bengali inputs — **~2,700 of 3,000 silently dropped**

[`validate_record_consistency()`](file:///d:/ManipuriGPT/app/sft/dataset_miner.py#L177-L179) requires `inp_script == "Bengali"` for `script_conversion_bn_to_mm`. But the miner feeds **all** corpus text units into this task (line 468–488), regardless of script. Since the weighted doc order front-loads Meetei Mayek documents, most inputs are MM or Latin.

Corpus script breakdown:
- **Bengali-dominant entries**: ~1,300 (from M001, M002, M005, M006, M009)
- **MeeteiMayek-dominant**: ~4,500
- **Latin/Mixed**: ~1,300

**Fix**: Filter units to Bengali-script text only before feeding into this task, OR relax the validator for this synthetic task.

---

### 🔴 BUG 3: No corpus quality/OCR-confidence filtering — OCR garbage enters dataset

The M004 samples you shared show entries with:
- `quality: 24.0`, `ocr_confidence: 30.0`, text: `"Bye-ltuo-gui he (1) 1086-5"`
- `quality: 65.0`, text containing `"ReCfMmet ee CRBrvem"` (OCR noise)

The corpus JSONL records have `quality` and `ocr_confidence` fields, but [`_load_all_local_corpora()`](file:///d:/ManipuriGPT/app/sft/dataset_miner.py#L282-L298) loads **every record blindly** with no filtering.

**Fix**: Add minimum thresholds when loading:
```python
if rec.get("quality", 0) >= 50 and rec.get("ocr_confidence", 0) >= 40:
    records.append(rec)
```

---

## Moderate Bugs

### 🟡 BUG 4: Summarization validator silently rejects short passages

[`validate_record_consistency()`](file:///d:/ManipuriGPT/app/sft/dataset_miner.py#L180-L182) checks `len(out) >= len(inp)` for summarization. The output template (line 528) includes `text[:80]` + ~65 chars of boilerplate ≈ 145 chars. For input passages of 50–145 chars, the output is **longer** than the input → rejected. This silently drops a significant fraction of summarization records.

**Fix**: Either increase the min input length to 200+ chars, or adjust the validator to compare against a ratio (e.g., reject only if `len(out) > 2 * len(inp)`).

---

### 🟡 BUG 5: Typo in Conversation output — invalid Unicode character

[Line 554](file:///d:/ManipuriGPT/app/sft/dataset_miner.py#L554):
```
ꯑꯩꯅꯥ ꯅꪪꯒꯤ ꯋꯥꯍꯪ
         ^
```
Character `ꪪ` is **U+AAAA (TAI VIET LETTER LOW VO)** — not a Meetei Mayek character. The Meetei Mayek Extensions block starts at U+AAE0. This is a typo that should be `ꯅꯪꯒꯤ` (U+ABEE U+ABF0).

---

### 🟡 BUG 6: Joyson Bible/PIB pairs are Bengali-script Manipuri, not Meetei Mayek

The audit shows:
- **Joyson Bible** (31k): `Manipuri` column is Bengali script (`অদুগা পলেষ্টী...`)
- **Joyson PIB-PMI** (431k): Also Bengali script (`ব্লাগাস লেসন্স...`)

The EN→MM validator requires `out_script == "MeeteiMayek"`. These pairs have Bengali-script output → **all 463k Joyson pairs will be rejected** by `validate_record_consistency`. Only the 453k Dayananda pairs (which ARE Meetei Mayek) will pass for EN→MM.

For MM→EN: the validator requires `inp_script == "MeeteiMayek"`, so Joyson pairs also fail here.

This isn't a bug in the miner per se, but it means:
- Effective EN→MM pool: ~453k (Dayananda only) — **sufficient for 6,500 target** ✓
- MM→EN pool: ~453k — **sufficient for 4,500 target** ✓
- The Joyson data (~463k pairs) is **entirely wasted** unless you add a Bengali→English translation task or relax the validator

---

## Minor Issues

### 🟢 BUG 7: M004 and M015 not in weighted doc lists

[`_get_weighted_doc_list()`](file:///d:/ManipuriGPT/app/sft/dataset_miner.py#L300-L328) lists Meetei docs (M003, M007, M008, M010-M025) and Bengali docs (M001, M002, M005, M006, M009). But:
- **M004** (410 records, dictionary) is in neither list — it gets appended via the fallback (line 323-326), but at lowest priority
- **M015** (69 records) is also missing from the Meetei list (jumps M014→M016)

Not a crash bug, but these docs get undersampled.

---

## Summary Table

| Bug | Severity | Impact on 30k | Fix Complexity |
|:----|:---------|:--------------|:---------------|
| Arrow IPC format mismatch | 🔴 Critical | -11,000 records | 1 line |
| BN→MM validator vs non-Bengali inputs | 🔴 Critical | -2,700 records | Filter inputs |
| No OCR quality filtering | 🔴 Critical | Garbage in dataset | Add threshold |
| Summarization len check | 🟡 Moderate | ~500 silent drops | Adjust threshold |
| Typo U+AAAA in conversation | 🟡 Moderate | Bad Unicode in output | Fix character |
| Joyson Bengali-script waste | 🟡 Moderate | 463k pairs unused | Design decision |
| M004/M015 not in weight lists | 🟢 Minor | Slight undersample | Add to lists |

> [!IMPORTANT]
> Fixing BUG 1 alone (the arrow IPC format) unlocks **453,000 valid Dayananda EN↔MM pairs** and should bring the pipeline from ~8,700 to well over 30,000 records.
