# Phase 8 — Corpus Evolution & Supervised Fine-Tuning (Track 1 & Track 2)

This master plan establishes the complete technical roadmap for **Phase 8**, governing both **Track 1 (Corpus Evolution, Versioning & Tokenizer Audit)** and **Track 2 (Supervised Fine-Tuning Pipeline)** derived from `E:\manipuri corpus` (25 documents, 7,148 pages, 1,508,719 words) and external parallel resources.

---

## 1. Master System Lineage & Versioning Policy

Every artifact produced in Phase 8 maintains explicit lineage tracking and immutability:

```text
E:\manipuri corpus (25 Documents / 1.5M Words)
       │
       ├── TRACK 1: Corpus Evolution, Versioning & Tokenizer Audit
       │      │
       │      ├── Candidate Corpus-v4 (18 Prose Documents / ~1.0M Words)
       │      │      │
       │      │      ▼
       │      ├── Corpus Audit (OCR Quality, Duplicates, Script Distribution)
       │      │      │
       │      │      ▼
       │      ├── Acceptance Report (Corpus Acceptance Gate)
       │      │      │
       │      │      ▼
       │      ├── ManipuriGPT-Corpus-v4 (Frozen & Immutable)
       │      │      │
       │      │      ▼
       │      ├── Publish to Hugging Face (`nanskong/ManipuriGPT-Corpus-v4`)
       │      │      │
       │      │      ▼
       │      └── Tokenizer Compatibility Audit (Pass -> Tokenizer-v1.0 / Fail -> Candidate Tokenizer-v2.0)
       │
       └── TRACK 2: Supervised Fine-Tuning (SFT) Pipeline
              │
              ├── 6-Stage SFT Pipeline (Extraction -> Conversion -> Normalization -> Validation -> Deduplication -> Statistics)
              │      │
              │      ▼
              ├── 30,000 Instruction Pairs (ChatML Format with Fixed System Prompt)
              │      │
              │      ▼
              ├── 100-Sample Random ChatML Human Review Verification
              │      │
              │      ▼
              └── ManipuriGPT-SFT-v1.0 Training (QLoRA / LoRA PEFT)
```

### Versioning Rules:
1. **Corpus Immutability**: Once `ManipuriGPT-Corpus-v4` is frozen, it is checksummed and never modified.
2. **Tokenizer Lineage**: Every tokenizer records the corpus version it was trained/audited on (`ManipuriGPT-Tokenizer-v1.0` audited on `Corpus-v4`).
3. **Model & SFT Lineage**: Every SFT model explicitly references its exact base checkpoint, corpus snapshot, tokenizer version, and SFT dataset release (`ManipuriGPT-SFT-v1.0` $\rightarrow$ Base-v1.0 + SFT-v1 + Tokenizer-v1.0 + Corpus-v4).

---

## 2. Track 1: Corpus Evolution, Versioning & Tokenizer Audit

Track 1 processes 18 monolingual prose documents (literary folktales, cultural histories, grammar studies, native Meetei Mayek books `M019` & `M020`):

| ID | Title | Category | Pages | Words | Script | Target Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M001** | *A Collection of Manipuri Folktales* | Literature | 340 | 65,732 | Bengali | Pretraining Snapshot |
| **M002** | *Ahangi Manipuri Mopi Lairik* | Cultural | 244 | 19,079 | Bengali | Pretraining Snapshot |
| **M005** | *Manipuri Lerole Amasung Manipuri Khunnai* | Cultural | 160 | 30,739 | Bengali | Pretraining Snapshot |
| **M006** | *Manipuri Nursery Rhymes* | Cultural | 208 | 15,617 | Bengali | Pretraining Snapshot |
| **M007** | *Manipuri Phonology (Primary)* | Phonology | 79 | 10,571 | Latin | Pretraining Snapshot |
| **M009** | *Structure of Manipuri (Metteiron Meaning)* | Grammar | 392 | 58,474 | Latin/Bengali | Pretraining Snapshot |
| **M010** | *Manipuri Kabitagi Chhanda* | Textbook | 161 | 22,116 | Bengali | Pretraining Snapshot |
| **M011** | *Matamgi Manipuri Grammar Amasung Composition* | Grammar | 390 | 54,927 | Bengali/Meetei | Pretraining Snapshot |
| **M013** | *Manipuri Longei* | Literature | 1,152 | 319,256 | Bengali/Meetei | Pretraining Snapshot |
| **M014** | *Structural Analysis of Manipuri Language* | Grammar | 379 | 95,740 | Latin | Pretraining Snapshot |
| **M015** | *Manipurgi Ningthoukon Amasung Chatna-Lonchat* | Cultural | 70 | 12,770 | Bengali | Pretraining Snapshot |
| **M016** | *Critical Essays of Manipuri Literature* | Literature | 196 | 41,983 | Bengali | Pretraining Snapshot |
| **M017** | *Manipuri Langei* | Literature | 278 | 60,075 | Romanized | Pretraining Snapshot |
| **M018** | *Meeteilonmit Manipuri Grammar* | Grammar | 132 | 14,112 | Bengali | Pretraining Snapshot |
| **M019** | *Nunggee Mashak Utliba Kanglei Haraobagi Jagoi* | Cultural | 253 | 43,851 | Meetei Mayek | Native Meetei Tokenizer Audit |
| **M020** | *Manipuri Phunggawarigi Saktam* | Cultural | 206 | 41,515 | Meetei Mayek | Native Meetei Tokenizer Audit |
| **M022** | *Manipuri Phonetic Reader* | Phonology | 118 | 17,176 | Latin | Pretraining Snapshot |
| **M024** | *Introduction to Manipuri Language & Grammar* | Grammar | 228 | 30,682 | Latin | Pretraining Snapshot |

### Track 1 Pipeline Tasks:
1. **Candidate Corpus-v4 Ingestion**: Run `app/scripts/run_phase55.py` to ingest Track 1 text with cross-version MinHash deduplication into `Candidate Corpus-v4`.
2. **Corpus Acceptance Gate**: Execute multi-dimensional audit covering OCR quality scores, metadata removal verification, duplicate analysis, script distribution, and content quality. Generate `acceptance_report_v4.json`.
3. **Corpus Snapshot Freezing**: Freeze `ManipuriGPT-Corpus-v4`, calculate SHA256 checksums, and export Hugging Face manifest.
4. **Tokenizer Compatibility Audit**: Audit standard `ManipuriGPT-Tokenizer-v1.0` (8,000 vocab) on `Corpus-v4` across:
   * Vocabulary utilization
   * `<unk>` emission rate (target: 0.0000%)
   * Compression ratio (bytes/token)
   * Average tokens per sequence
   * Meetei Mayek script coverage (native books `M019` & `M020`)
   * *Decision Gate*: **Pass** $\rightarrow$ Maintain `ManipuriGPT-Tokenizer-v1.0`; **Fail** $\rightarrow$ Train candidate `Tokenizer-v2.0`.

---

## 3. Track 2: Supervised Fine-Tuning (SFT) Pipeline

### SFT Task Distribution (Target: 30,000 High-Quality Instruction Pairs)

| Task Type | Target Count | Sources | Primary Scripts | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Translation** | **10,000** | `Dayananda English <-> Meetei Mayek`, `Joyson Parallel`, `FLORES+`, `M023`, `M025` | Meetei Mayek, Bengali, Latin | Bidirectional translation pairs |
| **Conversation** | **6,000** | `M003` (*Conversational Course*), `M021` (*Intensive Course dialogues*), Chat triples | Meetei Mayek, Bengali, Latin | Everyday multi-turn chat dialogues |
| **Q&A** | **5,000** | `M010`, `M021` reading comprehension & general knowledge questions | Meetei Mayek, Bengali | Question answering and knowledge response |
| **Grammar** | **4,000** | `M004` (*Verb Dictionary*), `M011` (*Grammar & Composition*), `M018` (*Grammar*) | Meetei Mayek, Bengali | Verb conjugation, sentence correction |
| **Definitions** | **3,000** | `M008` (*Verbal Dict*), `M012` (*Medical Terms*), `M025` (*Learner's Dict*) | Meetei Mayek, Bengali | Dictionary entries & domain terminology |
| **Summarization** | **2,000** | Passages and chapter summaries from `M001`, `M013`, `M016` | Bengali, Meetei Mayek | Short & long passage summaries |
| **Total Target** | **30,000** | **Multi-Script Balanced Instruction Corpus** | **Multi-Script** | **Balanced SFT Dataset v1** |

---

## 4. Formal Dataset Record Schema

Each record across all SFT sub-files follows a normalized JSON schema:

```json
{
  "id": "sft_trans_00042",
  "instruction": "Translate the following English sentence to Meitei Mayek script.",
  "input": "The weather is very pleasant today.",
  "output": "ꯉꯁꯤ ꯅꯣꯡꯖꯨ-ꯅꯨꯡꯁꯥ ꯑꯁꯤ ꯌꯥꯝꯅꯥ ꯅꯨꯡꯉꯥꯏꯕꯥ ꯑꯃꯅꯤ꯫",
  "task_type": "translation",
  "source": "dayananda_meitei_to_english",
  "script": "meitei_mayek",
  "language": "mni",
  "difficulty": "easy",
  "version": "v1"
}
```

---

## 5. Fixed System Prompt & ChatML Template

All instruction sequences are formatted into ChatML using a **fixed system prompt**:

### Fixed System Prompt:
> `"You are ManipuriGPT, a helpful AI assistant fluent in Manipuri (Meitei Mayek and Bengali script) and English. Provide accurate, natural, and culturally appropriate responses."`

### Formatted ChatML Sequence:
```text
<|im_start|>system
You are ManipuriGPT, a helpful AI assistant fluent in Manipuri (Meitei Mayek and Bengali script) and English. Provide accurate, natural, and culturally appropriate responses.<|im_end|>
<|im_start|>user
{instruction}
{input}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>
```

Loss computation is masked (`-100`) across all system and user tokens so gradients are computed **only on assistant response tokens**.

---

## 6. Expanded 6-Stage SFT Data Pipeline Architecture

```text
 1. Extraction (Extractors: DictExtractor, ConvExtractor, GlossaryExtractor)
                   │
                   ▼
 2. Conversion (Converters: InstructionTripleConverter)
                   │
                   ▼
 3. Normalization (Cleaner & Unicode Normalizer)
                   │
                   ▼
 4. Quality Filtering & Validation (dataset_validator.py)
                   │
                   ▼
 5. Deduplication & Splitting (dataset_merger.py -> 90% train / 10% val)
                   │
                   ▼
 6. Statistics Generation (dataset_statistics.py -> instruction_stats_v1.json)
```

---

## 7. Proposed Codebase & Directory Layout

### Component Codebase (`app/sft/`)

```text
app/sft/
├── __init__.py               [NEW] Package initialization
├── config.py                 [NEW] Configurable LoRA params (LORA_R=16, ALPHA=32), ChatML tokens, task weights
├── dataset_builder.py        [NEW] Stage 1 & 2: Extractors & Converters for E: Track 2 & HF repos
├── dataset_validator.py      [NEW] Stage 3 & 4: Quality filtering, Unicode normalization, ChatML validation
├── dataset_merger.py         [NEW] Stage 5: Deduplication, task balancing, and 90/10 train/val split
├── dataset_statistics.py     [NEW] Stage 6: Generates instruction_stats_v1.json report
├── prompt_formatter.py       [NEW] ChatML prompt formatter and loss mask builder (-100 masking)
├── trainer.py                [NEW] QLoRA PEFT SFT Trainer (RTX 2060 6GB VRAM optimized)
├── evaluator.py              [NEW] Evaluation suite (BLEU, ROUGE, chrF++, EM, F1, ChatML health, Prompt Leakage)
└── inference.py              [NEW] Interactive ChatML CLI playground
```

### Versioned Data Directory (`datasets/sft/v1/`)

```text
datasets/sft/
├── raw/                      [NEW] Uncleaned extracted pairs
├── processed/                [NEW] Task-specific normalized JSONL files
├── merged/
│   └── v1/
│       ├── merged_sft_v1_train.jsonl [NEW] 90% Training split (27,000 pairs)
│       ├── merged_sft_v1_val.jsonl   [NEW] 10% Validation split (3,000 pairs)
│       └── changelog.md              [NEW] Version changelog and lineage record
└── stats/
    └── v1/
        └── instruction_stats_v1.json [NEW] Comprehensive dataset metrics report
```

---

## 8. Verification & Quality Assurance Plan

### Step-by-Step Verification Gates

```text
1. Automated Validation Run (validator & merger)
                   │
                   ▼
2. 100-Sample Random ChatML Human Review Inspection
                   │
                   ▼
3. Human Review Approval
                   │
                   ▼
4. LoRA SFT Training (trainer.py)
```

1. **Automated Validation Run**: Execute `dataset_validator.py` and `dataset_merger.py` to produce `merged_sft_v1_train.jsonl` and verify 0 malformed ChatML tokens.
2. **100-Sample Random ChatML Inspection**: Generate a dedicated `human_review_sft_v1.md` artifact containing 100 randomly sampled ChatML prompts for human review.
3. **Human Review Approval**: Pause and verify prompt formatting, natural responses, and script accuracy.
4. **LoRA SFT Dry-Run & Training**: Execute 10 steps of `trainer.py` on RTX 2060 (6 GB VRAM) to verify VRAM usage stays under 5.5 GB before full training.
5. **Evaluator Audit**: Run `evaluator.py` to compute BLEU, ROUGE, chrF++, Exact Match, F1, Instruction Following Rate, ChatML Format Accuracy, Prompt Leakage Rate, and Assistant Role Accuracy.
