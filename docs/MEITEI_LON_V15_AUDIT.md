# Why ManipuriGPT v1.5 fails on reviewed Meitei-lon

19 November 2026. This audit follows the local corpus, tokenizer, base checkpoint, continued pretraining, LoRA training, reload, and generation paths used by the reported command. Measurements use the saved project weights and reviewed sentences. No additional optimizer steps were taken.

## Diagnosis

The run completed and changed the adapter. It fits the training answers weakly and assigns nearly the same likelihood to unseen answers when given unrelated prompts. A schedule change explains why the v1.4 and v1.5 experiments cannot isolate the value of the new data. The limited number of aligned meanings and severe shortage of Romanized sentence context give a separate reason to expect poor transfer even if training recall improves.

| Exact reference match | v1.4 | v1.5 |
| --- | ---: | ---: |
| Same original 60 training translations | 29/60 | 0/60 |
| New TR01–TR12 translations | Outside training | 0/36 |
| New CV01–CV08 replies | Outside training | 2/24 |
| Rewordings of familiar meanings | 10/24 | 0/24 |
| Six unseen English meanings in three scripts | 0/18 | 0/18 |
| Six unseen situations in three scripts | 0/18 in the later baseline | 0/18 |

The two v1.5 successes are the same reply, “Water, please,” in Meitei Mayek and Bengali-script Meitei-lon. All 36 unseen answers were nonempty and used the requested script for at least half their letters. For the Romanized library question with a posted closing time, v1.5 starts with “Aardak chat chat chat” and continues repeating. With the timetable unavailable it returns “Ei ybage?” Both answers were identical to the saved predictions when generated individually in FP32. The same check reproduced the neighbours example. These examples establish a meaning and generation problem beyond strict exact matching.

## Training and evaluation findings

1. **Both runs started from the same v1.3 weights.** The starting adapter hashes match. Each run used batch size three, one accumulation step and 240 updates with cosine decay. That buys 720 example presentations. Doubling the dataset from 60 to 120 cut the exposure per example from twelve passes to six. v1.5 also introduced conversations and longer answers. Its training targets comprise 1,078 tokenizer tokens per pass before EOS versus 448 in v1.4. The earlier recommendation to reuse the command missed this change in exposure. Its individual causal contribution requires a controlled run. [Run configuration](../app/scripts/repair_reviewed_translations.py)
2. **The trainer cannot identify when generation quality peaks.** This recipe turns off evaluation, intermediate saving and best-checkpoint selection. It passes a validation file to the trainer, but measures generation only after training. The final training loss averages teacher-forced next-token losses, including easy continuations. A model can reduce it while producing a wrong first word that derails the rest of an answer. [Pilot](../app/scripts/repair_reviewed_translations.py) · [Trainer](../app/sft/trainer.py)
3. **The latest 120 rows represent 32 translation meanings and eight dialogue situations.** The other forms of a meaning give valuable script supervision. They contribute little new semantic diversity. The unchanged 24 rewordings represent eight familiar meanings. The 36 held-out rows represent just twelve independent meanings or situations. Repeated inspection makes these useful development examples. A future release needs an additional untouched test set split by meaning and situation. [Training split](../artifacts/training/meitei-lon/reviewed-tr-cv-v1/train.jsonl)
4. **The current inference command matters.** The pilot explicitly loads its saved adapter and continued-pretraining base. The interactive default can select an older model. The separate legacy inference script also has its own model defaults. This can confuse manual tests. It did not produce the logged v1.5 scores. [Interactive model selection](../app/sft/inference.py) · [Legacy launcher](../app/scripts/run_sft_inference.py)
5. **The generic inference engine can give a false impression of success.** Its backend loader sets a dictionary with a loaded flag. Its generation method calls a simulator with hardcoded greeting and summary answers. The generic inference test expects those canned strings. Use real saved-weight predictions for capability reports and label or isolate that simulator before exposing it to users. The pilot calls a separate PEFT-backed implementation, so its failures are genuine. [Generic engine](../app/inference/engine.py) · [Generic inference test](../tests/inference/test_inference_engine.py)

### Does the model use the question?

I ran the saved v1.5 checkpoint in FP32 with teacher forcing. For each example I scored its entire reference, including EOS, once with the real prompt and once with the next prompt in its task and script group, wrapping at the end. I swapped both instruction and input so a dialogue's situation travelled with its question. The metric is mean negative log likelihood per answer token, averaged equally across examples. Lower is better.

| Set | Real prompt | Swapped prompt | Examples favouring real prompt | First target token correct with real prompt |
| --- | ---: | ---: | ---: | ---: |
| Training | 2.467 | 2.691 | 108/120 | 30/120 |
| Unseen translation | 5.436 | 5.486 | 12/18 | 1/18 |
| Unseen conversation | 4.773 | 4.841 | 10/18 | 2/18 |

The learned association is strongest on seen prompts. On unseen translations the improvement is only 0.050 nats per token, and the correct first token is usually missing even before generation can accumulate mistakes. This is one fixed reassignment on a small set, with correlated script variants. It diagnoses weak conditioning on these examples and cannot estimate population accuracy. [Saved model outputs and references](../artifacts/models/meitei-lon-v1.5-reviewed-tr-cv/after.json)

## Corpus, tokenizer and checkpoint lineage

- **Continued pretraining.** The final state records one epoch and 18,141 optimizer steps. Validation loss went from 7.999 at step 500 to 4.933 at completion. The local training Parquet has 145,121 Meitei-lon-labelled rows. Encoding its text with the project's tokenizer gives 3,532,766 content tokens. Replaying the configured 511-token content limit retains 3,355,006. Just 80 long records account for 177,760 discarded tokens. The loader uses the text column and appends EOS. This objective teaches continuation. It supplies no explicit English-to-Meitei translation target. [Processor](../app/datasets/processor.py) · [Run inputs](../artifacts/models/meitei-lon-v1.2/continued-pretraining/meitei_lon_run_inputs.json)
- **Romanized coverage.** The training release has 94,421 Mayek passages, 40,672 Bengali-script passages and three other Bengali-script records. Among the 10,025 Romanized rows there are 9,971 isolated transliteration words, two headwords and only 52 sentences. The processor drops the native-form metadata when building LM examples. Validation contains 2,966 Romanized word records and ten Romanized sentences. An overall LM loss cannot certify Romanized conversation quality. [Release builder](../app/scripts/build_ocr_release.py)
- **OCR and alignment.** The release builder explicitly excludes designated legacy book OCR records without page provenance. The reviewed pilot reads native decisions and the review sheet. The old heuristic quality scorer uses surface signals including length, script and repetition. A high historical score provides no bilingual approval. One separate ingestion defect remains in the corpus project. Several OCR failure branches return two values while the processing caller unpacks three, potentially masking an engine error with an unpacking exception. This is upstream of the reviewed pilot. A page-by-page linguistic audit of the 145,121 records was outside this code and checkpoint audit. [Quality scorer](../app/sft/dataset_quality_scorer.py) · [Pilot data selection](../app/scripts/repair_reviewed_translations.py)
- **Tokenizer and loss masking.** All 180 formatted prompts are distinct in token space with zero unknown IDs. All 180 source and target strings also have zero unknown IDs. The longest prompt is 184 tokens and longest target 30, inside the 512 training limit and 48-token generation budget. The collator masks prompt and padding, supervises the answer plus EOS 3, and the evaluator uses the same prompt formatter. ChatML delimiters span multiple tokens, consistently on both paths. The base model card says 8,000 vocabulary items, while the running tokenizer and checkpoint have 32,000. The card needs correction. The observed failures give no reason to replace this tokenizer now. [Formatter and collator](../app/sft/prompt_formatter.py) · [Base model card](../models/ManipuriGPT-135M-Base-v1.0/README.md)
- **Weights and splits.** I rechecked the starting adapter, base weights, exported tokenizer and training JSONL against the run hashes. All 420 saved LoRA tensors are finite and differ from v1.3. The prior FP32 nine-example diagnostic reproduced 9/9 training answers. The pilot builder checks held-out text against the pilot and prior SFT training splits. I additionally found zero normalized whole-row matches of the 36 held-out inputs or targets in the continued-pretraining training Parquet. That check cannot exclude paraphrases or passages containing a held-out sentence. The original base training and optimizer history were not independently reconstructed. [v1.5 run inputs](../artifacts/models/meitei-lon-v1.5-reviewed-tr-cv/run_inputs.json)

## Repository audit coverage and test failures

Syntax parsing succeeded for all 182 application Python files and all ten corpus project scripts. The full model repository test suite ran in the existing virtual environment with Hub downloads disabled. It returned 137 passed, seven failed and one skipped. All six Meitei-lon training regression tests passed.

| Failing test area | What failed | Relevance to v1.5 |
| --- | --- | --- |
| Human evaluation | The test calls a missing `add_annotation` method. | Repair this API or its caller before relying on the generic annotation and preference-export workflow. The reviewed pilot uses its own sheet. |
| MinHash deduplication | The near-duplicate fixture failed its assertion. | Investigate corpus deduplication independently. The pilot also checks canonical exact overlap. |
| Generic tokenizer backend | The test expects a TODO exception while the backend reports an unloaded SentencePiece model. | Test and implementation disagree. The pilot loads a local exported tokenizer. |
| Model zoo tokenizer | An external tokenizer was absent from the offline cache. | Environmental failure in the generic model test. The local Meitei-lon tokenizer loaded. |
| Registry and context | Two tests expect different Qwen aliases from those returned. | Generic model registry mismatch. The reviewed run passed explicit local paths. |
| Corpus source registry | A test expects the old D-drive processed-corpus key. | A stale or missing source contract worth reconciling. The recorded training run consumed local Parquet by hash. |

## What the research changes for ManipuriGPT


- Singh and colleagues trained English–Manipuri translation on 69,065 parallel sentences with separate 500-sentence validation and test sets. Their comparison also distinguished original Bengali-script data from transliterated Mayek. The transferable lesson is to count independently aligned sentences, preserve script provenance and evaluate each direction. Their corpus size is context for our 32 meanings, not a minimum requirement. [ICON 2023 paper](https://aclanthology.org/2023.icon-1.81.pdf)
- The Manipuri *Script Matters* study supplies 1,012 aligned benchmark sentences per language and shows that a system's performance depends on the requested script. These are potential independent evaluation data for Mayek and Bengali-script Meitei-lon. A Romanized conversational test still needs native examples. [WMT 2026 paper](https://aclanthology.org/2026.wmt-main.200.pdf)
- PANINI used a few thousand authentic pairs, direction-specific adaptation and filtering of synthetic data. Its starting model and experiment differ substantially from ours. In our outputs the requested alphabet is usually present while the meaning is lost. I would prioritize verified parallel sentences before experiments with separate adapters or synthetic labels. [WMT 2026 paper](https://aclanthology.org/2026.wmt-main.154.pdf)
- Koehn and Knowles showed how limited data and domain shift can produce fluent output unrelated to the source. Popović's chrF measures graded character overlap, which can distinguish partial form recovery from a total miss. Track it alongside native assessments of meaning, polarity, tense, and warranted versus invented replies. [Six Challenges for Neural Machine Translation](https://aclanthology.org/W17-3204.pdf) · [chrF](https://aclanthology.org/W15-3049.pdf)

## Next experiment on our own model

1. Save intermediate adapters and separate development metrics by task and script. Use training recall to diagnose optimization. Use validation meanings for checkpoint selection. Retain native judgement of acceptable alternatives.
2. Compare the same v1.3 starting point on the original 60 rows and the expanded 120. Include matched-exposure checkpoints at six and twelve passes (120/240 updates for 60 rows and 240/480 for 120). Keep precision, prompt, batch, learning rate and seed fixed, and control the scheduler trajectory for comparisons at intermediate steps. The four conditions distinguish exposure from the combined data/task change. If needed, run the 96 translations alone to distinguish translation fit from dialogue interference.
3. If seen examples recover while unseen meaning still fails, prioritize trusted sentence-level English–Meitei-lon pairs and native Romanized sentences. Group all script versions of a meaning in one split. Sample existing source pairs for alignment and language review before adding them. Use the speaker-known versus speaker-unknown situations as a separate grounded conversation test. If even the original pilot cannot be reproduced under its recorded settings, debug that discrepancy before investing in data or longer training.

The immediate decision is to keep v1.5 experimental. The existing observations do not determine the optimal adapter rank, learning rate, corpus size or model architecture.
