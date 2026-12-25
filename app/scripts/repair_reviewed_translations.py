"""Prepare native-reviewed translations and dialogues and continue a local adapter."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import unicodedata

from app.scripts.build_native_sft import APPROVED, LABELS, SHORT, read_rows, save, validate_form
from app.scripts.run_meitei_lon import positive_int
from app.sft.splits import canonical
from app.training.meitei_lon import ROOT, SFT_DATA, TOKENIZER, TRAINING_DATA, file_digest


START = ROOT / "artifacts/models/meitei-lon-v1.3-fp32/adapter"
OUTPUT = ROOT / "artifacts/models/meitei-lon-v1.4-translation-pilot"
SCRIPTS = ("mni-Mtei", "mni-Beng", "mni-Latn")
REVIEWED_BATCH = tuple(f"TR{i:02}" for i in range(1, 13)) + tuple(f"CV{i:02}" for i in range(1, 9))
# English glosses from the reviewed dialogue tables. The approved source
# contains the final native spellings, including the reviewer's corrections.
DIALOGUE_GLOSSES = {
    "N017": {"forms": "What time does the bus leave?", "replies": "It leaves at ten."},
    "N018": {"replies": "I don't know the time."},
    "N019": {"forms": "How much is this book?", "replies": "It is 70 rupees."},
    "N020": {"replies": "Which book do you mean?"},
}
# English-only probes. Each expresses a training meaning using different wording.
PARAPHRASES = {
    "N001": "Please give me a little water.",
    "N002": "I'm going home.",
    "N003": "What's your name?",
    "N005": "I do not understand.",
    "N009": "Where's my book?",
    "N010": "I've got two books.",
    "N011": "We'll meet tomorrow.",
    "N012": "Today the shop is closed.",
}


def prepare(approved_training_ids=()):
    train, paraphrases, unseen = [], [], []
    for src in read_rows(APPROVED):
        if src["split"] != "train" or src["reviewer"] != "project_owner_native_speaker":
            continue
        if not all(tag in src["forms"] for tag in SCRIPTS):
            continue
        sid = src["id"]
        glosses = DIALOGUE_GLOSSES.get(sid, {})
        if "en" in src["forms"]:
            glosses = {"forms": src["forms"]["en"]}
        for part, english in glosses.items():
            for tag in SCRIPTS:
                instruction = f"Translate into {LABELS[tag]}."
                if src.get("register"):
                    instruction += f" Use {src['register']} speech."
                row = dict(id=f"{sid}/{part}/en_to_{SHORT[tag]}", source=sid, script=tag,
                           task_type=f"translation_en_to_{SHORT[tag]}",
                           instruction=instruction, input=english, output=src[part][tag],
                           evidence=src["evidence"])
                train.append(row)
                if part == "forms" and sid in PARAPHRASES:
                    paraphrases.append(dict(row, id="paraphrase/"+row["id"], input=PARAPHRASES[sid]))
    sheet = TRAINING_DATA / "next_meitei_lon_review.md"
    pending = set(approved_training_ids)
    for line in sheet.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("| HT", "| TR", "| CV", "| HC")):
            continue
        sid, *cells = [cell.strip() for cell in line.strip("|").split("|")]
        held_out = sid.startswith(("HC", "HT"))
        dialogue = sid.startswith(("CV", "HC"))
        if not held_out and sid not in pending:
            continue
        if dialogue:
            situation, english, *forms = cells
        else:
            english, *forms = cells
        for tag, form in zip(SCRIPTS, forms, strict=True):
            if not form and not held_out:
                continue
            if dialogue:
                parts = [s.strip() for s in form.split("→")]
                if len(parts) != 2:
                    raise ValueError(f"Expected question → reply in {sid} ({tag})")
                question, reply = parts
                validate_form(tag, question)
                validate_form(tag, reply)
                row = dict(id=f"{sid}/{tag}", task_type="conversation",
                           situation=situation, english_gloss=english,
                           instruction=f"{situation} Reply naturally in {LABELS[tag]}.", input=question, output=reply)
            else:
                validate_form(tag, form)
                key = tag if held_out else f"en_to_{SHORT[tag]}"
                row = dict(id=f"{sid}/{key}", task_type=f"translation_en_to_{SHORT[tag]}",
                           instruction=f"Translate into {LABELS[tag]}.", input=english, output=form)
            row.update(source=sid, script=tag, evidence=f"{sheet.name} / {sid}")
            (unseen if held_out else train).append(row)
        if not held_out and any(forms):
            pending.remove(sid)
    if pending:
        raise ValueError(f"Missing approved training forms for: {sorted(pending)}")
    expected = {f"{prefix}{i:02}/{tag}" for prefix in ("HT", "HC") for i in range(1, 7) for tag in SCRIPTS}
    if len(unseen) != len(expected) or {r["id"] for r in unseen} != expected:
        raise ValueError("Incomplete or duplicated held-out rows in the review sheet")
    for split in (train, unseen):
        if len(split) != len({(r["instruction"], canonical(r["input"])) for r in split}):
            raise ValueError("Duplicate task prompt")
    prior = read_rows(SFT_DATA / "train.jsonl")
    pilot_texts = {canonical(r[field]) for r in train for field in ("input", "output")}
    for path in (SFT_DATA/"validation.jsonl", *SFT_DATA.glob("*_test.jsonl")):
        if any(canonical(r[k]) in pilot_texts for r in read_rows(path) for k in ("input", "output")):
            raise ValueError(f"Pilot training overlaps {path.name}")
    texts = {canonical(r[field]) for r in train + prior for field in ("input", "output")}
    if any(canonical(r[field]) in texts for r in unseen for field in ("input", "output")):
        raise ValueError("Held-out text found in training")
    if any(canonical(r["input"]) in texts for r in paraphrases):
        raise ValueError("Paraphrase already occurs in training")
    return train, paraphrases, unseen


def evaluate(adapter, cases, destination, *, use_cache=None, batch_size=8):
    import torch
    from app.sft.inference import ManipuriGPTChatSession
    from app.sft.prompt_formatter import format_chatml_record

    session = ManipuriGPTChatSession(model_path=str(adapter))
    if use_cache is not None:
        session.model.generation_config.use_cache = use_cache
    tokenizer = session.tokenizer
    tokenizer.padding_side = "left"
    comparisons = []
    with torch.inference_mode():
        for start in range(0, len(cases), batch_size):
            batch = cases[start:start + batch_size]
            prompts = [format_chatml_record(r["instruction"], r["input"])["prompt_text"] for r in batch]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(session.model.device)
            generated = session.model.generate(**inputs, do_sample=False, max_new_tokens=48,
                                               eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            predictions = tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for row, prediction in zip(batch, predictions, strict=True):
                prediction = prediction.split("<|im_end|>", 1)[0].strip()
                match = unicodedata.normalize("NFC", prediction) == unicodedata.normalize("NFC", row["output"])
                comparisons.append(dict(row, prediction=prediction, exact_match=match))
    save(destination, (json.dumps(comparisons, indent=2, ensure_ascii=False) + "\n").encode())
    for split in dict.fromkeys(r["split"] for r in comparisons):
        subset = [r for r in comparisons if r["split"] == split]
        print(f"{destination.stem} {split}: {sum(r['exact_match'] for r in subset)}/{len(subset)}", flush=True)
    return comparisons


def write_native_review(predictions, destination):
    """Present only the held-out meanings for the project owner's language review."""
    def cell(text):
        return text.replace("|", r"\|").replace("\n", "<br>")

    lines = ["# ManipuriGPT native-speaker review", "",
             "Compare the prediction with your reference. A different wording can be valid.", ""]
    by_source = {}
    for row in predictions:
        if row["split"].startswith("unseen"):
            by_source.setdefault(row["id"].split("/", 1)[0], []).append(row)
    for source, rows in by_source.items():
        first = rows[0]
        lines += [f"## {source} · {first.get('english_gloss', first['input'])}", ""]
        dialogue = first.get("task_type") == "conversation"
        if dialogue:
            lines += [first["situation"], "", "| Writing system | Question | Your reply | ManipuriGPT reply |",
                      "| --- | --- | --- | --- |"]
        else:
            lines += ["| Writing system | Your reference | ManipuriGPT prediction |", "| --- | --- | --- |"]
        for row in rows:
            cells = [LABELS[row["script"]]]
            if dialogue:
                cells.append(cell(row["input"]))
            cells.extend([cell(row["output"]), cell(row["prediction"]) or "*(empty)*"])
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    save(destination, ("\n".join(lines) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Fresh directory for the adapter and evaluation.")
    parser.add_argument("--max-steps", type=positive_int, default=240)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--approved-train-id", action="extend", nargs="+", default=[], choices=REVIEWED_BATCH,
                           help="Include the filled forms of the selected native-reviewed training rows.")
    selection.add_argument("--reviewed-batch", action="store_true", help="Include TR01–TR12 and CV01–CV08.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--export-splits", type=Path, help="Write training and held-out JSONL files and exit.")
    args = parser.parse_args()
    selected = REVIEWED_BATCH if args.reviewed_batch else args.approved_train_id
    train, paraphrases, unseen = prepare(selected)
    if args.reviewed_batch:
        expected = {(sid, tag) for sid in selected for tag in SCRIPTS}
        if expected - {(row["source"], row["script"]) for row in train}:
            raise ValueError("The reviewed batch requires all three scripts for TR01–TR12 and CV01–CV08")
    print(f"{len(train)} training rows; {len(paraphrases)} rewordings; {len(unseen)} held-out rows.", flush=True)
    if args.export_splits:
        args.export_splits.mkdir(parents=True, exist_ok=False)
        for name, rows in (("train", train), ("heldout", unseen), ("paraphrases", paraphrases)):
            save(args.export_splits / f"{name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    if args.check_only or args.export_splits:
        return
    from transformers import set_seed
    from app.sft.config import SFTTrainingConfig
    from app.sft.trainer import ManipuriGPTSFTTrainer

    base = Path(json.loads((START / "adapter_config.json").read_bytes())["base_model_name_or_path"])
    original = json.loads((START / "meitei_lon_run_inputs.json").read_bytes())
    if file_digest(base/"model.safetensors") != original["base"]["model.safetensors"]:
        raise ValueError("Starting adapter and base checkpoint do not match")
    if file_digest(TOKENIZER/"tokenizer.json") != original["tokenizer"]["tokenizer.json"]:
        raise ValueError("Tokenizer differs from the starting adapter's training tokenizer")
    default_output = OUTPUT.with_name("meitei-lon-v1.5-reviewed-tr-cv") if args.reviewed_batch else OUTPUT
    output = (args.output_dir or default_output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "train.jsonl"
    save(dataset, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train).encode())
    cases = [dict(r, split="training") for r in train] + [dict(r, split="paraphrases") for r in paraphrases]
    cases += [dict(r, split="unseen_conversation" if r["task_type"] == "conversation" else "unseen_translation")
              for r in unseen]
    cfg = SFTTrainingConfig(base_model_path=str(base), output_dir=output/"adapter", fp16=False,
                            gradient_checkpointing=False, per_device_train_batch_size=3,
                            gradient_accumulation_steps=1, learning_rate=2e-4, save_strategy="no",
                            eval_strategy="no", load_best_model_at_end=False)
    provenance = dict(starting_adapter=str(START), starting_adapter_sha256=file_digest(START/"adapter_model.safetensors"),
                      base_sha256=original["base"]["model.safetensors"], tokenizer_sha256=file_digest(TOKENIZER/"tokenizer.json"),
                      train_sha256=file_digest(dataset), max_steps=args.max_steps,
                      approved_training_ids=selected, config=asdict(cfg))
    save(output/"run_inputs.json", json.dumps(provenance, indent=2, default=str).encode())
    set_seed(cfg.seed)
    trainer = ManipuriGPTSFTTrainer(train_config=cfg, initial_adapter=START)
    trainer.train(dataset, SFT_DATA/"validation.jsonl", max_steps=args.max_steps)
    evaluate(START, cases, output/"before.json")
    predictions = evaluate(cfg.output_dir, cases, output/"after.json")
    write_native_review(predictions, output/"native_review.md")


if __name__ == "__main__":
    main()
