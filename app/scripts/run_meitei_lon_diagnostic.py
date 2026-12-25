"""Train a fresh LoRA adapter to reproduce nine native-reviewed examples."""

import argparse
import json
from pathlib import Path
from unicodedata import normalize

from app.scripts.run_meitei_lon import check_inputs, positive_int, require_files
from app.training.meitei_lon import ROOT, SFT_DATA, adapter_tokenizer


PRETRAINING = ROOT / "artifacts/models/meitei-lon-v1.2/continued-pretraining"
DEFAULT_OUTPUT = ROOT / "artifacts/models/meitei-lon-v1.2-nine-example-diagnostic"
EXAMPLE_IDS = (
    "N001/identify/mni-Mtei",
    "N002/identify/mni-Beng",
    "N003/identify/mni-Latn",
    "N004/en_to_mm",
    "N005/en_to_bn",
    "N006/en_to_latn",
    "N007/conversation/mni-Mtei",
    "N008/conversation/mni-Beng",
    "N017/conversation/mni-Latn",
)


def load_examples():
    train_path = SFT_DATA / "train.jsonl"
    with train_path.open(encoding="utf-8") as stream:
        selected = [row for row in map(json.loads, stream) if row["id"] in EXAMPLE_IDS]
    by_id = {row["id"]: row for row in selected}
    if len(selected) != len(EXAMPLE_IDS) or set(by_id) != set(EXAMPLE_IDS):
        raise ValueError("Each diagnostic example must occur exactly once in the reviewed training split.")
    rows = [by_id[example_id] for example_id in EXAMPLE_IDS]
    if any(row.get("reviewer") != "project_owner_native_speaker" for row in rows):
        raise ValueError("The diagnostic requires nine native-reviewed examples.")
    return rows


def compare_predictions(base_path, adapter_path, rows):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from app.sft.prompt_formatter import format_chatml_record

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = adapter_tokenizer(adapter_path, base_path, padding_side="left", local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.float32, local_files_only=True)
    model = PeftModel.from_pretrained(base, adapter_path).eval().to(device)
    prompts = [format_chatml_record(row["instruction"], row["input"])["prompt_text"] for row in rows]
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)

    def generate():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=48,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        return tokens[:, inputs.input_ids.shape[1]:].tolist()

    with torch.inference_mode():
        with model.disable_adapter():
            before = generate()
        after = generate()

    for row, base_tokens, adapter_tokens in zip(rows, before, after, strict=True):
        baseline = tokenizer.decode(base_tokens, skip_special_tokens=True).strip()
        prediction = tokenizer.decode(adapter_tokens, skip_special_tokens=True).strip()
        yield {
            "id": row["id"],
            "instruction": row["instruction"],
            "input": row["input"],
            "reference": row["output"],
            "base_prediction": baseline,
            "adapter_prediction": prediction,
            "base_stopped_immediately": base_tokens[0] == tokenizer.eos_token_id,
            "adapter_stopped_immediately": adapter_tokens[0] == tokenizer.eos_token_id,
            "exact_match": normalize("NFC", prediction) == normalize("NFC", row["output"].strip()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="New directory for this run")
    parser.add_argument("--max-steps", type=positive_int, default=120, help="Optimizer steps (default: 120)")
    parser.add_argument("--check-only", action="store_true", help="Verify inputs and list examples without training")
    args = parser.parse_args()

    manifest = check_inputs()
    base_path = PRETRAINING / "final_model"
    require_files(base_path, "config.json", "model.safetensors")
    provenance = json.loads((PRETRAINING / "meitei_lon_run_inputs.json").read_text(encoding="utf-8"))
    if (provenance["release"]["corpus"] != manifest["corpus"]
            or provenance["tokenizer"]["tokenizer.json"] != manifest["tokenizer_sha256"]):
        raise ValueError("The continued-pretraining checkpoint used a different corpus or tokenizer.")
    rows = load_examples()
    print(f"Base model: {base_path}")
    print(f"Diagnostic output: {args.output_dir.resolve()}")
    for row in rows:
        print(row["id"])
    if args.check_only:
        return

    from app.sft.config import SFTTrainingConfig
    from app.sft.trainer import ManipuriGPTSFTTrainer

    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    sample_path = output / "examples.jsonl"
    sample_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    adapter_path = output / "adapter"
    config = SFTTrainingConfig(
        base_model_path=str(base_path),
        output_dir=adapter_path,
        gradient_accumulation_steps=1,
        # Avoid FP16 gradient overflow while diagnosing this small sample.
        fp16=False,
        logging_steps=1,
        save_strategy="no",
        eval_strategy="no",
        load_best_model_at_end=False,
    )
    trainer = ManipuriGPTSFTTrainer(train_config=config)
    # The trainer requires an eval dataset even though periodic evaluation is off.
    trainer.train(train_jsonl=sample_path, val_jsonl=sample_path, max_steps=args.max_steps)

    results = list(compare_predictions(base_path, adapter_path, rows))
    report_path = output / "predictions.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(f"{'PASS' if result['exact_match'] else 'FAIL'}  {result['id']}")
    print(f"Exact matches: {sum(result['exact_match'] for result in results)}/{len(results)}")
    print(f"Predictions: {report_path}")


if __name__ == "__main__":
    main()
