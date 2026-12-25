"""Run the archived 60- and 120-row pilots on a shared optimizer schedule."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from app.scripts.repair_reviewed_translations import OUTPUT, START, TOKENIZER, evaluate
from app.training.meitei_lon import file_digest

EXPANDED = OUTPUT.with_name("meitei-lon-v1.5-reviewed-tr-cv")
ARMS = {"original": OUTPUT, "expanded": EXPANDED}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def input_cases():
    original, expanded = (read_json(path / "after.json") for path in ARMS.values())
    cases = {}
    for rows in (original, expanded):
        for row in rows:
            key = tuple(row[field] for field in ("instruction", "input", "output"))
            if key in cases:
                continue
            case = {field: value for field, value in row.items() if field not in ("prediction", "exact_match")}
            if rows is original and row["split"] == "training":
                case["split"] = "shared_training"
            elif rows is expanded and row["split"] == "training":
                case["split"] = "added_dialogue" if row["id"].startswith("CV") else "added_translation"
            elif rows is expanded and row["split"] == "unseen":
                case["split"] = "unseen_dialogue" if row["id"].startswith("HC") else "unseen_translation"
            cases[key] = case
    return list(cases.values())


def train_arm(arm, archive, output):
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    from app.sft.config import SFTTrainingConfig
    from app.sft.prompt_formatter import ChatMLCollator
    from app.sft.trainer import JSONLDataset, ManipuriGPTSFTTrainer

    record = read_json(archive / "run_inputs.json")
    dataset_path = archive / "train.jsonl"
    base = Path(record["config"]["base_model_path"])
    for path, key in (
        (dataset_path, "train_sha256"),
        (START / "adapter_model.safetensors", "starting_adapter_sha256"),
        (base / "model.safetensors", "base_sha256"),
        (TOKENIZER / "tokenizer.json", "tokenizer_sha256"),
    ):
        if file_digest(path) != record[key]:
            raise ValueError(f"Archived {key} mismatch for {path}")
    cfg = SFTTrainingConfig(**record["config"])
    dataset = JSONLDataset(dataset_path)
    batch = cfg.per_device_train_batch_size
    expected_rows = 60 if arm == "original" else 120
    if len(dataset) != expected_rows or batch != 3 or cfg.gradient_accumulation_steps != 1 or cfg.fp16:
        raise ValueError(f"Unexpected archived setup for {arm}")
    steps = [passes * len(dataset) // batch for passes in (6, 12)]
    if arm == "expanded":
        steps.insert(0, 120)

    class SaveMeasuredSteps(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in steps:
                control.should_save = True
            if state.global_step == steps[-1]:
                control.should_training_stop = True
            return control

    arm_dir = output / arm
    arm_dir.mkdir()
    args = TrainingArguments(
        output_dir=str(arm_dir), per_device_train_batch_size=batch, gradient_accumulation_steps=1,
        max_steps=480, learning_rate=cfg.learning_rate, warmup_steps=7, lr_scheduler_type="cosine",
        fp16=False, bf16=False, gradient_checkpointing=cfg.gradient_checkpointing,
        seed=cfg.seed, data_seed=cfg.seed, logging_steps=20, save_strategy="steps", save_steps=120,
        save_only_model=True, report_to="none", remove_unused_columns=False, disable_tqdm=True,
    )
    write_json(arm_dir / "run_inputs.json", {
        "archived_recipe": record, "training_file": dataset_path, "rows": len(dataset),
        "checkpoint_steps": steps, "arguments": args.to_dict(),
    })
    set_seed(cfg.seed)
    model, tokenizer = ManipuriGPTSFTTrainer(cfg, initial_adapter=START).setup_model_and_tokenizer()
    trainer = Trainer(
        model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
        data_collator=ChatMLCollator(tokenizer, cfg.max_seq_length), callbacks=[SaveMeasuredSteps()],
    )
    print(f"Training {arm}: {len(dataset)} rows, checkpoints {steps}", flush=True)
    trainer.train()
    if trainer.state.global_step != steps[-1]:
        raise RuntimeError(f"{arm} stopped at unexpected update {trainer.state.global_step}")
    trainer.state.save_to_json(arm_dir / "trainer_state.json")


def evaluate_checkpoint(output, arm, rows, step, cases, report, *, cached=False):
    import gc
    import torch

    directory = output / arm / f"checkpoint-{step}"
    suffix = "_cached" if cached else ""
    predictions = evaluate(directory, cases, directory / f"predictions{suffix}.json",
                           use_cache=True if cached else None, batch_size=45 if cached else 8)
    counts = Counter(row["split"] for row in predictions)
    matches = Counter(row["split"] for row in predictions if row["exact_match"])
    report[f"{arm}-{step}"] = {
        "updates": step, "passes": step * 3 / rows,
        "scores": {split: {"matches": matches[split], "total": total} for split, total in counts.items()},
    }
    write_json(output / f"comparison{suffix}.json", report)
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evaluate-existing", action="store_true",
                        help="Score saved checkpoints with the KV cache enabled.")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This experiment requires a single training process")
    output = args.output_dir.resolve()
    if args.evaluate_existing:
        cases = read_json(output / "evaluation_cases.json")
    else:
        output.mkdir(parents=True, exist_ok=False)
        cases = input_cases()
        write_json(output / "evaluation_cases.json", cases)
    report = {}
    groups = (("original", 60, (120, 240)), ("expanded", 120, (120, 240, 480)))
    if args.evaluate_existing:
        groups = (("expanded", 120, (240, 480, 120)), groups[0])
    for arm, rows, steps in groups:
        if not args.evaluate_existing:
            train_arm(arm, ARMS[arm], output)
        for step in steps:
            evaluate_checkpoint(output, arm, rows, step, cases, report, cached=args.evaluate_existing)


if __name__ == "__main__":
    main()
