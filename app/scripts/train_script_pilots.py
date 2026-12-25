"""Independent English translation pilots using the same reviewed meanings."""
import argparse
import gc
import json
from pathlib import Path

from app.scripts.compare_reviewed_exposure import EXPANDED, read_json, write_json
from app.scripts.repair_reviewed_translations import (
    START, TOKENIZER, REVIEWED_BATCH, prepare, evaluate, write_native_review, file_digest,
)

ROOT = EXPANDED.with_name("meitei-lon-v1.6-script-pilots")


def run(script, root, epochs=12, expand_mayek=False):
    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from app.sft.config import SFTTrainingConfig
    from app.sft.prompt_formatter import ChatMLCollator
    from app.sft.trainer import JSONLDataset, ManipuriGPTSFTTrainer

    record = read_json(EXPANDED / "run_inputs.json")
    cfg = SFTTrainingConfig(**record["config"])
    for path, key in [
        (START / "adapter_model.safetensors", "starting_adapter_sha256"),
        (Path(cfg.base_model_path) / "model.safetensors", "base_sha256"),
        (TOKENIZER / "tokenizer.json", "tokenizer_sha256"),
        (EXPANDED / "train.jsonl", "train_sha256"),
    ]:
        if file_digest(path) != record[key]:
            raise ValueError(f"Changed archive: {path}")

    train, paraphrases, unseen = [
        [r for r in group if r["script"] == script and r["task_type"].startswith("translation_en_to_")]
        for group in prepare(REVIEWED_BATCH)
    ]
    archived = [json.loads(line) for line in (EXPANDED / "train.jsonl").read_text("utf8").splitlines()]
    if train != [r for r in archived if r["script"] == script and r["task_type"] != "conversation"]:
        raise ValueError("Training data changed since review")
    if (len(train), len(paraphrases), len(unseen)) != (32, 8, 6):
        raise ValueError("Unexpected split sizes")
    if expand_mayek:
        from app.scripts.mayek_variants import expand
        train = expand(train, paraphrases + unseen, archived)
    cases = [dict(r, split=name) for name, rows in
             [("training", train), ("paraphrases", paraphrases), ("unseen", unseen)] for r in rows]
    out = root / script
    out.mkdir(parents=True, exist_ok=False)
    dataset = out / "train.jsonl"
    dataset.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf8")
    write_json(out / "cases.json", cases)
    cfg.output_dir = str(out / "adapter")
    args = TrainingArguments(
        output_dir=cfg.output_dir, per_device_train_batch_size=3, num_train_epochs=epochs,
        learning_rate=cfg.learning_rate, warmup_steps=4, lr_scheduler_type="cosine",
        fp16=False, bf16=False, gradient_checkpointing=False, seed=cfg.seed, data_seed=cfg.seed,
        logging_steps=11, save_strategy="no", report_to="none", remove_unused_columns=False,
        disable_tqdm=True,
    )
    write_json(out / "inputs.json", dict(archive=record, train_sha256=file_digest(dataset), arguments=args.to_dict()))
    set_seed(cfg.seed)
    model, tokenizer = ManipuriGPTSFTTrainer(cfg, initial_adapter=START).setup_model_and_tokenizer()
    trainer = Trainer(model=model, args=args, train_dataset=JSONLDataset(dataset),
                      processing_class=tokenizer, data_collator=ChatMLCollator(tokenizer, cfg.max_seq_length))
    print(f"Starting {script} on {args.device}", flush=True)
    trainer.train()
    trainer.save_model()
    trainer.state.save_to_json(out / "trainer_state.json")
    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    results = evaluate(out / "adapter", cases, out / "predictions.json", use_cache=True, batch_size=23)
    write_native_review(results, out / "review.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--script", choices=("mni-Mtei", "mni-Latn"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--expand-mayek", action="store_true")
    options = parser.parse_args()
    if options.expand_mayek and options.script != "mni-Mtei":
        parser.error("--expand-mayek requires --script mni-Mtei")
    for target in ([options.script] if options.script else ("mni-Mtei", "mni-Latn")):
        run(target, options.output_dir.resolve(), epochs=options.epochs, expand_mayek=options.expand_mayek)
        gc.collect()
