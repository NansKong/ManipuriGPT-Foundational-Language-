"""Train and evaluate the Meitei Mayek 500-source (1,500-row) SFT adapter."""
import argparse
import gc
import json
from pathlib import Path

from app.scripts.compare_reviewed_exposure import EXPANDED, read_json, write_json
from app.scripts.repair_reviewed_translations import START, TOKENIZER, evaluate, file_digest

DEFAULT_DIR = EXPANDED.with_name("meitei-lon-v1.8-mayek-500")


def main():
    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from app.sft.config import SFTTrainingConfig
    from app.sft.prompt_formatter import ChatMLCollator
    from app.sft.trainer import JSONLDataset, ManipuriGPTSFTTrainer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=3)
    options = parser.parse_args()

    out = options.data_dir.resolve()
    dataset = out / "train.jsonl"
    cases_path = out / "cases.json"
    if not dataset.is_file() or not cases_path.is_file():
        raise FileNotFoundError(f"Missing train.jsonl or cases.json in {out}")

    record = read_json(EXPANDED / "run_inputs.json")
    cfg = SFTTrainingConfig(**record["config"])
    for path, key in [
        (START / "adapter_model.safetensors", "starting_adapter_sha256"),
        (Path(cfg.base_model_path) / "model.safetensors", "base_sha256"),
        (TOKENIZER / "tokenizer.json", "tokenizer_sha256"),
    ]:
        if file_digest(path) != record[key]:
            raise ValueError(f"Changed archive: {path}")

    cases = read_json(cases_path)
    cfg.output_dir = str(out / "adapter")
    args = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=options.batch_size,
        num_train_epochs=options.epochs,
        learning_rate=cfg.learning_rate,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        fp16=False,
        bf16=False,
        gradient_checkpointing=False,
        seed=cfg.seed,
        data_seed=cfg.seed,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        disable_tqdm=True,
    )
    write_json(
        out / "inputs.json",
        dict(archive=record, train_sha256=file_digest(dataset), arguments=args.to_dict()),
    )

    set_seed(cfg.seed)
    model, tokenizer = ManipuriGPTSFTTrainer(cfg, initial_adapter=START).setup_model_and_tokenizer()
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=JSONLDataset(dataset),
        processing_class=tokenizer,
        data_collator=ChatMLCollator(tokenizer, cfg.max_seq_length),
    )
    print(f"Starting v1.8-mayek-500 on {args.device} ({options.epochs} epochs)", flush=True)
    trainer.train()
    trainer.save_model()
    trainer.state.save_to_json(out / "trainer_state.json")

    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    evaluate(out / "adapter", cases, out / "predictions.json", use_cache=True, batch_size=45)


if __name__ == "__main__":
    main()

