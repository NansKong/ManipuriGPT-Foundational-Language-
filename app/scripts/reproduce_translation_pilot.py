"""Replay the archived v1.4 translation control and compare its predictions."""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from app.scripts.repair_reviewed_translations import OUTPUT, START, evaluate
from app.sft.config import SFTTrainingConfig
from app.training.meitei_lon import SFT_DATA, TOKENIZER, file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify archived inputs and exit.")
    parser.add_argument("--output-dir", type=Path, help="New run directory (default: timestamped sibling).")
    args = parser.parse_args()

    record = json.loads((OUTPUT / "run_inputs.json").read_bytes())
    base = Path(json.loads((START / "adapter_config.json").read_bytes())["base_model_name_or_path"])
    dataset = OUTPUT / "train.jsonl"
    for path, key in ((dataset, "train_sha256"), (START / "adapter_model.safetensors", "starting_adapter_sha256"),
                      (base / "model.safetensors", "base_sha256"), (TOKENIZER / "tokenizer.json", "tokenizer_sha256")):
        if file_digest(path) != record[key]:
            raise ValueError(f"Archived {key} mismatch for {path}")

    reference = json.loads((OUTPUT / "after.json").read_bytes())
    cases = [{k: v for k, v in row.items() if k not in ("prediction", "exact_match")} for row in reference]
    sizes = Counter(row["split"] for row in cases)
    if sizes != {"training": 60, "paraphrases": 24, "unseen": 18}:
        raise ValueError(f"Unexpected v1.4 evaluation splits: {sizes}")
    train = [json.loads(line) for line in dataset.read_bytes().splitlines()]
    archived_train = [{k: v for k, v in row.items() if k != "split"} for row in cases if row["split"] == "training"]
    if train != archived_train:
        raise ValueError("Evaluation training cases differ from the archived training data")
    print(f"Verified v1.4 weights, tokenizer, training data and {len(cases)} evaluation cases.", flush=True)
    if args.check_only:
        return

    from transformers import set_seed
    from app.sft.trainer import ManipuriGPTSFTTrainer

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output_dir or OUTPUT.with_name(f"{OUTPUT.name}-replay-{stamp}")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(record["config"], base_model_path=str(base), tokenizer_path=str(TOKENIZER),
                    output_dir=output / "adapter")
    config = SFTTrainingConfig(**settings)
    provenance = dict(record, starting_adapter=str(START), config=settings, training_file=str(dataset),
                      reference_sha256=file_digest(OUTPUT / "after.json"))
    (output / "run_inputs.json").write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
    print(f"Writing reproduction to {output}", flush=True)
    set_seed(config.seed)
    trainer = ManipuriGPTSFTTrainer(train_config=config, initial_adapter=START)
    trainer.train(dataset, SFT_DATA / "validation.jsonl", max_steps=record["max_steps"])
    replay = evaluate(config.output_dir, cases, output / "after.json")
    scores = {}
    for split, total in sizes.items():
        pairs = [(old, new) for old, new in zip(reference, replay, strict=True) if old["split"] == split]
        scores[split] = dict(total=total, original=sum(old["exact_match"] for old, _ in pairs),
                             replay=sum(new["exact_match"] for _, new in pairs),
                             identical_predictions=sum(old["prediction"] == new["prediction"] for old, new in pairs))
    report = json.dumps(scores, indent=2)
    (output / "comparison.json").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
