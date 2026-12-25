"""Evaluate an adapter on the reserved Meitei-lon benchmarks."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from app.sft.prompt_formatter import format_chatml_record
from app.sft.splits import canonical
from app.training.meitei_lon import BASE, SFT_DATA, TRAINING_DATA, adapter_tokenizer


BENCHMARKS = (
    "script_identification_test",
    "romanized_translation_test",
    "native_speaker_translation_test",
    "native_speaker_conversation_test",
    "grounding_test",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output-dir", type=Path, help="Directory for predictions and scores")
    parser.add_argument("--split", choices=BENCHMARKS, action="append",
                        help="Evaluate only this benchmark. Repeat to select several.")
    parser.add_argument("--train-split", type=Path, default=SFT_DATA / "train.jsonl",
                        help="Training rows to use when checking for unrelated answers seen in training.")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = adapter_tokenizer(args.adapter, args.base, padding_side="left", local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16 if device == "cuda" else torch.float32)
    model = PeftModel.from_pretrained(base, args.adapter).eval().to(device)
    dest = args.output_dir or TRAINING_DATA / "evaluation" / args.adapter.name
    dest.mkdir(parents=True, exist_ok=True)
    with args.train_split.open(encoding="utf-8") as stream:
        training_answers = {
            canonical(row["output"]) for row in map(json.loads, stream)
            if row.get("task_type", "").startswith(("translation_", "conversation"))
            or ("task_type" not in row and row["instruction"].startswith("Translate into "))
        }
    n, correct, blank, stopped, other_training_answer = (Counter() for _ in range(5))
    grounding = Counter()
    for task in dict.fromkeys(args.split or BENCHMARKS):
        rows = [json.loads(line) for line in (SFT_DATA / f"{task}.jsonl").read_text(encoding="utf-8").splitlines()]
        if not rows:
            raise ValueError(f"No references in {task}")
        with (dest / f"{task}.jsonl").open("w", encoding="utf-8") as stream, torch.inference_mode():
            for start in range(0, len(rows), 8):
                batch = rows[start:start + 8]
                prompts = [format_chatml_record(r["instruction"], r["input"])["prompt_text"] for r in batch]
                inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
                tokens = model.generate(**inputs, do_sample=False, max_new_tokens=16 if task.startswith("script") else 48,
                                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                answer_tokens = tokens[:, inputs.input_ids.shape[1]:]
                predictions = tok.batch_decode(answer_tokens, skip_special_tokens=True)
                first_tokens = answer_tokens[:, 0].tolist()
                for row, prediction, first_token in zip(batch, predictions, first_tokens, strict=True):
                    prediction = prediction.split("<|im_end|>")[0].strip()
                    label = row["output"] if task.startswith("script") else row["task_type"]
                    normalized_prediction = canonical(prediction)
                    match = (prediction == row["output"] if task.startswith("script")
                             else normalized_prediction == canonical(row["output"]))
                    if task == "grounding_test":
                        label += "/" + row["script"]
                        match = prediction == row["output"]
                        if row["output"] == "UNKNOWN":
                            grounding["missing_information_prompts"] += 1
                            grounding["answered_unknown"] += int(match)
                            grounding["invented_numeric_answer"] += int(any(c.isdecimal() for c in prediction))
                        else:
                            grounding["answerable_prompts"] += 1
                            grounding["copied_correct_number"] += int(match)
                            grounding["unnecessary_abstention"] += int(prediction == "UNKNOWN")
                    n[label] += 1
                    correct[label] += int(match)
                    blank[label] += int(not prediction)
                    immediate_eos = first_token == tok.eos_token_id
                    stopped[label] += int(immediate_eos)
                    matches_other_answer = bool(prediction and not match and task not in
                                                ("script_identification_test", "grounding_test")
                                                and normalized_prediction in training_answers)
                    other_training_answer[label] += int(matches_other_answer)
                    stream.write(json.dumps(dict(**row, prediction=prediction, normalized_exact_match=match,
                                                 immediate_eos=immediate_eos,
                                                 matches_other_training_answer=matches_other_answer),
                                            ensure_ascii=False) + "\n")
    scores = {key: {"normalized_exact_matches": correct[key], "total": count,
                    "blank_predictions": blank[key], "immediate_eos": stopped[key],
                    "matches_other_training_answer": other_training_answer[key]}
              for key, count in n.items()}
    (dest / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    (dest / "grounding_scores.json").write_text(json.dumps(grounding, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
