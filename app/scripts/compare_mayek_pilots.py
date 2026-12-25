"""Compare the fixed Mayek evaluation prompts and score each new training group."""
import json
from pathlib import Path
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[2] / "artifacts/models"
OLD = ROOT / "meitei-lon-v1.6-script-pilots-25ep/mni-Mtei"
NEW = ROOT / "meitei-lon-v1.7-mayek-25ep/mni-Mtei"


def read(path):
    return json.loads(path.read_bytes())


def check():
    before, after = [read(p / "cases.json") for p in (OLD, NEW)]
    assert len(before) == 46 and len(after) == 161
    assert before[:32] == after[:32] and before[32:] == after[147:]
    assert len({r["input"] for r in after}) == 161
    assert len({r["output"] for r in after[:147]}) == 49
    assert all(r["output"] == after[49 + i*2]["output"] == after[50 + i*2]["output"]
               for i, r in enumerate(after[:49]))
    args = [read(p / "inputs.json") for p in (OLD, NEW)]
    for k in ("seed", "learning_rate", "num_train_epochs", "per_device_train_batch_size",
              "lr_scheduler_type", "warmup_steps", "gradient_accumulation_steps"):
        assert args[0]["arguments"][k] == args[1]["arguments"][k], k
    for k in ("starting_adapter_sha256", "base_sha256", "tokenizer_sha256"):
        assert args[0]["archive"][k] == args[1]["archive"][k]
    print("Verified matching model inputs, training settings and all 46 original prompts.")


def score(rows):
    matches = sum(r["exact_match"] for r in rows)
    return f"{matches}/{len(rows)} ({matches/len(rows):.1%})"


def report():
    check()
    old, new = [read(p / "predictions.json") for p in (OLD, NEW)]
    for p, rows, steps in [(OLD, old, 275), (NEW, new, 1225)]:
        assert read(p / "trainer_state.json")["global_step"] == steps
        for case, r in zip(read(p / "cases.json"), rows, strict=True):
            assert all(r[k] == v for k, v in case.items())
            assert r["exact_match"] == (normalize("NFC", r["prediction"]) == normalize("NFC", r["output"]))
    lines = ["# English to Meitei Mayek · 25 epochs", "",
             "Both runs started from v1.3. The larger dataset increased optimizer updates from 275 to 1,225. This comparison measures the combined change in data and updates. Each target has one original English prompt and two generated variants. The 17 additions include one approved film translation and 16 turns from reviewed dialogues. The turns were separated and the English variants were written without independent native review.", "",
             "Exact match uses Unicode NFC after trimming generated text. Both runs used greedy decoding with up to 48 new tokens. The eight rewordings and six unseen sentences are unchanged. They have been evaluated in previous experiments.", "",
             "| Prompt group | Earlier run | Expanded run |", "| --- | ---: | ---: |"]
    for label, a, b in [
        ("All training prompts", old[:32], new[:147]),
        ("Original training prompts", old[:32], new[:32]),
        ("Additional source prompts", [], new[32:49]),
        ("Generated English variants", [], new[49:147]),
        ("Held-out paraphrases", old[32:40], new[147:155]),
        ("Unseen sentences", old[40:], new[155:])]:
        lines.append(f"| {label} | {score(a) if a else '—'} | {score(b)} |")
    print("\n".join(lines[-6:]))
    refs = {r["output"]: r["input"] for r in new[:49]}
    for label, start, end in [("Paraphrases",147,155),("Unseen sentences",155,161),
                              ("Original training prompts",0,32),("Additional source prompts",32,49),
                              ("English variants",49,147)]:
        lines.extend(["", f"## {label}", "", "| English | Reference | Prediction | Exact | Training source for a different answer |",
                      "| --- | --- | --- | --- | --- |"])
        for r in new[start:end]:
            pred = r["prediction"]
            other = refs.get(pred, "") if not r["exact_match"] else ""
            cells = [r["input"], r["output"], pred, "Yes" if r["exact_match"] else "No", other]
            lines.append("| " + " | ".join(x.replace("|", "&#124;").replace("\n", "<br>") for x in cells) + " |")
    (NEW / "comparison.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    report()

