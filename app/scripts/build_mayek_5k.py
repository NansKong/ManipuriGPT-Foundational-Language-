"""Build a 5,000-unique-DT + 147-reviewed Meitei Mayek dataset (v1.9-mayek-5k)."""
import json
import random
from pathlib import Path

from app.scripts.build_mayek_500 import CORPUS, SOURCE, stream
from app.sft.splits import canonical
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
V18 = ROOT / "artifacts/models/meitei-lon-v1.8-mayek-500"
OUT = ROOT / "artifacts/models/meitei-lon-v1.9-mayek-5k"


def main():
    v18_train = [json.loads(l) for l in (V18 / "train.jsonl").read_text("utf-8").splitlines() if l.strip()]
    v18_cases = json.loads((V18 / "cases.json").read_text("utf-8"))
    held_out = [c for c in v18_cases if c.get("split") != "training"]
    reviewed = [dict(r, split="training") for r in v18_train if not r["id"].startswith("DT/")]

    forbidden = {canonical(r[k]) for r in held_out + reviewed for k in ("input", "output")}
    for f in [*CORPUS.glob("*/*.jsonl"), CORPUS / "translation_alignment_review.jsonl"]:
        for line in f.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("input", "output", "english", "english_gloss"):
                if row.get(k):
                    forbidden.add(canonical(row[k]))

    tok = Tokenizer.from_file(str(ROOT / "artifacts/tokenizers/Meitei-lon-32k-sp-compatible/tokenizer.json"))
    candidates = list(stream("train"))
    rng = random.Random(519)
    rng.shuffle(candidates)

    dt_rows = []
    template = reviewed[0]
    for i, eng, mtei in candidates:
        ce, cm = canonical(eng), canonical(mtei)
        if ce == cm or ce in forbidden or cm in forbidden:
            continue
        if len(tok.encode(mtei, add_special_tokens=False).ids) >= 45:
            continue
        forbidden.add(ce)
        forbidden.add(cm)
        key = f"DT/train/{i}"
        dt_rows.append(
            dict(
                template,
                id=key,
                source=key,
                input=eng,
                output=mtei,
                evidence=f"DayanandaThokchom/english-TO-meitei-mayek@{SOURCE.name} train row {i} (zero-based), filtered, unreviewed",
                split="training",
            )
        )
        if len(dt_rows) == 5000:
            break

    if len(dt_rows) < 5000:
        raise RuntimeError(f"Only found {len(dt_rows)} eligible unique DT rows")

    train = reviewed + dt_rows
    rng.shuffle(train)

    # Evaluate on all held-out cases + a 200-row sample of training (50 reviewed + 150 DT)
    eval_train = reviewed[:50] + dt_rows[:150]
    cases = eval_train + held_out

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "split"}, ensure_ascii=False) + "\n" for r in train),
        encoding="utf-8",
    )
    (OUT / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Built {OUT}: train={len(train)} ({len(reviewed)} reviewed + {len(dt_rows)} unique DT), eval_cases={len(cases)}")


if __name__ == "__main__":
    main()

