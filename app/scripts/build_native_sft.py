"""Build the native-reviewed Meitei-lon seed from explicit bilingual decisions."""
import json
import re
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.sft.splits import canonical
from app.training.meitei_lon import LEGACY_SFT_DATA, NATIVE_SFT_DATA as SFT_DATA, ROOT, TRAINING_DATA, file_digest

APPROVED = ROOT / "app/corpus/native_sft_approved_v1.jsonl"
LABELS = {"mni-Mtei": "Meitei-lon in Meitei Mayek", "mni-Beng": "Meitei-lon in Bengali script",
          "mni-Latn": "Romanized Meitei-lon", "en": "English"}
SHORT = {"mni-Mtei": "mm", "mni-Beng": "bn", "mni-Latn": "latn", "en": "en"}
TESTS = ("script_identification_test", "romanized_translation_test",
         "native_speaker_translation_test", "native_speaker_conversation_test")


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path, content):
    if path.is_file() and path.read_bytes() == content:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(content)
        temporary = Path(stream.name)
    temporary.replace(path)


def validate_form(tag, text):
    if not text.strip() or any(unicodedata.category(c) in {"Cc", "Co", "Cs"} or c == "\ufffd" for c in text):
        raise ValueError(f"Empty or corrupt text in {text!r}")
    if tag in ("mni-Mtei", "mni-Beng"):
        expected, other = ("MEETEI MAYEK", "BENGALI") if tag == "mni-Mtei" else ("BENGALI", "MEETEI MAYEK")
        names = [unicodedata.name(c, "") for c in text]
        if not any(n.startswith(expected + " LETTER") for n in names) or any(n.startswith(other) for n in names):
            raise ValueError(f"Unexpected script in {tag}: {text}")
    elif tag not in ("en", "mni-Latn") or not re.search("[A-Za-z]", text):
        raise ValueError(f"Unexpected language/script tag or text: {tag}, {text}")


def build():
    sources = read_rows(APPROVED)
    by_id = {s["id"]: s for s in sources}
    if len(by_id) != len(sources):
        raise ValueError("Repeated source ID")
    parent = json.loads((TRAINING_DATA / "manifest.json").read_text(encoding="utf-8"))
    occupied = {}
    benchmarks = {}
    for name in TESTS:
        path = LEGACY_SFT_DATA / f"{name}.jsonl"
        if file_digest(path) != parent["sft"][name]["sha256"]:
            raise ValueError(f"Held-out benchmark changed: {name}")
        benchmarks[name] = path.read_bytes()
        for row in read_rows(path):
            for field in ("input", "output"):
                occupied[canonical(row[field])] = "test"

    splits = {"train": [], "validation": []}
    prompts = set()
    for s in sources:
        sid, split, forms = s["id"], s["split"], s["forms"]
        if split not in splits or not s["reviewer"].strip() or not s["evidence"].strip():
            raise ValueError(f"Incomplete decision: {sid}")
        dialogue = "replies" in s
        if dialogue and (not forms or forms.keys() != s["replies"].keys()
                         or "en" in forms or not s["situation"].strip()):
            raise ValueError(f"Incomplete dialogue: {sid}")
        for turn in [forms, s["replies"]] if dialogue else [forms]:
            for tag, value in turn.items():
                validate_form(tag, value)
                if occupied.setdefault(canonical(value), split) != split:
                    raise ValueError(f"Text shared across splits at {sid}")

        def emit(suffix, task, instruction, text, answer, basis):
            prompt = (instruction, canonical(text))
            if prompt in prompts:
                raise ValueError(f"Repeated task prompt at {sid}")
            prompts.add(prompt)
            splits[split].append(dict(id=f"{sid}/{suffix}", source=sid, task_type=task, language="mni",
                instruction=instruction, input=text, output=answer, evidence=s["evidence"],
                reviewer=s["reviewer"], derivation=basis))

        if dialogue:
            for tag, question in forms.items():
                emit(f"conversation/{tag}", "conversation",
                     f"{s['situation']} Reply naturally in {LABELS[tag]}.", question,
                     s["replies"][tag], "native_authored_dialogue")
            continue

        src = s["source_tag"]
        if len(forms) < 2 or src not in forms or not isinstance(s["reverse"], bool):
            raise ValueError(f"Invalid pair: {sid}")
        if len(forms) > 2 and src != "en":
            raise ValueError(f"Multiscript translations require a shared English gloss: {sid}")
        directions = []
        for dst in forms:
            if dst != src:
                directions.append((src, dst))
                if s["reverse"]:
                    directions.append((dst, src))
        for a, b in directions:
            operation = "translation" if "en" in (a, b) else "script_conversion"
            verb = "Translate into" if operation == "translation" else "Rewrite in"
            instruction = f"{verb} {LABELS[b]}."
            if s.get("register") and b != "en":
                instruction += f" Use {s['register']} speech."
            if "context_id" in s:
                context = by_id[s["context_id"]]
                if context["split"] != split or a not in context["forms"]:
                    raise ValueError(f"Invalid context for {sid}")
                instruction += f" Context from the same dialogue: {context['forms'][a]}"
            direction = f"{SHORT[a]}_to_{SHORT[b]}"
            emit(direction, f"{operation}_{direction}", instruction, forms[a], forms[b],
                 "reviewed_direction" if a == src else "reversed_reviewed_pair")
        for tag, value in forms.items():
            if tag != "en":
                emit(f"identify/{tag}", "script_identification",
                     "Identify the writing system of this Meitei-lon text. Answer with mni-Mtei, mni-Beng or mni-Latn.",
                     value, tag, "script_label_from_reviewed_form")

    if not all(splits.values()):
        raise ValueError("Empty training or validation split")
    SFT_DATA.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        save(SFT_DATA / f"{name}.jsonl", data.encode("utf-8"))
    combined = json.dumps(splits, ensure_ascii=False, indent=2) + "\n"
    save(SFT_DATA / "meitei_lon_fine_tuning.json", combined.encode("utf-8"))
    for name, data in benchmarks.items():
        save(SFT_DATA / f"{name}.jsonl", data)
    manifest = {k: parent[k] for k in ("corpus", "tokenizer_sha256", "primary_language", "corpus_base_revision")}
    manifest.update(dataset="Meitei-lon Native SFT Seed v1", reviewed_pairs=len(sources),
        source_files={APPROVED.relative_to(ROOT).as_posix(): file_digest(APPROVED)},
        shared_translation_pairs_train_vs_heldout=0, historical_benchmarks=list(TESTS),
        sft={name: {"rows": len(rows), "sha256": file_digest(SFT_DATA / f"{name}.jsonl")}
             for name, rows in splits.items()})
    manifest["sft"].update({name: parent["sft"][name] for name in TESTS})
    review = ["# Meitei-lon Native SFT Seed v1", "",
              "All source pairs are listed below. Each entry cites a native-speaker decision. "
              "Each reviewed form is printed below. The training files also label "
              "derived reverse translations and writing-system identification examples.", "",
              "The Bengali-script conversion is used only in the reviewed direction. The validation "
              "file tests one fenugreek sentence in three ways. The four older benchmark files "
              "are retained separately for historical comparisons.", ""]
    for s in sources:
        review.extend([f"## {s['id']} ({s['split']})", ""])
        if "situation" in s:
            review.extend([s["situation"], ""])
        for tag, value in s["forms"].items():
            review.append(f"- **{LABELS[tag]}** — {value}")
            if "replies" in s:
                review.append(f"  - Reply — {s['replies'][tag]}")
        if "context_id" in s:
            review.append(f"- Dialogue context — {s['context_id']}")
        if "register" in s:
            review.append(f"- Meitei-lon register — {s['register']}")
        if "review_note" in s:
            review.append(f"- Native-speaker note — {s['review_note']}")
        review.extend([f"- Review record — {s['evidence']}", ""])
    save(SFT_DATA / "approved_pairs.md", "\n".join(review).encode("utf-8"))
    save(SFT_DATA / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(f"{len(sources)} reviewed pairs, {len(splits['train'])} training rows, "
          f"{len(splits['validation'])} validation rows in {SFT_DATA}")


if __name__ == "__main__":
    build()
