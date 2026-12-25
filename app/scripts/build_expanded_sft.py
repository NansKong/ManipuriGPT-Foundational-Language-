"""Build a mixed Meitei-lon release without changing the native-reviewed source."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
import unicodedata

import pyarrow.parquet as pq

from app.scripts.build_native_sft import APPROVED, LABELS, SHORT, TESTS, build as build_seed, read_rows, save
from app.sft.splits import canonical
from app.training.meitei_lon import LEGACY_SFT_DATA, NATIVE_SFT_DATA, ROOT, SFT_DATA, TRAINING_DATA, file_digest

REV = "ba216439cfc272bbc940c5ab1cec5556937604a3"
REPO = "https://huggingface.co/datasets/openlanguagedata/oldi_seed"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
RAW = TRAINING_DATA / "external-sources/oldi_seed" / REV
OLDI_REVIEW = ROOT / "app/corpus/oldi_native_review.json"
HASHES = {"eng_Latn": "53f86369419163b6fa7bfad7e349be84c02c601d7190927ff4e1953c49913009",
          "mni_Beng": "c76b7dc4035d5fd75b3c50625e3bedb8ef01b97a99f071785722ec30b2f5d7e2"}


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def rank(value):
    return sha256(str(value).encode()).digest()


def script_pairs():
    rows = []
    seen = {}
    for s in read_rows(APPROVED):
        if s["split"] != "train":
            continue
        for part in ("forms", "replies"):
            forms = {k: v for k, v in s.get(part, {}).items() if k != "en"}
            if len(forms) != 3:
                continue
            for a, text in forms.items():
                for b, target in forms.items():
                    if a == b:
                        continue
                    direction = f"{SHORT[a]}_to_{SHORT[b]}"
                    # Contrastive dialogues can share a question and have different replies.
                    key = (direction, text)
                    if key in seen:
                        if seen[key] != target:
                            raise ValueError(f"Conflicting script conversions for {s['id']}")
                        continue
                    seen[key] = target
                    rows.append(dict(id=f"{s['id']}/{part}/{direction}", source=s["id"],
                        language="mni", task_type=f"script_conversion_{direction}",
                        instruction=f"Rewrite in {LABELS[b]}.", input=text, output=target,
                        reviewer=s["reviewer"], evidence=s["evidence"], derivation="aligned_reviewed_forms"))
    return rows


def market_dialogues():
    market = next(s for s in read_rows(APPROVED) if s["id"] == "N007")
    rows = []
    for tag, question in market["forms"].items():
        digits = {"mni-Mtei": "꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹", "mni-Beng": "০১২৩৪৫৬৭৮৯",
                  "mni-Latn": "0123456789"}[tag]
        numerals = str.maketrans("0123456789", digits)
        original = "45".translate(numerals)
        if market["replies"][tag].count(original) != 1:
            raise ValueError("Update the price template to match the reviewed N007 reply")
        for i, price in enumerate((32, 58, 64, 79)):
            amount = str(price).translate(numerals)
            for missing in (False, True):
                items = [f"{'Beans' if missing else 'Rice'} {amount}",
                         "Tea " + str(price+16).translate(numerals)]
                if i % 2:
                    items.reverse()
                text = "Prices per kilo in rupees: " + ", ".join(items) + ".\n" + question
                kind = "unknown" if missing else "answerable"
                rows.append(dict(id=f"N007/price/{tag}/{price}/{kind}", source="N007", language="mni",
                    task_type="grounded_dialogue_"+kind, script=tag, input=text,
                    instruction=f"Use this stall's price list. Reply naturally in {LABELS[tag]}. "
                                "If the requested price is missing, reply UNKNOWN.",
                    output="UNKNOWN" if missing else market["replies"][tag].replace(original, amount),
                    evidence=market["evidence"], derivation="synthetic_price_from_reviewed_dialogue"))
    return rows


def external_pairs(blocked):
    reviews = json.loads(OLDI_REVIEW.read_text(encoding="utf-8"))
    versions = []
    for lang, digest in HASHES.items():
        path = RAW / f"{lang}.jsonl"
        if file_digest(path) != digest:
            raise ValueError(f"Expected pinned OLDI file {path}")
        rows = read_rows(path)
        by_id = {r["id"]: r for r in rows}
        if len(rows) != len(by_id):
            raise ValueError(f"Duplicate sentence ID in {lang}")
        versions.append(by_id)
    en, bn = versions
    if en.keys() != bn.keys():
        raise ValueError("OLDI language files have different sentence IDs")
    # Never reintroduce a known legacy alignment or expose a reserved text.
    for name in ("train", "validation"):
        for row in read_rows(LEGACY_SFT_DATA / f"{name}.jsonl"):
            if row["task_type"].startswith("translation"):
                blocked.update(canonical(row[k]) for k in ("input", "output"))
    for name in ("train", "validation", "test"):
        table = pq.read_table(TRAINING_DATA / "corpus/data" / f"{name}.parquet", columns=["text"])
        blocked.update(map(canonical, table["text"].to_pylist()))

    articles = defaultdict(list)
    for i in sorted(en):
        a, b = en[i], bn[i]
        if a["url"] != b["url"] or (a["iso_639_3"], b["iso_639_3"], b["iso_15924"]) != ("eng","mni","Beng"):
            raise ValueError(f"Unexpected alignment at OLDI row {i}")
        x, y = a["text"].strip(), b["text"].strip()
        review = reviews.get(f"oldi/{i}")
        if review:
            if (x, y) != (review["english"], review["original"]):
                raise ValueError(f"Reviewed OLDI text changed at {i}")
            x = review.get("english_replacement", x)
            y = review.get("replacement", y)
        # A terminal danda does not need a joiner. Preserve joiners within words.
        y = re.sub(r"\u200d+(?=।$)", "", y)
        # A reviewed sentence can end with punctuation inside a closing quote.
        endings = (t.rstrip('"”') if review else t for t in (x, y))
        if not all(5 <= len(t.split()) <= 32 and t.endswith((".", "?", "!", "।")) for t in endings):
            continue
        if any(unicodedata.category(c) in {"Cc", "Co", "Cs"} or c == "\ufffd" for c in x+y):
            continue
        if not re.search(r"[A-Za-z]", x) or len(re.findall(r"[\u0980-\u09ff]", y)) < 12 or re.search(r"[A-Za-z\uabc0-\uabff]", y):
            continue
        if max(len(x.split()), len(y.split())) > 2.5 * min(len(x.split()), len(y.split())):
            continue
        def numbers(t):
            return sorted("".join(str(unicodedata.decimal(c)) for c in n) for n in re.findall(r"\d+", t))
        if numbers(x) != numbers(y):
            continue
        keys = {canonical(x), canonical(y)}
        if keys & blocked:
            continue
        blocked.update(keys)
        articles[a["url"]].append(dict(id=f"oldi/{i}", english=x, meitei_bengali=y, article=a["url"]))
    # Whole articles stay together. Draw one sentence per article before drawing a second.
    bags = defaultdict(list)
    for j, article in enumerate(sorted(articles, key=rank)):
        split = "validation" if j % 10 == 0 else "train"
        group = sorted(articles[article], key=lambda r: rank(r["id"]))
        bags[split].extend(enumerate(group))
    active, reserve = {}, []
    for split, cap in (("train", 240), ("validation", 32)):
        active[split] = []
        ordered = sorted(bags[split], key=lambda p: (p[0], rank(p[1]["id"])))
        for j, (_, r) in enumerate(ordered):
            source = dict(article=r["article"], dataset_revision=REPO+"/tree/"+REV, license=LICENSE,
                          attribution="NLLB Team and OLDI; original Wikipedia article contributors",
                          review_status="external_professional_translation")
            review = reviews.get(r["id"])
            if review:
                if review["action"] == "hold":
                    continue
                source.update(reviewer="project_owner_native_speaker", evidence=review["evidence"],
                              review_status="native_"+review["action"])
            if j >= cap:
                reserve.append({**r, **source, "reserved_split": split})
                continue
            en_to_bn = j % 4 != 3
            direction = "en_to_bn" if en_to_bn else "bn_to_en"
            active[split].append(dict(id=r["id"]+"/"+direction, source=r["id"], language="mni",
                task_type="translation_"+direction,
                instruction="Translate into Meitei-lon in Bengali script." if en_to_bn else "Translate into English.",
                input=r["english"] if en_to_bn else r["meitei_bengali"],
                output=r["meitei_bengali"] if en_to_bn else r["english"], **source))
    return active, reserve


# Fictional notices. Entire situations are reserved so validation/test don't reuse training notices.
NOTICES = {
    "train": [("bus route","fare in rupees"), ("parcel","weight in grams"), ("bus","seat number"),
              ("class","room number"), ("book","page count"), ("basket","price in rupees"),
              ("box","number of pencils"), ("shop","closing hour"), ("locker","key number"),
              ("race","runner number")],
    "validation": [("ferry","ticket price"), ("workshop","table number"), ("library shelf","book count")],
    "grounding_test": [("school trip","number of pupils"), ("market stall","rent in rupees"),
                       ("train","platform number"), ("meeting","starting hour")],
}


def grounding():
    result = defaultdict(list)
    for split, cases in NOTICES.items():
        for case, field in cases:
            stem = case.replace(" ", "-")
            for tag, digits in (("mni-Mtei","꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹"), ("mni-Beng","০১২৩৪৫৬৭৮৯"), ("mni-Latn","0123456789")):
                seed = int.from_bytes(rank(case+tag)[:2], "big")
                numerals = str.maketrans("0123456789", digits)
                # Include plausible distractors and balance target position across notices.
                ids = ["A", "B", "C"]
                target = ids[seed % 3]
                different = ids[(seed + 1) % 3]
                values = {key: str(5 + (seed + 3*i) % 15).translate(numerals) for i,key in enumerate(ids)}
                for missing in (False, True):
                    absent = target if missing else different
                    entries = [f"{case} {key} — {field}: {values[key]}" for key in ids if key != absent]
                    text = "\n".join(entries) + f"\nWhat is the {field} for {case} {target}?"
                    kind = "unknown" if missing else "answerable"
                    result[split].append(dict(id=f"notice/{stem}/{tag}/{kind}", source="notice/"+stem,
                        language="mni", script=tag, task_type="grounding_"+kind,
                        instruction="Use only the supplied notice. Copy the requested number exactly as written. "
                                    "If the notice omits it, reply UNKNOWN.",
                        input=text, output="UNKNOWN" if missing else values[target],
                        derivation="synthetic_structured_notice"))
    return result


def build():
    build_seed()
    manifest = json.loads((NATIVE_SFT_DATA / "manifest.json").read_bytes())
    splits = {s: read_rows(NATIVE_SFT_DATA / f"{s}.jsonl") for s in ("train", "validation")}
    splits["train"].extend(script_pairs())
    splits["train"].extend(market_dialogues())
    blocked = set()
    for rows in [*splits.values(), *(read_rows(NATIVE_SFT_DATA / f"{t}.jsonl") for t in TESTS)]:
        blocked.update(canonical(r[k]) for r in rows for k in ("input","output"))
    external, reserve = external_pairs(blocked)
    notices = grounding()
    for split, rows in splits.items():
        rows.extend(external[split])
        rows.extend(notices[split])
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate row ID")
        if len({(r["instruction"], canonical(r["input"])) for r in rows}) != len(rows):
            raise ValueError("Duplicate instruction and input")
    if {r["source"] for r in splits["train"]} & {r["source"] for r in splits["validation"]}:
        raise ValueError("Source shared across splits")
    SFT_DATA.mkdir(parents=True,exist_ok=True)
    for name in TESTS:
        save(SFT_DATA / f"{name}.jsonl", (NATIVE_SFT_DATA / f"{name}.jsonl").read_bytes())
    for name, rows in {**splits, "grounding_test":notices["grounding_test"]}.items():
        path = SFT_DATA / f"{name}.jsonl"
        save(path,jsonl(rows))
        manifest["sft"][name] = dict(rows=len(rows), sha256=file_digest(path))
    save(SFT_DATA / "meitei_lon_fine_tuning.json",(json.dumps(splits,indent=2,ensure_ascii=False)+"\n").encode())
    save(SFT_DATA / "additional_translation_pairs.jsonl",jsonl(reserve))
    manifest["source_files"][OLDI_REVIEW.relative_to(ROOT).as_posix()] = file_digest(OLDI_REVIEW)
    manifest.update(dataset="Meitei-lon Expanded SFT v2", oldi_revision=REV,
                    oldi_input_sha256=HASHES, oldi_reserve_pairs=len(reserve),
                    external_translation_rows={s:len(v) for s,v in external.items()},
                    task_counts={s:dict(Counter(r["task_type"] for r in rows)) for s, rows in splits.items()})
    save(SFT_DATA / "manifest.json",(json.dumps(manifest,indent=2)+"\n").encode())
    print({s:len(rows) for s,rows in splits.items()}, "external", manifest["external_translation_rows"],
          "reserve", len(reserve), "grounding test",len(notices["grounding_test"]))


if __name__ == "__main__":
    build()
