"""
Seed Dataset module for ManipuriGPT Phase 8 SFT (`app/sft/seed_dataset.py`).
Provides seed instruction-response records across all supported task types.
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from app.sft.config import RAW_DATA_DIR
from app.sft.dataset_builder import SFTRecordBuilder


def get_default_seed_records() -> List[Dict[str, Any]]:
    """Returns initial seed records across all 6 SFT task types."""
    return [
        # Translation
        SFTRecordBuilder.build_record(
            instruction="Translate the following English sentence to Meetei Mayek script.",
            input_text="The weather is very pleasant today.",
            output_text="ꯉꯁꯤ ꯅꯣꯡꯖꯨ-ꯅꯨꯡꯁꯥ ꯑꯁꯤ ꯌꯥꯝꯅꯥ ꯅꯨꯡꯉꯥꯏꯕꯥ ꯅꯨꯃꯤꯠ ꯑꯃꯅꯤ꯫",
            task_type="translation",
            source="dayananda_meitei_english",
            script="meitei_mayek",
            difficulty="easy",
        ),
        SFTRecordBuilder.build_record(
            instruction="Translate this Manipuri (Meetei Mayek) sentence into English.",
            input_text="ꯑꯩꯈꯣꯏ ꯁꯥꯟꯅꯕꯨꯡꯗꯥ ꯁꯥꯟꯅꯔꯤ꯫",
            output_text="We are playing in the playground.",
            task_type="translation",
            source="dayananda_meitei_english",
            script="meitei_mayek",
            difficulty="easy",
        ),
        SFTRecordBuilder.build_record(
            instruction="Translate the following Manipuri Bengali script sentence to Meetei Mayek.",
            input_text="ঐখোই লৈবাক Manipur নি।",
            output_text="ꯑꯩꯈꯣꯏ ꯂꯩꯕꯥꯛ ꯃꯅꯤꯄꯨꯔꯅꯤ꯫",
            task_type="translation",
            source="joyson_parallel",
            script="multi_script",
            difficulty="medium",
        ),
        # Conversation
        SFTRecordBuilder.build_record(
            instruction="Respond naturally to the greeting in Manipuri (Meetei Mayek).",
            input_text="ꯅꯪꯒꯤ ꯃꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?",
            output_text="ꯑꯩꯒꯤ ꯃꯃꯤꯡ ꯃꯅꯤꯄꯨꯔ-ꯖꯤꯄꯤꯇꯤ ꯀꯧꯏ꯫ ꯑꯩꯅꯥ ꯅꯪꯕꯨ ꯀꯔꯤ ꯃꯇꯦꯡ ꯄꯥꯡꯕꯥ ꯉꯃꯒꯅꯤ?",
            task_type="conversation",
            source="m003_conversational_course",
            script="meitei_mayek",
            difficulty="easy",
        ),
        SFTRecordBuilder.build_record(
            instruction="Respond politely in Manipuri.",
            input_text="ꯅꯨꯡꯉꯥꏏꯖꯔꯤ, ꯅꯪ ꯀꯝꯗꯧꯅꯥ ꯂꯩꯔꯤꯕꯒꯦ?",
            output_text="ꯑꯩ ꯅꯨꯡꯉꯥꯏꯅꯥ ꯂꯩꯔꯤ꯫ ꯅꯉꯅꯥ ꯀꯃꯧꯅꯥ ꯂꯩꯔꯤꯕꯒꯦ?",
            task_type="conversation",
            source="m021_intensive_course",
            script="meitei_mayek",
            difficulty="easy",
        ),
        # Q&A
        SFTRecordBuilder.build_record(
            instruction="Answer the following question about Manipuri literature.",
            input_text="Who is known as the father of modern Manipuri literature?",
            output_text="Khwairakpam Chaoba Singh is widely regarded as one of the pioneers of modern Manipuri literature. His writings played a major role in shaping modern Manipuri literary traditions and inspired many later authors.",
            task_type="qa",
            source="m016_critical_essays",
            script="latin",
            difficulty="medium",
        ),
        SFTRecordBuilder.build_record(
            instruction="Answer the question in Meetei Mayek script.",
            input_text="ꯃꯅꯤꯄꯨꯔꯒꯤ ꯀꯣꯅꯨꯡ ꯀꯔꯤꯅꯣ?",
            output_text="ꯃꯅꯤꯄꯨꯔꯒꯤ ꯀꯣꯅꯨꯡ ꯏꯝꯐꯥꯜꯅꯤ꯫",
            task_type="qa",
            source="general_knowledge",
            script="meitei_mayek",
            difficulty="easy",
        ),
        # Grammar
        SFTRecordBuilder.build_record(
            instruction="Explain the verb suffix '-গে' (-ge) in Manipuri grammar.",
            input_text="Analyze the suffix in 'চাগে' (chage).",
            output_text="In Manipuri grammar, the verbal suffix '-গে' (-ge) expresses intention, desire, or future action by the speaker (e.g. 'চাগে' = 'I intend to eat' / 'let me eat').",
            task_type="grammar",
            source="m011_grammar_composition",
            script="meitei_mayek",
            difficulty="hard",
        ),
        # Definitions
        SFTRecordBuilder.build_record(
            instruction="Provide the definition and usage of the term in Manipuri culture.",
            input_text="Lai Haraoba (ꯂꯥꯏ ꯍꯔꯥꯎꯕꯥ)",
            output_text="Lai Haraoba is a traditional ritualistic festival of the Meetei community celebrated to appease and worship the sylvan deities (Umang Lai).",
            task_type="definitions",
            source="m008_verbal_dict",
            script="multi_script",
            difficulty="medium",
        ),
        # Summarization
        SFTRecordBuilder.build_record(
            instruction="Summarize the key theme of the following Manipuri folktale passage.",
            input_text="হেনৌনু জাম্বিগী ৱারী অসি মপান লৈবাকগী রাজকুমারগা মাগী নুংশিবা অমসুং থৱায়গী ইচে-ইচলগী খাংবা ক্যানবা মরক্তা শেমখিবা ৱারীনী।",
            output_text="The story highlights love, resilience, and family devotion between Henunu Jambi and the prince.",
            task_type="summarization",
            source="m001_folktales",
            script="bengali",
            difficulty="medium",
        ),
    ]


def generate_seed_dataset(force_overwrite: bool = False) -> Path:
    """Generates initial seed dataset unless existing file is present (Point 1)."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_file = RAW_DATA_DIR / "sft_seed_raw.jsonl"

    if seed_file.exists() and not force_overwrite:
        print(f"[Seed Generator] Preserving existing raw seed file: {seed_file}")
        return seed_file

    print("[Seed Generator] Writing fresh multi-script SFT seed records...")
    records = get_default_seed_records()
    with open(seed_file, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return seed_file
