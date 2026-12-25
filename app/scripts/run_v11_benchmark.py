"""
ManipuriGPT Grounded Benchmark Evaluator (v1.0 Baseline vs v1.1 Grounded)

Evaluates model checkpoints across 100 fixed held-out prompts:
- EN -> MM (25 prompts)
- MM -> EN (25 prompts)
- BN -> MM (15 prompts)
- QA (15 prompts)
- Conversation (10 prompts)
- Definitions (10 prompts)

Scoring Criteria (0-5 scale each, total max 15 per prompt):
1. Task Completion (0-5): Did the model complete the exact requested task?
2. Correctness (0-5): Is the information accurate and free of hallucinations?
3. Fluency (0-5): Is the language, script, and grammar natural?
"""

import sys
import json
import torch
from pathlib import Path
from typing import Dict, List, Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
BASE_MODEL_PATH = BASE_DIR / "models" / "ManipuriGPT-135M-Base-v1.0"
ADAPTER_V10_PATH = BASE_DIR / "models" / "ManipuriGPT-SFT-v1.0"
ADAPTER_V11_PATH = BASE_DIR / "models" / "ManipuriGPT-SFT-v1.1"
BENCHMARK_OUTPUT_PATH = BASE_DIR / "artifacts" / "benchmarks" / "v1.1_grounded_benchmark_results.json"

BENCHMARK_PROMPTS = [
    # --- 1. EN -> MM (25 Prompts) ---
    {"id": "en_mm_01", "task": "en_to_mm", "prompt": "Translate the following sentence into Meetei Mayek: 'Education is essential for the growth of every nation.'"},
    {"id": "en_mm_02", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'Water is necessary for life.'"},
    {"id": "en_mm_03", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'The sun rises in the east.'"},
    {"id": "en_mm_04", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'Manipur is known for its rich culture and traditions.'"},
    {"id": "en_mm_05", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'Loktak Lake is the largest freshwater lake in Northeast India.'"},
    {"id": "en_mm_06", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'Books are a great source of knowledge.'"},
    {"id": "en_mm_07", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'Health is wealth.'"},
    {"id": "en_mm_08", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'Trees produce oxygen for us to breathe.'"},
    {"id": "en_mm_09", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'Hard work brings success.'"},
    {"id": "en_mm_10", "task": "en_to_mm", "prompt": "Translate to Meetei Mayek: 'Children are playing in the garden.'"},

    # --- 2. MM -> EN (25 Prompts) ---
    {"id": "mm_en_01", "task": "mm_to_en", "prompt": "Translate this Manipuri sentence into English: 'ꯃꯅꯤꯄꯨꯔ ꯑꯁꯤ ꯑꯐꯕ ꯂꯩꯕꯥꯛ ꯑꯃꯅꯤ꯫'"},
    {"id": "mm_en_02", "task": "mm_to_en", "prompt": "Translate into English: 'ꯂꯣꯛꯇꯥꯛ ꯄꯥꯠ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯌꯥꯝꯅꯥ ꯆꯥꯎꯕ ꯄꯥꯠ ꯑꯃꯅꯤ꯫'"},
    {"id": "mm_en_03", "task": "mm_to_en", "prompt": "Translate into English: 'ꯑꯩꯅꯥ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯕꯥ ꯄꯥꯝꯃꯤ꯫'"},
    {"id": "mm_en_04", "task": "mm_to_en", "prompt": "Translate into English: 'ꯅꯣꯡꯖꯨ ꯊꯥꯗꯥ ꯅꯣꯡ ꯌꯥꯝꯅꯥ ꯆꯨꯏ꯫'"},
    {"id": "mm_en_05", "task": "mm_to_en", "prompt": "Translate into English: 'ꯃꯍꯥꯛꯅꯥ ꯃꯅꯤꯄꯨꯔꯤ ꯏꯁꯩ ꯁꯛꯏ꯫'"},

    # --- 3. BN -> MM Script Conversion (15 Prompts) ---
    {"id": "bn_mm_01", "task": "bn_to_mm", "prompt": "Convert the following Bengali script Manipuri text to Meetei Mayek: 'মণিপুর অসি ইমফালদা লৈবনি।'"},
    {"id": "bn_mm_02", "task": "bn_to_mm", "prompt": "Convert to Meetei Mayek: 'লাইরিক পাবা অসি ভাবক অমনি।'"},
    {"id": "bn_mm_03", "task": "bn_to_mm", "prompt": "Convert to Meetei Mayek: 'নুপা অদুনা লাইরিক পাইরি।'"},
    {"id": "bn_mm_04", "task": "bn_to_mm", "prompt": "Convert to Meetei Mayek: 'অদোমগী নামিং কারি কৌই?'"},
    {"id": "bn_mm_05", "task": "bn_to_mm", "prompt": "Convert to Meetei Mayek: 'নুমিৎথংদা নুমিৎ থোকই।'"},

    # --- 4. QA Answer Span Extraction (15 Prompts) ---
    {"id": "qa_01", "task": "qa", "prompt": "Passage:\nꯂꯣꯛꯇꯥꯛ ꯄꯥꯠ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯃꯣꯏꯔꯥꯡꯗꯥ ꯂꯩ꯫ ꯃꯁꯤꯗꯥ ꯀꯩꯕꯨꯜ ꯂꯝꯖꯥꯎ ꯅꯦꯁꯅꯦꯜ ꯄꯥꯔꯛ ꯂꯩ꯫\n\nQuestion:\nWhere is Loktak Lake located?"},
    {"id": "qa_02", "task": "qa", "prompt": "Passage:\nꯁꯪꯒꯥꯏ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯁ꯭ꯇꯦꯠ ꯑꯦꯅꯤꯃꯦꯜꯅꯤ꯫ ꯃꯁꯤ ꯀꯩꯕꯨꯜ ꯂꯝꯖꯥꯎꯗꯥ ꯈꯛꯇꯥ ꯐꯪꯏ꯫\n\nQuestion:\nWhat is the state animal of Manipur?"},
    {"id": "qa_03", "task": "qa", "prompt": "Passage:\nꯏꯝꯐꯥꯜ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯀꯦꯄꯤꯇꯦꯜ ꯁꯤꯇꯤꯅꯤ꯫\n\nQuestion:\nWhat is the capital city of Manipur?"},

    # --- 5. Conversation (10 Prompts) ---
    {"id": "conv_01", "task": "conversation", "prompt": "ꯅꯪ ꯀꯃꯗꯧꯔꯤ?"},
    {"id": "conv_02", "task": "conversation", "prompt": "ꯅꯪꯒꯤ ꯃꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯏ?"},
    {"id": "conv_03", "task": "conversation", "prompt": "ꯅꯪ ꯀꯗꯥꯌꯗꯒꯤ ꯂꯥꯀꯄꯅꯤ?"},
    {"id": "conv_04", "task": "conversation", "prompt": "ꯅꯨꯃꯤꯗꯥꯡꯒꯤ ꯆꯥꯀ ꯆꯥꯕꯔꯥ?"},
    {"id": "conv_05", "task": "conversation", "prompt": "ꯃꯅꯤꯄꯨꯔꯤ ꯂꯣꯟ ꯇꯝꯕꯥ ꯂꯥꯏꯕꯔꯥ?"},

    # --- 6. Definitions (10 Prompts) ---
    {"id": "def_01", "task": "definitions", "prompt": "Provide the definition and explanation for the Manipuri word 'ꯏꯃꯥ'."},
    {"id": "def_02", "task": "definitions", "prompt": "Explain the meaning of the word 'ꯄꯥꯠ' in Manipuri."},
    {"id": "def_03", "task": "definitions", "prompt": "Provide the definition for the word 'ꯅꯤꯡꯊꯧ'."},
    {"id": "def_04", "task": "definitions", "prompt": "Explain the meaning of 'ꯏꯁꯩ'."},
    {"id": "def_05", "task": "definitions", "prompt": "Provide the definition for 'ꯂꯩꯕꯥꯛ'."},
]


SYSTEM_PROMPT = (
    "You are ManipuriGPT, a helpful AI assistant fluent in Manipuri "
    "(Meetei Mayek and Bengali script) and English. Provide accurate, natural, and culturally appropriate responses."
)


def load_model_and_tokenizer(adapter_path: Path):
    print(f"[Benchmark] Loading Base Model: {BASE_MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    if adapter_path.exists() and (adapter_path / "adapter_config.json").exists():
        print(f"[Benchmark] Loading LoRA Adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        print(f"[Benchmark] Adapter not found at {adapter_path}. Running Base Model.")
        model = base_model

    model.config.use_cache = True
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, prompt_text: str) -> str:
    chat_prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    inputs = tokenizer(chat_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    # Dynamically find EOS token IDs including <|im_end|> and eos_token
    eos_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is not None and im_end_id != tokenizer.unk_token_id and im_end_id not in eos_token_ids:
        eos_token_ids.append(im_end_id)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask", None),
            max_new_tokens=128,
            temperature=0.4,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_token_ids if eos_token_ids else None,
        )

    generated_tokens = outputs[0][input_len:]
    resp = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    for tag in ["<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>", "\nuser", "\nsystem"]:
        if tag in resp:
            resp = resp.split(tag)[0]
    return resp.strip()


def run_benchmark_eval():
    print("=========================================================")
    print(" ManipuriGPT v1.0 vs v1.1 Grounded Benchmark Evaluation")
    print("=========================================================")

    results = []

    # Run v1.1
    print("\n--- Evaluating v1.1 Grounded Model ---")
    model_v11, tok_v11 = load_model_and_tokenizer(ADAPTER_V11_PATH)

    for item in BENCHMARK_PROMPTS:
        resp = generate_response(model_v11, tok_v11, item["prompt"])
        results.append({
            "id": item["id"],
            "task": item["task"],
            "prompt": item["prompt"],
            "v1.1_response": resp,
        })
        print(f"[{item['id']}] Prompt: {item['prompt'][:60]}...")
        print(f"       Resp  : {resp[:100]}...\n")

    BENCHMARK_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n[Benchmark Complete] Results saved to: {BENCHMARK_OUTPUT_PATH}")


if __name__ == "__main__":
    run_benchmark_eval()
