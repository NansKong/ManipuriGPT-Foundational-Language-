"""Interactive inference with a ManipuriGPT LoRA adapter."""

import argparse
import json
import torch
from pathlib import Path
from typing import Optional
from transformers import AutoModelForCausalLM
from peft import PeftModel

from app.sft.config import (
    SYSTEM_PROMPT,
    DEFAULT_OUTPUT_MODEL_DIR, resolve_model_path,
    CHATML_END,
)
from app.sft.prompt_formatter import format_chatml_record
from app.training.meitei_lon import adapter_tokenizer


class ManipuriGPTChatSession:
    def __init__(
        self,
        model_path: Optional[str] = None,
        base_model_path: Optional[str] = None,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        if model_path is None:
            legacy = DEFAULT_OUTPUT_MODEL_DIR.parent / "ManipuriGPT-SFT-v1.1"
            model_path = str(DEFAULT_OUTPUT_MODEL_DIR if (DEFAULT_OUTPUT_MODEL_DIR / "adapter_config.json").exists() else legacy)
        adapter_config = Path(model_path) / "adapter_config.json"
        if base_model_path is None and adapter_config.is_file():
            base_model_path = json.loads(adapter_config.read_text(encoding="utf-8")).get("base_model_name_or_path")
            if base_model_path and Path(base_model_path).is_absolute() and not Path(base_model_path).is_dir():
                raise FileNotFoundError(
                    f"The adapter's base is missing at {base_model_path}. Supply the matching checkpoint with --base."
                )
        base_model_path = base_model_path or resolve_model_path()
        self.system_prompt = system_prompt
        print(f"[Inference] Loading tokenizer from: {model_path}")
        self.tokenizer = adapter_tokenizer(model_path, base_model_path)

        device_map = "auto" if torch.cuda.is_available() else None
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        print(f"[Inference] Loading base model: {base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            device_map=device_map,
            dtype=torch_dtype,
            trust_remote_code=True,
        )

        if adapter_config.is_file():
            print(f"[Inference] Loading LoRA adapter from: {model_path}")
            self.model = PeftModel.from_pretrained(base_model, model_path)
        else:
            print("[Inference] No adapter found, using base model directly.")
            self.model = base_model

        self.model.eval()

    def generate(
        self,
        instruction: str,
        input_text: str = "",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        formatted = format_chatml_record(
            instruction=instruction,
            input_text=input_text,
            system_prompt=self.system_prompt,
        )
        prompt_text = formatted["prompt_text"]

        inputs = self.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        sampling = {"temperature": temperature, "top_p": top_p} if temperature > 0 else {}

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                **sampling,
            )

        gen_text = self.tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        return gen_text.split(CHATML_END, 1)[0].strip()


def run_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", help="Local adapter directory")
    parser.add_argument("--base", help="Matching base checkpoint. Defaults to the adapter's recorded base.")
    parser.add_argument("--instruction", help="Use this task instruction for each line of input, as in SFT.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Use 0 to reproduce greedy evaluation.")
    args = parser.parse_args()
    if args.adapter and not (Path(args.adapter) / "adapter_config.json").is_file():
        parser.error(f"No adapter_config.json in {args.adapter}")

    print("=" * 60)
    print("      ManipuriGPT Interactive ChatML CLI Playground")
    print("=" * 60)

    session = ManipuriGPTChatSession(model_path=args.adapter, base_model_path=args.base)
    if args.instruction:
        print(f"\nTask: {args.instruction}\nEnter a sentence, or type 'exit' to quit.\n")
    else:
        print("\nType your instruction/question below (or 'exit' to quit):\n")

    while True:
        try:
            user_input = input("User > ").strip()
            if user_input.lower() in ("exit", "quit"):
                print("Exiting playground.")
                break
            if not user_input:
                continue

            response = session.generate(
                instruction=args.instruction or user_input,
                input_text=user_input if args.instruction else "",
                temperature=args.temperature,
            )
            print(f"\nAssistant > {response}\n")
        except KeyboardInterrupt:
            print("\nExiting playground.")
            break


if __name__ == "__main__":
    run_cli()
