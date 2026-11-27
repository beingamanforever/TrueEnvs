"""Merge an AutoScientist LoRA adapter into its bf16 base, so it can be converted to MLX 8-bit and served
exactly like the base model's baseline (same quantization, same server, same text protocol).

Usage: uv run --with torch --with transformers --with peft python scripts/merge_adapter.py ADAPTER_DIR OUT_DIR
Then:  mlx_lm.convert --hf-path OUT_DIR --mlx-path OUT_DIR-mlx-8bit -q --q-bits 8
"""

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

adapter_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
base_id = json.loads((adapter_dir / "adapter_config.json").read_text())["base_model_name_or_path"]
# AutoScientist trained on Together's copy (not public); the official repo is the same Qwen3.5-4B weights.
base_id = base_id.replace("togethercomputer/", "Qwen/")
print("base:", base_id)
# Qwen3.5 is natively multimodal (Qwen3_5ForConditionalGeneration); the adapter excludes the vision tower.
base = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
model.save_pretrained(out_dir, safe_serialization=True)
AutoTokenizer.from_pretrained(adapter_dir if (adapter_dir / "tokenizer.json").exists() else base_id).save_pretrained(out_dir)
print("merged ->", out_dir)
