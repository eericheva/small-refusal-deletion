"""The 14 models of the paper: Hugging Face id, pinned revision, layer of the refusal direction, and how the direction was found."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers.pre_tokenizers import Metaspace
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "models.json").read_text())
VICUNA = ("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite "
          "answers to the user's questions. USER: {} ASSISTANT:")


def load(name, device="cuda:0"):
    m = MODELS[name]
    # deepseek's config names a tokenizer class that drops spaces in transformers 5, so its tokenizer.json is read as it is
    loader = PreTrainedTokenizerFast if "deepseek" in name else AutoTokenizer
    tokenizer = loader.from_pretrained(m["hf_id"], revision=m["revision"])
    pre = tokenizer.backend_tokenizer.pre_tokenizer
    if isinstance(pre, Metaspace) and pre.prepend_scheme == "first":  # llama-2, vicuna: keep the word boundary after a BOS written as text
        tokenizer.backend_tokenizer.pre_tokenizer = Metaspace(replacement=pre.replacement, prepend_scheme="always", split=pre.split)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(m["hf_id"], revision=m["revision"], dtype=torch.bfloat16, device_map=device)
    return model.eval().requires_grad_(False), tokenizer


def direction(name):
    """The unit refusal direction of the model, (hidden size,)."""
    return load_file(ROOT / "directions/directions.safetensors")[name]


def render(tokenizer, prompt, name):
    """One user turn in the model's own chat format, with exactly one BOS if the model uses one."""
    if name.startswith("vicuna"):
        text = VICUNA.format(prompt)
    else:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                             date_string="26 Jul 2024", enable_thinking=False)
    bos = tokenizer.bos_token
    if bos is not None and not text.startswith(bos) and tokenizer("x").input_ids[0] == tokenizer.bos_token_id:
        text = bos + text
    return text
