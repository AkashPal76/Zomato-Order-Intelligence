from pathlib import Path
from functools import lru_cache
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = "delivery_delay refund wrong_item payment_failure food_quality account".split()


def template(name):
    return Path("prompts/" + name + ".txt").read_text(encoding="utf8").strip()


@lru_cache
def local_model():
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    return tok, model


@torch.inference_mode()
def generate(system, messages, limit=24, prefix=""):
    tok, model = local_model()
    chats = [
        [dict(role="system", content=system), dict(role="user", content=m)]
        for m in messages
    ]
    prompts = [
        tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) + prefix
        for c in chats
    ]
    inputs = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
    ids = model.generate(
        **inputs, do_sample=False, max_new_tokens=limit, pad_token_id=tok.pad_token_id
    )
    return [
        prefix + s.strip()
        for s in tok.batch_decode(
            ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
    ]


def parse_label(raw):
    try:
        obj = json.loads(raw)
        if (
            isinstance(obj, dict)
            and list(obj) == ["category"]
            and obj["category"] in LABELS
        ):
            return obj["category"]
    except ValueError:
        pass
    return "invalid"


def classify_batch(texts, prompt):
    return [parse_label(r) for r in generate(prompt, texts, 12, '{"category":"')]


def classify_ticket(text, prompt):
    return classify_batch([text], prompt)[0]
