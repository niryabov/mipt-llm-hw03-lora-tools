"""Жадная генерация для JSONL. Для zero-shot нужен только входной файл."""
import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

from common import MODEL, SEED, compact, examples, parse, prompt, read, write


def inference_model(adapter):
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16 if gpu else torch.float32,
        device_map={"": 0 if gpu else "cpu"}, attn_implementation="sdpa"
    )
    if adapter != "none":
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    return model.eval()


@torch.inference_mode()
def generate(model, tok, rows, demos, batch_size, max_new=192):
    prompts = [prompt(tok, r, demos) for r in rows]
    ids = tok(prompts, add_special_tokens=False)["input_ids"]
    order = sorted(range(len(rows)), key=lambda i: len(ids[i]))
    answers = [None] * len(rows)
    config = GenerationConfig(
        do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new,
        eos_token_id=[tok.eos_token_id, tok.pad_token_id], pad_token_id=tok.pad_token_id
    )
    for start in range(0, len(rows), batch_size):
        idx = order[start:start + batch_size]
        batch = tok.pad(
            {"input_ids": [ids[i] for i in idx]}, padding=True,
            return_attention_mask=True, return_tensors="pt"
        ).to(model.device)
        width = batch["input_ids"].shape[1]
        tokens = model.generate(**batch, generation_config=config)
        texts = tok.batch_decode(
            tokens[:, width:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        for i, text in zip(idx, texts):
            answers[i] = {"id": rows[i]["id"], "calls": parse(text), "raw": text}
    return answers


def predict(rows, adapter, output, shots=0, batch_size=8, raw_path=None):
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    demos = examples() if shots == 3 else []
    model = inference_model(adapter)
    answers = generate(model, tok, rows, demos, batch_size)
    if raw_path:
        write(raw_path, "".join(compact(a) + "\n" for a in answers))
    predictions = [{"id": a["id"], "calls": a["calls"]} for a in answers]
    write(output, "".join(compact(p) + "\n" for p in predictions))
    return predictions


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="none, каталог или id на Hugging Face")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--shots", type=int, choices=[0, 3], default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("--batch должен быть положительным")
    answers = predict(read(args.input)[:args.limit], args.adapter, args.output, args.shots, args.batch, args.raw)
    print("JSON разобран у", sum(a["calls"] is not None for a in answers), "из", len(answers))
