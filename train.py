"""Обучение адаптеров Qwen3.5. Те же функции использованы в solution.ipynb."""
import argparse
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                  prepare_model_for_kbit_training, set_peft_model_state_dict)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from common import ATTN, CONFIGS, MLP, MODEL, SEED, compact, prompt, training_rows, write

LR = 1.5e-4
BATCH = 8


def encode(tok, rows):
    prompts = [prompt(tok, r) for r in rows]
    targets = [compact(r["answers"]) for r in rows]
    xs = tok(prompts, add_special_tokens=False)["input_ids"]
    ys = tok(targets, add_special_tokens=False)["input_ids"]
    return [(x + y, y + [tok.eos_token_id]) for x, y in zip(xs, ys)]


def loss_for_batch(model, batch, pad, device):
    width = max(len(x) for x, y in batch)
    inputs, masks, positions, labels, weights = [], [], [], [], []
    for i, (x, y) in enumerate(batch):
        padding = width - len(x)
        inputs.append(x + [pad] * padding)
        masks.append([1] * len(x) + [0] * padding)
        start = len(x) - len(y)
        positions.extend((i, j) for j in range(start, len(x)))
        labels.extend(y)
        weights.extend([1 / len(y)] * len(y))

    base = model.get_base_model()
    states = base.model(
        input_ids=torch.tensor(inputs, device=device),
        attention_mask=torch.tensor(masks, device=device),
        use_cache=False,
    ).last_hidden_state
    row, col = torch.tensor(positions, device=device).T
    logits = base.lm_head(states[row, col])
    targets = torch.tensor(labels, device=device)
    ce = F.cross_entropy(logits.float(), targets, reduction="none")
    return (ce * torch.tensor(weights, device=device)).sum()


def load_base(quant):
    kwargs = dict(device_map={"": 0}, dtype=torch.float32, attn_implementation="sdpa")
    if quant:
        kwargs["dtype"] = torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(MODEL, **kwargs)


def attach(base, name):
    rank, alpha, use_mlp, quant = CONFIGS[name]
    if quant:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=alpha,
        target_modules=ATTN + (MLP if use_mlp else []),
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(base, config)
    trainable = [k for k, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in k for k in trainable)
    return model.train()


def make_batches(items):
    items = sorted(items, key=lambda pair: len(pair[0]))
    groups = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    random.Random(SEED).shuffle(groups)
    return groups


def learning_rate(step, total):
    warmup = max(1, round(0.06 * total))
    if step <= warmup:
        return LR * step / warmup
    progress = (step - warmup - 1) / max(total - warmup, 1)
    return LR * (0.55 + 0.45 * math.cos(math.pi * progress))


def update(model, group, pad, optimizer, scaler, micro):
    size = 1 if len(group[-1][0]) > 512 else micro
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    for start in range(0, len(group), size):
        batch = group[start:start + size]
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_for_batch(model, batch, pad, "cuda") / len(group)
        scaler.scale(loss).backward()
        total_loss += loss.detach()
    if not torch.isfinite(total_loss):
        raise FloatingPointError("Нечисловое значение функции потерь")
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return total_loss.item(), int(scaler.get_scale() < old_scale)


class Checkpoint:
    def __init__(self, path, config, model, optimizer, scaler):
        self.path = path
        self.config = config
        self.model, self.optimizer, self.scaler = model, optimizer, scaler
        self.stats = dict(done=0, elapsed=0.0, peak=0, skipped=0, devices=[], loss=[])
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["config"] != config:
                raise ValueError("Настройки изменились. Используйте другую директорию.")
            self.stats = saved["stats"]
            set_peft_model_state_dict(model, saved["adapter"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
        self.stats["devices"].append(torch.cuda.get_device_name())
        torch.cuda.synchronize()
        self.start = time.monotonic()

    def record(self, step, loss, skipped):
        stats = self.stats
        stats["skipped"] += skipped
        stats["loss"].append(loss)
        last = step == self.config["steps"]
        if step == 1 or step % 25 == 0 or last:
            print(f"{self.config['config']}  {step}/{self.config['steps']}  "
                  f"loss={loss:.4f}  peak={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        if step % 100 and not last:
            return
        torch.cuda.synchronize()
        stats["elapsed"] += time.monotonic() - self.start
        stats["peak"] = max(stats["peak"], torch.cuda.max_memory_allocated())
        stats["done"] = step
        if not last:
            temp = self.path.with_suffix(".tmp")
            torch.save(dict(config=self.config, stats=stats,
                            adapter=get_peft_model_state_dict(self.model, save_embedding_layers=False),
                            optimizer=self.optimizer.state_dict(), scaler=self.scaler.state_dict()), temp)
            temp.replace(self.path)
        self.start = time.monotonic()

    def finish(self):
        stats = self.stats
        if stats["skipped"] == self.config["steps"]:
            raise RuntimeError("Все шаги пропущены из-за переполнения градиентов.")
        folder = self.path.parent
        self.model.save_pretrained(folder / "adapter", safe_serialization=True, save_embedding_layers=False)
        metrics = dict(**self.config, train_minutes=round(stats["elapsed"]/60, 3),
                       peak_memory_gb=round(stats["peak"]/1e9, 3), gpu=sorted(set(stats["devices"])),
                       torch=str(torch.__version__), skipped=stats["skipped"])
        write(folder / "loss.json", compact(stats["loss"]))
        write(folder / "train.json", compact(metrics))
        self.path.unlink(missing_ok=True)
        return metrics


def train(name, n, out, micro=2, checkpointing=False):
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL)
    groups = make_batches(encode(tok, training_rows(n)))
    rank, alpha, mlp, quant = CONFIGS[name]

    torch.cuda.reset_peak_memory_stats()
    model = attach(load_base(quant), name)
    if checkpointing:
        model.get_base_model().activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    cfg = dict(config=name, rank=rank, alpha=alpha, mlp=mlp, nf4=quant,
               seed=SEED, n=n, examples=sum(map(len, groups)), steps=len(groups),
               lr=LR, batch=BATCH, micro=micro, checkpointing=checkpointing,
               trainable_params=sum(p.numel() for p in params))
    state = Checkpoint(out / "resume.pt", cfg, model, optimizer, scaler)
    for i in range(state.stats["done"], len(groups)):
        optimizer.param_groups[0]["lr"] = learning_rate(i + 1, len(groups))
        loss, skipped = update(model, groups[i], tok.pad_token_id, optimizer, scaler, micro)
        state.record(i + 1, loss, skipped)
    return state.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CONFIGS, required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--micro", type=int, choices=[1, 2], default=2)
    ap.add_argument("--checkpointing", action="store_true")
    args = ap.parse_args()
    if (args.out / "train.json").exists():
        ap.error("Обучение уже завершено. Для нового запуска укажите другую папку.")
    print(train(args.config, args.n, args.out, args.micro, args.checkpointing))
