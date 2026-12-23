"""Общий формат данных и промпт для обучения и инференса."""
import hashlib
import json
import random
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
SEED = 42
PILOT = 800
# rank, alpha, MLP, NF4 при обучении
CONFIGS = {
    "attn8": (8, 16, False, False),
    "all8": (8, 16, True, False),
    "all16": (16, 32, True, False),
    "alpha16": (16, 16, True, False),
    "qlora16": (16, 32, True, True),
}
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
SYSTEM = """Select functions for the request using ONLY the listed tools.
Return only a JSON array of calls, each with "name" and "arguments" (an object).
Use the exact parameter names and JSON types. Omit unspecified optional arguments.
Include all requested calls, even repeated calls. If no tool fits, return [].
No prose, Markdown, or XML."""
HASHES = {
    "data/train.jsonl": "57690995b6177670a1ad524a2a8b8d0f0a6db6ad58d401b0c92ed262c6c32c1b",
    "data/dev.jsonl": "a602738888273e8690a75e2e3427a115d45112cad1800374749c568d78b905db",
    "data/test_inputs.jsonl": "b3ae1cc7d8a05f19eea416c3c41d112c1a41a98320abdbdb6c7eca3adeeee1fa",
    "score.py": "3783103806f0364aac954bfdd1b52262a57f0dbda4d229b21b74564999649120",
}


def fetch():
    import subprocess
    base = "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/mipt_26f/homeworks/hw03_lora_tools/"
    for name, digest in HASHES.items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            tmp = path.with_suffix(".part")
            subprocess.run(["curl", "-fsSL", "--retry", "4", base + name, "-o", str(tmp)], check=True)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Контрольная сумма изменилась: {name}. Проверьте ветку курса.")
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Уже существует другая версия {name}. Проверьте её перед заменой.")
        print(name, "OK")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Пустой файл или повторяющиеся id в {path}")
    return rows


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def negative(row):
    used = {c["name"] for c in row["answers"]}
    rest = [t for t in row["tools"] if t["name"] not in used]
    if rest:
        return dict(row, id=row["id"] + "_neg", tools=rest, answers=[])


def training_rows(n):
    rows = read("data/train.jsonl")
    if not 1 <= n <= len(rows):
        raise ValueError(n)
    rng = random.Random(SEED)
    rng.shuffle(rows)
    rows = rows[:n]
    candidates = [x for r in rows if (x := negative(r))]
    rows += rng.sample(candidates, n // 4)
    rng.shuffle(rows)
    return rows


def examples():
    train = {r["id"]: r for r in read("data/train.jsonl")}
    return [train["tr_1753"], train["tr_2235"], negative(train["tr_2893"])]


def prompt(tok, row, demos=()):
    def user(r):
        return {"role": "user", "content": "Tools: " + compact(r["tools"]) + "\nRequest: " + r["query"]}
    messages = [{"role": "system", "content": SYSTEM}]
    for demo in demos:
        messages.extend([user(demo), {"role": "assistant", "content": compact(demo["answers"])}])
    messages.append(user(row))
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def parse(text):
    """Допустим только JSON-список, в том числе внутри одной Markdown-ограды."""
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lang, _, body = text[3:-3].partition("\n")
        if lang.strip().lower() in ("", "json"):
            text = body.strip()
    try:
        calls = json.loads(text)
        if not isinstance(calls, list):
            return None
        result = []
        for c in calls:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str) or not isinstance(c.get("arguments", {}), dict):
                return None
            result.append({"name": c["name"], "arguments": c.get("arguments", {})})
        compact(result)  # отклоняем нечисловые NaN и бесконечность
        return result
    except (ValueError, RecursionError):
        return None


if __name__ == "__main__":
    fetch()
