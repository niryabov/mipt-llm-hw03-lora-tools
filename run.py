"""Оркестрация в отдельных процессах, чтобы освобождать GPU между прогонами."""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from common import CONFIGS, PILOT, compact, fetch, read, write

ROOT = Path(os.environ.get("HW03_RUNS", "runs"))
BASES = ("zero", "three")
FIELDS = ("name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy")
SOURCES = ("common.py", "score.py", "train.py", "predict.py", "run.py", "report.py", "requirements.txt", "README.md", ".gitignore")
TEST = "data/test_inputs.jsonl"
DEV = "data/dev.jsonl"


def run(*args):
    print("+ python", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fit(name, config, n):
    folder = ROOT / name
    meta = folder / "train.json"
    if not meta.exists():
        run("train.py", "--config", config, "--n", n, "--out", folder, *options())
    info = load(meta)
    if info["n"] != n or info["config"] != config or not (folder / "adapter/adapter_model.safetensors").exists():
        raise ValueError(f"Проверьте состояние {folder}")
    return info


def options():
    return ["--micro", "1", "--checkpointing"] if os.environ.get("HW03_LOW_MEMORY") == "1" else []


def predict(name, source, output, limit=None):
    if not output.exists():
        adapter = "none" if name in BASES else ROOT / name / "adapter"
        run("predict.py", "--adapter", adapter, "--input", source, "--output", output,
            "--shots", 3 if name == "three" else 0, "--batch", os.environ.get("HW03_BATCH", "8"),
            "--raw", output.with_suffix(".raw.jsonl"), *(["--limit", limit] if limit else []))
    rows = read(output)
    ids = [r["id"] for r in read(source)[:limit]]
    if [r["id"] for r in rows] != ids or any(set(r) != {"id", "calls"} for r in rows):
        raise ValueError(f"Проверьте формат и id в {output}")
    return rows


def evaluate(name, info=None):
    from score import score
    folder = ROOT / name
    pred = predict(name, DEV, folder / "dev.jsonl")
    ref = read(DEV)
    return save_eval(name, info, pred, ref, score(pred, ref))


def save_eval(name, info, pred, ref, s):
    folder = ROOT / name
    s["dev_n"] = s.pop("n")
    errors = [dict(id=d["id"], reason=d["reason"], query=r["query"], expected=r["answers"], got=p["calls"],
                   tools=[t["name"] for t in r["tools"]])
              for r, p, d in zip(ref, pred, s.pop("details")) if not d["correct"]]
    write(folder / "errors.jsonl", "".join(compact(e) + "\n" for e in errors))
    result = dict(name=name, trainable_params=0, train_minutes=0, peak_memory_gb=0)
    result.update(info or {})
    result.update(s, dev_accuracy=s["accuracy"])
    write(folder / "result.json", compact(result))
    print(name, f"dev={s['accuracy']:.2%}, имена={s['name_accuracy']:.2%}, JSON={s['valid_share']:.2%}",
          s["by_group"], flush=True)
    table()
    return result


def table():
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for name in (*BASES, *CONFIGS, "full"):
        path = ROOT / name / "result.json"
        if path.exists():
            writer.writerow(load(path))
    write(ROOT / "experiments.csv", buf.getvalue())


def results(names):
    missing = [n for n in names if not (ROOT / n / "result.json").exists()]
    if missing:
        raise RuntimeError(f"Сначала завершите dev для {missing}")
    return [load(ROOT / n / "result.json") for n in names]


def best(rows):
    # На одинаковой точности отдаём предпочтение большей доле валидного JSON.
    return max(rows, key=lambda r: (r["valid_share"] >= 0.95, r["accuracy"], r["valid_share"]))


def pack(final):
    import report
    from score import norm_calls
    all_runs = results([*BASES, *CONFIGS, "full"])
    chosen = final["name"]
    dest = ROOT / "export"
    dest.mkdir(exist_ok=True)
    batch = int(os.environ.get("HW03_BATCH", "8"))
    test_files = {}
    for name, file in [("zero", "test_answers_base.jsonl"), (chosen, "test_answers.jsonl")]:
        path = ROOT / name / file
        preds = predict(name, TEST, path)
        valid = sum(norm_calls(r["calls"]) is not None for r in preds)
        print(f"{file}: {len(preds)} id, {valid} корректных списков")
        if name == chosen and valid < 0.95 * len(preds):
            print("ВНИМАНИЕ: доля валидных ответов ниже 95%. Проверьте raw.jsonl перед сдачей!")
        test_files[file] = path
    table()
    errors_path = ROOT / chosen / "errors.jsonl"
    errors = read(errors_path) if errors_path.stat().st_size else []
    report_text = report.render(all_runs, final, errors)
    write(dest / "report.md", report_text)
    readme = report.readme(final, batch)
    write(dest / "README.md", readme)
    folder = ROOT / chosen / "adapter"
    with zipfile.ZipFile(dest / "adapter.zip", "w", compression=zipfile.ZIP_STORED) as z:
        for path in folder.iterdir():
            if path.is_file() and not path.name.startswith("."):
                z.write(path, path.name)
    with zipfile.ZipFile(dest / "submission.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in SOURCES:
            if name != "README.md":
                z.write(name, name)
        for name in ["README.md", "report.md"]:
            z.write(dest / name, name)
        for name, path in test_files.items():
            z.write(path, name)
        z.write(ROOT / "experiments.csv", "experiments.csv")
    print("Итоговый адаптер:", folder, "dev", final["dev_accuracy"])
    print("Архивы:", dest, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["setup","smoke","base","pilots","final","export","all",*CONFIGS])
    stage = ap.parse_args().stage
    fetch()
    if stage == "setup":
        return
    check_series()
    run_stage(stage)


def check_series():
    ROOT.mkdir(parents=True, exist_ok=True)
    # Не смешиваем результаты разных настроек или версий промпта.
    signature = hashlib.sha256(b"".join(Path(f).read_bytes() for f in
        ["common.py","train.py","predict.py","requirements.txt"]) + compact(options()).encode()
        + os.environ.get("HW03_BATCH", "8").encode()).hexdigest()
    marker = ROOT / "version.txt"
    if marker.exists() and marker.read_text() != signature:
        raise RuntimeError("Код или настройки поменялись. Выберите новую папку HW03_RUNS.")
    write(marker, signature)


def run_stage(stage):
    if stage == "smoke":
        fit("smoke", "all16", 16)
        print(predict("smoke", DEV, ROOT / "smoke/dev.jsonl", 4))
        print("Проверка завершена. Качество на четырёх строках не оцениваем.")
        return
    if stage in ("base","all"):
        for name in BASES:
            evaluate(name)
    for name in CONFIGS:
        if stage in (name,"pilots","all"):
            evaluate(name, fit(name, name, PILOT))
    if stage in ("final","all"):
        winner = best(results(CONFIGS))
        print("Лучшая короткая серия:", winner["name"])
        evaluate("full", fit("full", winner["name"], 5000))
    if stage in ("export","all"):
        results(BASES)
        pack(best(results(["full", *CONFIGS])))
    print((ROOT / "experiments.csv").read_text())


if __name__ == "__main__":
    main()
