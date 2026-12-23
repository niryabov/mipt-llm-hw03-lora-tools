"""Сборка черновика отчёта исключительно из измеренных результатов."""
import os
from collections import Counter, defaultdict
from pathlib import Path

from common import compact


def short(x, n=180):
    text = " ".join(x.split()).replace("`", "'").replace("<", "&lt;")
    return text if len(text) <= n else text[:n-1] + "…"


def mismatch(a, b, path="arguments"):
    from score import norm_value
    if norm_value(a) == norm_value(b):
        return ""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            p = path + "." + k
            if k not in a:
                return f"Лишний параметр `{p}` со значением `{short(compact(b[k]), 60)}`."
            if k not in b:
                return f"Пропущен `{p}`, ожидалось `{short(compact(a[k]), 60)}`."
            diff = mismatch(a[k], b[k], p)
            if diff:
                return diff
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"Длина `{path}` равна {len(b)}, ожидалось {len(a)}."
        for i, (x, y) in enumerate(zip(a, b)):
            diff = mismatch(x, y, f"{path}[{i}]")
            if diff:
                return diff
    typ = "Различаются типы." if type(a) != type(b) else "Различаются значения."
    return f"В `{path}` ожидалось `{short(compact(a),55)}`, получено `{short(compact(b),55)}`. {typ}"


def diagnose(e):
    from score import norm_calls
    gold, got = e["expected"], e["got"]
    if got is None:
        return "Парсер не получил корректный список. Стоит проверить конец генерации и наличие пояснений в raw-файле."
    def names(calls):
        return Counter(c["name"] for c in calls)
    def show(items):
        return ", ".join(items.elements()) or "—"
    if not gold:
        return f"Вместо отказа модель выбрала `{show(names(got))}`. По разметке ни один доступный инструмент не подходит."
    if not got:
        return f"Модель вернула пустой список, хотя в списке доступны нужные функции `{show(names(gold))}`."
    if names(gold) != names(got):
        return f"Пропущены вызовы `{show(names(gold)-names(got))}`. Лишние вызовы — `{show(names(got)-names(gold))}`."
    # Сначала исключаем точные совпадения, включая повторные вызовы.
    left = list(got)
    unmatched = []
    for c in gold:
        match = next((p for p in left if norm_calls([p]) == norm_calls([c])), None)
        if match is None:
            unmatched.append(c)
        else:
            left.remove(match)
    c = unmatched[0]
    p = next(p for p in left if p["name"] == c["name"])
    return f"Для `{c['name']}` есть несовпадение. " + mismatch(c.get("arguments", {}), p.get("arguments", {}))


def explain(error):
    return diagnose(error).replace("`", "")


def five(errors):
    grouped = defaultdict(list)
    for e in errors:
        grouped[e["reason"]].append(e)
    picked = []
    while len(picked) < min(5, len(errors)):
        for group in grouped.values():
            if group and len(picked) < 5:
                picked.append(group.pop(0))
    return picked


def render(rows, final, errors):
    by_name = {r["name"]: r for r in rows}
    full = by_name["full"]
    pilot = by_name[full["config"]]
    gpu = ", ".join(sorted({g for r in rows for g in r.get("gpu", [])}))
    versions = ", ".join(sorted({r["torch"] for r in rows if "torch" in r}))
    lines = ["# Вызов инструментов с Qwen3.5-0.8B", "", "## Метод", "",
        "На вход подаю список tools в компактном JSON и текст запроса. В системной инструкции прошу выбрать только доступные функции, сохранить типы, не добавлять необязательные аргументы без основания и вернуть список вызовов или []. Использую шаблон чата без thinking. Генерация жадная, до 192 новых токенов. Для three-shot беру tr_1753, tr_2235 и tr_2893 с удалённой целевой функцией из train.",
        "", "В каждом коротком эксперименте 800 исходных строк train и 200 дополнительных. Для последних удаляю все вызванные функции, оставляю хотя бы один посторонний инструмент и ставлю цель []. В полном запуске 5000 + 1250 строк. Каждый ответ имеет одинаковый вес. Усредняю cross-entropy по его токенам, включая EOS. Промпт и паддинг в loss не входят.",
        "", f"Одна эпоха, seed 42, AdamW, пиковый LR 0.00015, разогрев 6% и косинусный спад, эффективный батч 8. Короткие запуски по {pilot['steps']} шагов, полный — {full['steps']}. В attn8 обучаю LoRA в обычном attention и Gated DeltaNet, включая in_proj_a и in_proj_b. В остальных вариантах добавляю MLP. В qlora16 применяю NF4 с двойной квантизацией при обучении. Для сравнимости на инференсе у всех одна база FP16.",
        "", "## Результаты на dev", "",
        "| Запуск | r / α | Параметры | Мин | Пик, ГБ | Exact | Имена | JSON | С инструментом | Без |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        setup = f"{r['rank']} / {r['alpha']}" if "rank" in r else "—"
        groups = r["by_group"]
        lines.append(f"| {r['name']} | {setup} | {r['trainable_params']} | {r['train_minutes']:.2f} | "
                     f"{r['peak_memory_gb']:.2f} | {r['accuracy']:.2%} | {r['name_accuracy']:.2%} | "
                     f"{r['valid_share']:.2%} | {groups['с инструментом'][0]:.2%} | {groups['без инструмента'][0]:.2%} |")
    lines += ["", f"Оборудование для обучения — {gpu}. PyTorch {versions}. Время измерено на цикле обучения с синхронизацией CUDA, включая компиляцию внутри цикла, без сохранения чекпойнтов. Пик — max_memory_allocated в десятичных ГБ, включая загрузку модели. Нули у базовых вариантов означают отсутствие обучения.",
              "", "## Что изменилось", ""]
    for a, b, label in [
        ("zero","three","Три демонстрации"),
        ("attn8","all8","Подключение MLP"),
        ("all8","all16","Рост ранга с 8 до 16 при α/r = 2"),
        ("all16","alpha16","Снижение α с 32 до 16 при r = 16"),
        ("all16","qlora16","Квантизация базы в NF4 при обучении"),
        (pilot["name"],"full","Увеличение объёма данных и числа шагов")]:
        x,y = by_name[a],by_name[b]
        diff = 100 * (y["accuracy"]-x["accuracy"])
        extra = ""
        if b != "three":
            extra = f" Изменение пика памяти {y['peak_memory_gb']-x['peak_memory_gb']:+.2f} ГБ, времени {y['train_minutes']-x['train_minutes']:+.2f} мин."
        lines.append(f"- {label} ({a} → {b}). Изменение точности {diff:+.2f} п. п.{extra}")
    base = by_name["zero"]["by_group"]
    pos, neg = "с инструментом", "без инструмента"
    dp = 100 * (final["by_group"][pos][0] - base[pos][0])
    dn = 100 * (final["by_group"][neg][0] - base[neg][0])
    lines += ["", f"У итогового адаптера относительно zero-shot точность на запросах с доступной функцией изменилась на {dp:+.2f} п. п., на запросах без неё — на {dn:+.2f} п. п. Отдельного запуска без добавления отрицательных примеров не было, поэтому их вклад из этого сравнения выделить нельзя."]
    lines += ["", f"Для полного обучения выбран {pilot['name']}. Среди обученных вариантов приоритет имеют запуски с ≥95% валидного JSON на dev, далее выбираю по exact match и доле валидного JSON. Итог — **{final['name']}** ({final['config']}, r={final['rank']}, α={final['alpha']}, {final['steps']} шагов). Разница с zero-shot составляет {(final['accuracy']-by_name['zero']['accuracy'])*100:+.2f} п. п. Это оценка на 300 примерах, по которым подбирались настройки. Один запуск на вариант не позволяет оценить разброс по seed.",
              "", "## Ошибки на dev", "", "Всего ошибок — " + str(len(errors)) + ". " + ". ".join(f"{k.capitalize()} — {v}" for k,v in Counter(e["reason"] for e in errors).items()) + ".", ""]
    for i, e in enumerate(five(errors), 1):
        lines.extend([f"### {i}. {e['id']} · {e['reason']}", "", f"Запрос — {short(e['query'])}", "",
                      f"Эталон `{short(compact(e['expected']))}`  ", f"Ответ `{short(compact(e['got']))}`", "",
                      diagnose(e), ""])
    lines += ["## Помощь ИИ", "", "Использовал Codex для подготовки кода, плана экспериментов, проверок и черновика отчёта. Таблица и примеры ошибок сформированы скриптом по результатам запусков.", ""]
    return "\n".join(lines)


def readme(final, batch):
    template = Path("README.md").read_text(encoding="utf-8")
    flags = " --checkpointing" if final["checkpointing"] else ""
    command = f"python train.py --config {final['config']} --n {final['n']} --micro {final['micro']}{flags} --out reproduced"
    for old, new in [("ФИО_СТУДЕНТА", os.getenv("HW03_NAME") or "ФИО_СТУДЕНТА"),
                     ("ГРУППА_СТУДЕНТА", os.getenv("HW03_GROUP") or "ГРУППА_СТУДЕНТА"),
                     ("ССЫЛКА_НА_АДАПТЕР", os.getenv("HW03_URL") or "ССЫЛКА_НА_АДАПТЕР"),
                     ("python train.py --config all16 --n 5000 --micro 2 --out reproduced", command),
                     ("--batch 8", f"--batch {batch}")]:
        template = template.replace(old,new)
    return template
