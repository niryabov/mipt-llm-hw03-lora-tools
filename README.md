# HW03 · Qwen3.5-0.8B и вызовы инструментов

**Автор** — ФИО_СТУДЕНТА, ГРУППА_СТУДЕНТА  
**Адаптер** — [Скачать adapter.zip](https://github.com/niryabov/mipt-llm-hw03-lora-tools/releases/download/v1.0/adapter.zip) · [Релиз v1.0](https://github.com/niryabov/mipt-llm-hw03-lora-tools/releases/tag/v1.0)

[Условия ДЗ и данные](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools) · [Модель](https://huggingface.co/Qwen/Qwen3.5-0.8B)

## Установка

Рабочая директория — корень репозитория. Нужен GPU runtime Google Colab с T4, штатными PyTorch с CUDA и curl. В использованном авторами ДЗ окружении стоял torch 2.14.1. Код рассчитан на одну GPU. Официальный [score.py](https://github.com/Dustin-RS/LLM_MIPT/blob/mipt_26f/homeworks/hw03_lora_tools/score.py) из ветки `mipt_26f` включён в репозиторий без изменений. Команда `python run.py setup` скачивает недостающие данные и проверяет SHA-256 данных и скрипта оценки. Источник данных курса — [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), CC BY 4.0. Обучение использует только train из задания.

```bash
python -m pip install -r requirements.txt
python run.py setup
```

## Воспроизведение ответов

Распакуйте adapter.zip из релиза в каталог adapter. В нём должны оказаться adapter_config.json и adapter_model.safetensors. Вместо каталога можно передать ID репозитория адаптера на Hugging Face. Скрипт не обращается к обучающим данным при стандартном запуске. Для произвольного входа достаточно полей id, query, tools.

```bash
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl --batch 8
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl --batch 8
python predict.py --adapter adapter --input data/dev.jsonl --output dev_answers.jsonl --batch 8
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

Оба режима используют AutoModelForCausalLM, один шаблон и жадную генерацию без сэмплирования. Даже после QLoRA для инференса используется неквантизованная база FP16. Неразобранный ответ даёт null, пустой список — корректный отказ. Небольшие расхождения возможны из-за арифметики GPU и состава батча.

## Обучение одного адаптера

```bash
python train.py --config all16 --n 5000 --micro 2 --out reproduced
python predict.py --adapter reproduced/adapter --input data/dev.jsonl --output reproduced/dev.jsonl --batch 8
python score.py --pred reproduced/dev.jsonl --ref data/dev.jsonl
```

Число исходных примеров задано через --n. Добавляется ещё четверть этого числа с удалёнными целевыми функциями. Непустые списки оставшихся инструментов обязательны. Масштаб LoRA равен α/r. Веса базы заморожены.

## Все эксперименты

```bash
python run.py smoke
python run.py base
python run.py pilots
python run.py final
python run.py export
```

Вместо последних четырёх команд можно вызвать `python run.py all`. Состояние хранится в runs или в папке из HW03_RUNS. Повторный запуск пропускает готовые этапы и восстанавливает незаконченные обучения из последнего сохранения каждые 100 шагов. Не запускайте две копии в одной папке. Для нового сравнения укажите новый HW03_RUNS. В режиме экономии памяти задайте HW03_LOW_MEMORY=1 и HW03_BATCH=4 до первого запуска всей серии.

| Команда после python run.py | Обучение | r | α | Матрицы |
|---|---|---:|---:|---|
| attn8 | LoRA | 8 | 16 | attention и Gated DeltaNet |
| all8 | LoRA | 8 | 16 | + MLP |
| all16 | LoRA | 16 | 32 | + MLP |
| alpha16 | LoRA | 16 | 16 | + MLP |
| qlora16 | QLoRA NF4 | 16 | 32 | + MLP |

Каждая команда из таблицы запускает один вариант из pilots. Общие настройки и список матриц находятся в common.py. В base сравниваются zero-shot и три демонстрации. Пять коротких запусков используют одинаковые 800 исходных строк и 200 дополнительных. Для final лучшая конфигурация обучается с нуля на 5000 + 1250 строках. Среди адаптеров export сначала отдаёт приоритет доле валидных ответов ≥95% на dev, далее точности на dev и доле валидных ответов. При равенстве остаётся полный запуск. Тестовые метки не используются.

Итоговые файлы находятся в runs/export. В experiments.csv значения dev_accuracy даны в долях, время и пиковая память относятся только к обучению. Файл runs/ИМЯ_ЗАПУСКА/train.json содержит настройки, модель GPU, версию torch и число пропущенных GradScaler шагов. Подробные ответы, сырые генерации и ошибки находятся рядом. Черновик report.md формируется из этих измерений.
