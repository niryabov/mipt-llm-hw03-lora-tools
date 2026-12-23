# ДЗ 3. Вызов инструментов с Qwen3.5-0.8B

**Автор** — Рябов Никита, М05-602б

**Точность на dev** — 83,67% (251 из 300). Итоговая модель — [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) с LoRA, r = 16, α = 32.

[Скачать адаптер](https://github.com/niryabov/mipt-llm-hw03-lora-tools/releases/download/v1.0/adapter.zip) · [Отчёт](report.md) · [Результаты экспериментов](experiments.csv)

## Установка

Эксперименты выполнены на Tesla T4 в Google Colab с PyTorch 2.14.1+cu130. Данные из [задания](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools) взяты из [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC BY 4.0).

```bash
python -m pip install -r requirements.txt
python run.py setup
```

## Предсказания и оценка

Распакуйте `adapter.zip` в папку `adapter/` в корне репозитория.

```bash
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter --input data/dev.jsonl --output dev_answers.jsonl
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl
```

## Обучение итогового адаптера

```bash
python train.py --config all16 --n 5000 --micro 2 --out reproduced
```

Обученный адаптер сохраняется в `reproduced/adapter/`.

## Сравнение моделей

`python run.py all` воспроизводит оба базовых замера, пять коротких экспериментов и полное обучение лучшей конфигурации. Метрики сохраняются в `runs/experiments.csv`.
