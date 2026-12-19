# Стенд дня 2

Стенд собран под итоговый дизайн [`../source/day1-locked.md`](../source/day1-locked.md).

Это показ заранее собранных гиперрёбер. Полный конвейер HyperGraphRAG здесь не запускается.

## Что уже готово

1. Синтетика: 100 пар, 200 вопросов, четыре режима, проверка утечки.
2. VersionQA-Legal: 20 своих пар по текстам закона, не исходные 547 вопросов. На отрицательном примере в запрошенной версии нет ровно одного из трёх положений, два других на месте. Перед защитой эти 20 пар нужно прочитать по файлам из [`versionqa/review.md`](versionqa/review.md).
3. Скрипт метрик: FPR, TPR, pair accuracy, интервалы, Макнемар.
4. Экспорт hard-v4: 1600 промптов, seed 20261219. Конструкция проверена. Оценки модели нет.
5. Оценённые сетки лежат в [`../experiments/`](../experiments/). Каталог [`runs/`](runs/) пуст: сырые ответы Qwen3-4B сюда не приложены.

## Как повторить сборку

```bash
python3 scripts/generate_synthetic.py
python3 scripts/prepare_stand.py
python3 scripts/mine_versionqa.py
```

Файлы:

- [`synthetic/manifest.json`](synthetic/manifest.json)
- [`synthetic/tasks.jsonl`](synthetic/tasks.jsonl)
- [`synthetic/leakage.json`](synthetic/leakage.json)
- [`versionqa/pairs.json`](versionqa/pairs.json)
- [`versionqa/review.md`](versionqa/review.md)

## Режимы

| Код | Что видит модель |
|---|---|
| `full` | полный смешанный набор гиперрёбер |
| `docfilter` | документы, где есть допустимое гиперребро |
| `group` | все гиперрёбра, разложенные по метаданным |
| `project` | только гиперрёбра, совместимые с метаданными вопроса, тоже по группам |

На синтетике вопрос называет четыре допустимых зала. Проекция оставляет эти залы и не проверяет, есть ли зал со всеми тремя признаками.

## Запуск модели

Сначала короткий пробный запуск на группировке:

```bash
python3 scripts/run_model.py --capability --model Qwen/Qwen3-4B-Instruct-2507 --out stand/runs/capability.jsonl
```

Если модель не отличает «да» от «нет», большую сетку не запускать.

Минимум на синтетике:

```bash
python3 scripts/run_model.py --modes full,project --model Qwen/Qwen3-4B-Instruct-2507 --out stand/runs/synthetic-min.jsonl
python3 scripts/score_run.py stand/runs/synthetic-min.jsonl
```

На этой машине нет GPU. Удобнее считать на Kaggle T4, как в пилоте.

- стенд показа гиперрёбер: [`day2-kaggle.ipynb`](day2-kaggle.ipynb)
- официальный HyperGraphRAG: [`hypergraphrag-kaggle.ipynb`](hypergraphrag-kaggle.ipynb)
