# Смешение фактов в GraphRAG: проверка проекции по метаданным

Рабочий репозиторий объединённой команды столов 22 и 9. Интенсив САПФИР, направление 22А.

Публичный репозиторий с кодом: https://github.com/olegp282/sapfir

Участники: Плугов Олег Сергеевич, Чепелин Вячеслав Алексеевич (стол 22); Данилкина Дарья Александровна, Рукавица Артём Кириллович (стол 9).

## Зачем этот репозиторий

Рабочий дизайн написан простым языком: [`design/research-design.md`](design/research-design.md). Пример проблемы — ЧС, регламенты и несколько обстоятельств сразу. Математическая постановка: [`design/formal-later.md`](design/formal-later.md).

Читать в таком порядке:

1. [`design/research-design.md`](design/research-design.md) — заполненный шаблон дня 1: одно исследование, одна метрика, выполнимый план дня 2.
2. [`design/changelog.md`](design/changelog.md) — что изменено относительно шаблона дня 1.
3. [`design/formal-later.md`](design/formal-later.md) — математическая постановка: срез, ловушка совместной применимости, три целевые величины.
4. [`review/00-verdict.md`](review/00-verdict.md) — короткий вердикт по исходной сдаче.
5. [`review/01-reviewer-report.md`](review/01-reviewer-report.md) — полная рецензия.
6. [`pilot/pilot-audit.md`](pilot/pilot-audit.md) — что показал Kaggle-пилот.
7. [`related-work/related-work.md`](related-work/related-work.md) — близкие работы.
8. [`data/sources.md`](data/sources.md) — выбранные источники: синтетика, VersionQA-Legal, ConditionalQA.
9. [`data/real-datasets.md`](data/real-datasets.md) — более широкий список реальных датасетов.
10. [`protocol/day2-protocol.md`](protocol/day2-protocol.md) — что фиксировать до запуска дня 2.
11. [`source/day1-locked.md`](source/day1-locked.md) — итоговый дизайн дня 1.
12. [`stand/README.md`](stand/README.md) — собранный стенд дня 2.

## Исходники

- [`source/README.md`](source/README.md) — порядок источников: синтетика, VersionQA-Legal, ConditionalQA.
- [`source/day1-locked.md`](source/day1-locked.md) — итоговый дизайн, который команда закрепила.
- [`stand/README.md`](stand/README.md) — стенд дня 2: гиперрёбра, четыре режима, проверка утечки.
- [`source/synthetic/pairs.json`](source/synthetic/pairs.json) — 100 синтетических пар.
- [`source/VersionQA-Legal/`](source/VersionQA-Legal/) — основной корпус.
- [`source/ConditionalQA/`](source/ConditionalQA/) — второй корпус.
- [`source/day1-template.md`](source/day1-template.md) — шаблон, который команда сдала в день 1.
- [`pilot/graphrag-h1-joint-context-pilot.ipynb`](pilot/graphrag-h1-joint-context-pilot.ipynb) — ноутбук пилота. В шаблоне сказано, что 120 вопросов пилота не входят в оценку. Этого мало: пилот уже дал числа, и их нельзя игнорировать.
- [`scripts/verify_design.py`](scripts/verify_design.py) — независимая проверка исполнимого примера `k = 3` и утечки режима `P` из ноутбука.
- [`scripts/generate_synthetic.py`](scripts/generate_synthetic.py) — сборка 100 синтетических пар.
- [`scripts/prepare_stand.py`](scripts/prepare_stand.py) — гиперграф синтетики, четыре режима и проверка утечки.
- [`scripts/mine_versionqa.py`](scripts/mine_versionqa.py) — свои пары VersionQA-Legal по текстам закона.
- [`scripts/run_model.py`](scripts/run_model.py) — пробный запуск и прогон модели.
- [`scripts/score_run.py`](scripts/score_run.py) — FPR, TPR, pair accuracy, интервалы и Макнемар.
- [`scripts/fetch_sources.py`](scripts/fetch_sources.py) — повторная загрузка VersionQA-Legal и ConditionalQA.

## Статус чисел

Черновик статьи: [`paper/day2-draft.pdf`](paper/day2-draft.pdf).

Стенд дня 2 собран: синтетика seed 2209 и 20 пар VersionQA-Legal. Генератор hard-v4 собран с seed 20261219; оценки модели на нём нет.

Оценённые прогоны:
- пилот отбора Qwen3-4B и исследование внешнего совпадения хранятся как сводки в [`experiments/SAPFIR_logged.ipynb`](experiments/SAPFIR_logged.ipynb) и [`experiments/SAPFIR_log.md`](experiments/SAPFIR_log.md); сырого архива ответов нет;
- сетка Qwen2.5-0.5B на 800 промптах лежит в [`experiments/stand-0.5b/`](experiments/stand-0.5b/) и оставлена как диагностика после провала проверки способности;
- пилот механизма Qwen2.5-1.5B лежит в [`experiments/outside-1.5b/`](experiments/outside-1.5b/).

Равномерное снижение FPR проекцией не поддержано. Группировка и фильтр документов на Qwen3-4B, оценка VersionQA моделью и полный HyperGraphRAG ещё не выполнены. ConditionalQA скачивается скриптом и в этот репозиторий не кладётся. Сторонние PDF статей тоже хранятся только локально.
