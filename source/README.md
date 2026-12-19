# Источники материала

Порядок такой: сначала синтетика, затем VersionQA-Legal, затем ConditionalQA.

| Порядок | Источник | Роль | Где лежит |
|---|---|---|---|
| 1 | Синтетика | Контроль генератора и первый прогон | [`synthetic/`](synthetic/) |
| 2 | VersionQA-Legal | Основной корпус | [`VersionQA-Legal/`](VersionQA-Legal/) |
| 3 | ConditionalQA | Второй корпус, обстоятельства и сценарий | [`ConditionalQA/`](ConditionalQA/) |

Исходный шаблон дня 1: [`day1-template.md`](day1-template.md).
Итоговый закреплённый дизайн: [`day1-locked.md`](day1-locked.md).

Скачать реальные корпуса повторно:

```bash
python3 scripts/fetch_sources.py
python3 scripts/generate_synthetic.py
```

VersionQA-Legal можно хранить вместе с файлами лицензии. ConditionalQA скачивается локально и в публичный репозиторий не кладётся: его README разрешает использование только для исследований NLP и не даёт явного разрешения на повторную публикацию.

В этой публикации лежат markdown-корпус VersionQA-Legal, CSV вопросов, лицензии и сверка ревизии. Файлы `chunks/chunks.parquet` и `evaluation/evaluation_set.parquet` восстанавливаются командой `python3 scripts/fetch_sources.py`. Скрипты стенда читают markdown и CSV.

Исходные вопросы VersionQA-Legal и ConditionalQA не являются готовым тестом гипотезы. По корпусам собираем отдельные пары: каждое сведение где-то есть, а вместе в нужной версии или сценарии оно выполняется либо нет. Правильный ответ берём из текста источника.
