# План улучшения агента `summary`

**Статус материалов:** датасет расширен до 26 фикстур; аннотации и offline-сравнение промптов готовы.  
**Победивший промпт:** вариант **B (Criteria pack)** — см. [`summary-prompt-comparison.md`](./summary-prompt-comparison.md).  
**Дата:** 14 декабря 2026 (Europe/Moscow).

---

## Цель

Сделать краткое содержание (2–4 предложения) стабильно:

1. передаёт **главную идею**;
2. удерживает **ключевые числа / даты / события**;
3. **отбрасывает** вторичное и повторы;
4. **сохраняет** неопределённость и условия;
5. при противоречиях **не выдумывает резолюцию**;
6. **не добавляет** собственных выводов / морали.

---

## Что уже сделано

| Артефакт | Путь |
|----------|------|
| Фикстуры 01–10 (сохранены) + **11–26** | [`docs/datasets/`](./datasets/) |
| Аннотации must-include / must-not + сжатие | [`summary-annotations.md`](./summary-annotations.md) |
| Метрики + ≥3 промпта + победитель | [`summary-prompt-comparison.md`](./summary-prompt-comparison.md) |
| Live-база 01–10 (история) | [`summarizer-eval-results-live.md`](./summarizer-eval-results-live.md) |
| Исходный промпт в коде | `multi-agent-doc-analysis` → `agents/summary.py` |

---

## Метрики (кратко)

1. **Compression ratio** \(CR = len(summary) / len(analysis\ или\ source)\): целевой коридор **0,12–0,40**.
2. **Key-fact retention** \(KR\): доля покрытых must-include пунктов; цель **≥ 75 %**, при этом **0 hard must-not**.
3. Рубрика M/K/D/U/C/N (0–2) — для разбора fail и сравнения промптов.

Подробности и формулы — в [`summary-prompt-comparison.md`](./summary-prompt-comparison.md).

---

## План работ (короткий)

1. **Промпт:** внедрить вариант B в `SYSTEM_PROMPT` / user-шаблон `summary.py` (вход по-прежнему `analysis`).
2. **Контракт длины:** оставить 2–4 предложения; в B не ужесточать до 2–3 (это вариант C).
3. **Eval harness:** для каждой фикстуры 01–26 считать CR, KR по чеклисту из аннотаций, флаги must-not.
4. **Live-прогон** (когда есть GigaChat): summary-only на 01–26; обновить eval-отчёт; сравнить с offline-ожиданиями.
5. **Регрессия 01–10:** не хуже исторического профиля pass; отдельно смотреть D на 07/08.
6. **Fallback:** если B раздувает clean/rich — A/B тест с вариантом C на подмножестве D-якорей (14, 20, 23).

---

## Definition of Done

- [x] ≥25 текстовых фикстур в `docs/datasets/` (сейчас **26**, 01–10 сохранены).
- [x] Аннотации с must-include / must-not и заметками сжатия/полноты на каждую.
- [x] Определены простые метрики: compression ratio + key-fact retention %.
- [x] ≥3 варианта промпта; сравнение с выбором победителя и rationale.
- [x] Offline/rubric режим явно помечен (live GigaChat недоступен).
- [x] Промпт B влит в код (`src/summary_agent/prompts.py`, `agent.py`) и сдан в этот репозиторий.
- [x] Live-прогон 01–26 с отчётом CR/KR — `reports/eval-live-gigachat.md` (**strict 20/26**, avg CR **0,384**, avg KR **95,5%**; CR≤0,40 на 18/26).
- [x] Offline на D-якорях (11, 14, 20, 23): pass must-not, CR ≤ 0,50, KR ≥ 75 % (см. `reports/`).
- [x] Offline на C/U/N-якорях (15–19, 24–26): эталоны без канонизации и без морали модели.

**DoD для документов + датасет + код + live-отчёт:** выполнен.  
**Остаточный риск live:** единичные fails по длине/KR (02, 12, 13, 19, 21, 25).
