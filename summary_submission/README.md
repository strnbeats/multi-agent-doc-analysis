# Сдача: агент summary

Самодостаточный пакет улучшения агента **summary** (промпт B, 26 фикстур, метрики CR/KR, offline + live отчёты).

В пайплайне репозитория промпт B также прописан в `src/multi_agent_docs/agents/summary.py`.

## Быстрый старт

```bash
cd summary_submission
python3 -m venv .venv && source .venv/bin/activate
# offline без ключей:
PYTHONPATH=src python3 scripts/eval_summary.py --mode mock

# live GigaChat:
cp .env.example .env   # заполнить GIGACHAT_CREDENTIALS (не коммитить .env)
pip install -r requirements.txt
PYTHONPATH=src python3 scripts/eval_summary.py --mode gigachat
```

## Структура

```
summary_submission/
  src/summary_agent/   # prompts A–D (default B), agent, metrics, annotations
  data/datasets/       # 26 txt
  docs/                # аннотации, сравнение промптов, WHAT_WAS_DONE, шпаргалка
  scripts/eval_summary.py
  reports/             # offline sample + live GigaChat
```

## Результат live (промпт B)

См. `reports/eval-live-gigachat.md`: strict **20/26**, avg CR **0,384**, avg KR **95,5%**.

Подробный чеклист ТЗ: `docs/WHAT_WAS_DONE.md`.
