"""Представление этапов запуска и ссылки на отчёт без общего файлового кэша."""
from base64 import b64encode
from html import escape

from .reports import MIME, export_report

STAGES = {"References": "arXiv", "Verbatim": "Дословная справка", "Summary Check": "Сверка сводки", "Prepare": "Подготовка", "Analyzer": "Анализ", "Summary": "Сводка",
          "Fact Checker": "Фактчек", "Reduce": "Сведение", "Final": "Отчёт",
          "Final Verification": "Проверка", "Final Repair": "Правка"}
DEFAULT = ["Analyzer", "Summary", "Fact Checker", "Final", "Final Verification"]

HEADER = """<div class="mast"><div class="identity">
<svg width="37" height="37" viewBox="0 0 40 40" fill="none" aria-hidden="true">
<rect width="40" height="40" rx="11" fill="#106855"/>
<path d="M10 28V12L27 8V24L10 28Z" fill="#b9efb2"/><path d="M15 31V15L31 12V28L15 31Z" fill="white"/>
<path d="M19 19l9-2m-9 6 6-1" stroke="#106855" stroke-width="1.7"/></svg>
<span>arXivариус</span></div><span class="mast-label">Анализ документов и проверка источников</span></div>"""

EMPTY = """<div class="no-report"><svg width="130" height="108" viewBox="0 0 130 108" fill="none" aria-hidden="true">
<ellipse cx="62" cy="93" rx="49" ry="6" fill="#e1ebe5"/>
<g stroke="#658a80" stroke-width="1.5" stroke-linejoin="round">
<rect x="27" y="13" width="57" height="73" rx="6" transform="rotate(-12 56 50)" fill="#b8e3cb"/>
<rect x="42" y="12" width="58" height="76" rx="6" transform="rotate(6 71 50)" fill="#fff"/>
<path d="M55 29l22 2m-23 10 34 3m-35 6 34 3m-35 6 19 2" stroke-linecap="round" stroke-width="3"/>
<circle cx="92" cy="69" r="15" fill="#ebf8ce" stroke="#186d5b" stroke-width="3"/>
<path d="M103 80l11 12" stroke="#186d5b" stroke-width="5" stroke-linecap="round"/></g></svg>
<strong>Здесь появится отчёт</strong><span>Выберите файл и запустите анализ. Ссылки на статьи можно проверить во вкладке «Источники».</span></div>"""


def timeline(events=(), status="", filename=""):
    order = list(DEFAULT)
    if any(e.chunk for e in events):
        order = ["Analyzer", "Fact Checker", "Reduce", "Summary", "Summary Check", "Final", "Final Verification"]
    if any(e.stage == "Verbatim" for e in events):
        order = ["Analyzer", "Fact Checker", "Verbatim", "Final Verification"]
    elif any(e.stage == "Summary Check" for e in events) and not any(e.chunk for e in events):
        order = ["Analyzer", "Fact Checker", "Summary", "Summary Check", "Final", "Final Verification"]
    if any(e.stage == "Final Repair" for e in events):
        order.append("Final Repair")
    if any(e.stage == "References" for e in events):
        order.append("References")
    last = events[-1] if events else None
    description = {"queued": "В очереди", "running": "Обработка", "failed": "Ошибка анализа",
                   "completed": "Завершено" if events else "Нет журнала этапов"}.get(status, "Ожидание файла")
    if last and status == "running":
        description = STAGES.get(last.stage, "Обработка")
        if last.chunk:
            description += f" · фрагмент {last.chunk} из {last.total}"
    steps = []
    for i, name in enumerate(order, 1):
        runs = [e for e in events if e.stage == name]
        state = runs[-1].state if runs else "waiting"
        symbol = {"running": "●", "done": "✓", "failed": "!"}.get(state, f"{i:02}")
        elapsed = sum(e.seconds for e in runs)
        details = ("&lt; 0,01 с" if elapsed < .01 else f"{elapsed:.2f} с") if runs else "—"
        if status == "completed" and not runs and events:
            details = "Пропущен"
        if len(runs) > 1:
            details += f" · {len(runs)} выз."
        steps.append(f'<div class="step {state}"><b>{symbol}</b><strong>{STAGES[name]}</strong>'
                     f'<small>{details}</small></div>')
    log = ""
    if events:
        rows = []
        for event in events:
            label = STAGES.get(event.stage, "Этап")
            if event.chunk:
                label += f" · {event.chunk}/{event.total}"
            state = {"running": "В работе", "done": "Завершён", "failed": "Ошибка"}.get(event.state, "")
            rows.append(f"<li>{label} — {state}, {event.seconds:.3f} с</li>")
        log = '<details><summary>Журнал выполнения</summary><ol>' + "".join(rows) + "</ol></details>"
    return (f'<div class="tracker"><div class="trackhead"><strong>Работа агентов</strong>'
            f'<span aria-live="polite">{description}</span></div><div class="steps">{"".join(steps)}</div>'
            f'<div class="filecaption">{escape(filename)}</div>{log}</div>')


def downloads(record):
    if not record.results:
        return ""
    links = []
    for fmt in MIME:
        data = b64encode(export_report(record, fmt)).decode("ascii")
        links.append(f'<a href="data:{MIME[fmt]};base64,{data}" download="analysis-{record.id}.{fmt}">'
                     f'↓ {fmt.upper()}</a>')
    return '<div class="downloads"><strong>Скачать отчёт</strong>' + "".join(links) + "</div>"
