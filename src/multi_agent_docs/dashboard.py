"""Gradio-вкладки из dashboard/70b7028, адаптированные под фоновый HTTP API."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import NamedTuple

from html import escape

from .errors import AppError
from .ingestion.loader import load_document
from .literature import arxiv_records, reference_ids, search
from .api_schemas import DocumentDetail
from .workspace import HEADER, EMPTY, timeline, downloads
from .dashboard_api import AnalysisAPI, DashboardError


class View(NamedTuple):
    document_id: int | None
    status: str
    analysis: str = ""
    summary: str = ""
    fact_check: str = ""
    final: str = ""
    token_usage: dict | None = None
    by_agent: dict | None = None
    final_review_status: str = ""
    final_review_doubtful_claims: str = ""
    final_review_contradictions: str = ""
    review_summary: str = ""
    stages: str = ""
    links: str = ""


STATUS_LABELS = {
    "queued": "В очереди",
    "running": "Выполняется",
    "completed": "Завершён",
    "failed": "Ошибка анализа",
}

FINAL_REVIEW_LABELS = {
    "not_evaluated": "Итоговый отчёт не проверен",
    "no_flags": "Проверяющая модель не отметила замечаний",
    "needs_review": "Требуется проверка итогового отчёта: есть замечания",
}


def render_document(record: DocumentDetail) -> View:
    status = record.status.value
    message = f"{status} — {STATUS_LABELS[status]}"
    if record.error_message:
        message += f": {record.error_message}"
    results = record.results
    review_status = ""
    review_doubts = ""
    review_contradictions = ""
    if results is not None:
        review = results.final_review
        if review is None:
            review_status = "Итоговый отчёт не проверен"
        else:
            review_status = f"{review.status} — {FINAL_REVIEW_LABELS[review.status]}"
            review_doubts = "\n".join(
                f"• {claim}" for claim in review.doubtful_claims
            ) or "Не отмечены"
            review_contradictions = "\n".join(
                f"• {claim}" for claim in review.contradictions
            ) or "Не отмечены"

    return View(
        document_id=record.id,
        status=message,
        stages=timeline(record.progress, status, record.filename),
        links=downloads(record),
        analysis=results.analysis if results else "",
        summary=results.summary if results else "",
        fact_check=json.dumps(results.fact_check.model_dump(), ensure_ascii=False, indent=2) if results else "",
        final=results.final if results else "",
        token_usage=record.token_usage.model_dump(exclude={"by_agent"}),
        by_agent={name: usage.model_dump() for name, usage in record.token_usage.by_agent.items()},
        final_review_status=review_status,
        final_review_doubtful_claims=review_doubts,
        final_review_contradictions=review_contradictions,
        review_summary=results.final_review.verification_summary if results and results.final_review else "",
    )


def watch_analysis(file_path, base_url, *, check_references=False, poll_interval=.5, max_wait=300, transport=None, api_key=""):
    """Отправить один POST и показывать статусы; остановка ожидания не отменяет задачу."""
    if not file_path:
        yield View(None, "Сначала выберите документ.")
        return
    document_id = None
    try:
        with AnalysisAPI(base_url, transport=transport, api_key=api_key) as api:
            accepted = api.submit(file_path, check_references=check_references)
            document_id = accepted.id
            yield View(document_id, f"{accepted.status.value} — {STATUS_LABELS[accepted.status.value]}", stages=timeline(status="queued"))
            deadline = time.monotonic() + max_wait
            while True:
                record = api.get_document(document_id)
                yield render_document(record)
                if record.status.value in {"completed", "failed"}:
                    return
                if time.monotonic() >= deadline:
                    yield View(document_id, f"{record.status.value} — Ожидание остановлено. Нажмите «Открыть по ID».")
                    return
                time.sleep(poll_interval)
    except DashboardError as error:
        hint = " Сохраните ID и обновите статус; повторная загрузка создаст новую задачу." if document_id else ""
        yield View(document_id, f"{error}{hint}")


def refresh_document(document_id, base_url, *, transport=None, api_key=""):
    if document_id is None or document_id < 1 or int(document_id) != document_id:
        return View(None, "Укажите положительный целочисленный ID анализа.")
    try:
        with AnalysisAPI(base_url, transport=transport, api_key=api_key) as api:
            return render_document(api.get_document(int(document_id)))
    except DashboardError as error:
        return View(int(document_id), str(error))


def literature_cards(label, rows):
    cards = "".join(
        f'<a class="paper" href="{escape(row["url"])}" target="_blank" rel="noopener noreferrer">'
        f'<strong>{escape(row["title"])}</strong><span>{escape(row["first_author"])} · '
        f'{escape(row["url"])} ↗</span></a>' for row in rows
    )
    return f'<div class="papers"><small>{escape(label)}</small>{cards}</div>'


def find_references(path):
    if not path:
        return "Сначала выберите документ."
    try:
        ids = reference_ids(load_document(path))
    except (AppError, OSError):
        return "Не удалось прочитать документ."
    if not ids:
        return "Ссылок с современными идентификаторами arXiv не найдено."
    records = arxiv_records(ids[:20])
    label = f"arXiv · получено {len(records)} из {min(len(ids), 20)} записей"
    if len(ids) > 20:
        label += f" · всего ID в документе {len(ids)}"
    if not records:
        label += " · проверьте ID или повторите запрос позже"
    return literature_cards(label, records.values())


def build_dashboard():
    # Gradio остаётся необязательной зависимостью backend и offline-тестов клиента.
    import gradio as gr

    base_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

    def display(view):
        facts = ""
        if view.fact_check:
            info = json.loads(view.fact_check)
            facts = info["verification_summary"]
            for field, label in (("doubtful_claims", "Сомнительные утверждения"),
                                 ("contradictions", "Противоречия")):
                facts += "\n\n" + label + "\n" + ("\n".join("• " + v for v in info[field]) or "Не отмечены")
            facts += "\n\nШаблонность текста (эвристика) — " + info["neuroslop"]["explanation"]
        state, _, message = view.status.partition(" — ")
        placeholder = EMPTY
        if state in {"queued", "running"}:
            placeholder = ('<div class="no-report"><strong>Готовим отчёт</strong>'
                           '<span>Результат и файлы для скачивания появятся здесь автоматически.</span></div>')
        return view._replace(status=message if state in STATUS_LABELS else view.status,
                             final_review_status=view.final_review_status.split(" — ", 1)[-1],
                             fact_check=facts, stages=view.stages or timeline(),
                             links=view.links or placeholder)

    def analyze_file(file_path, key, lookup):
        for view in watch_analysis(file_path, base_url, api_key=key, check_references=lookup):
            yield display(view)

    def refresh(document_id, key):
        return display(refresh_document(document_id, base_url, api_key=key))

    def history(key):
        try:
            with AnalysisAPI(base_url, api_key=key) as api:
                page = api.history()
            return [[item.id, item.filename, item.created_at.strftime("%d.%m.%Y %H:%M"),
                     STATUS_LABELS[item.status.value], item.token_usage.total_tokens]
                    for item in page.items], f"Показано {len(page.items)} из {page.total}"
        except DashboardError as error:
            return [], str(error)

    css = Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8")
    legacy = int(gr.__version__.split(".")[0]) < 6
    with gr.Blocks(title="arXivариус — анализ документов", **({"css": css} if legacy else {})) as demo:
        gr.HTML(HEADER)
        with gr.Row(elem_id="desk"):
            with gr.Column(scale=4, min_width=305, elem_id="sidebar"):
                gr.HTML("<h2>Новый анализ</h2><p>PDF, DOCX, TXT, HTML, Markdown или CSV</p>")
                file_input = gr.File(show_label=False, elem_id="source", height=155,
                                     file_types=[".pdf", ".txt", ".docx", ".html", ".htm", ".md", ".markdown", ".csv"],
                                     type="filepath")
                lookup = gr.Checkbox(label="Сверить первых авторов с arXiv", value=False,
                                     info="В режиме real отправим до 20 ID в arXiv. Проверка расходует токены GigaChat.")
                analyze_button = gr.Button("Запустить анализ  →", variant="primary", elem_id="submit-doc")
                gr.HTML("<p>В режиме real текст передаётся GigaChat. В режиме mock используются тестовые ответы.</p>")
                with gr.Accordion("Доступ к API", open=False):
                    key = gr.Textbox(label="Ключ доступа к API", type="password",
                                     placeholder="Для командного режима")
                with gr.Row(elem_id="lookup"):
                    document_id = gr.Number(label="ID анализа", precision=0, min_width=85, scale=2)
                    refresh_button = gr.Button("Открыть по ID", scale=3, min_width=110)
                status_output = gr.Textbox(label="Статус выполнения", interactive=False, placeholder="Готов к загрузке")
            with gr.Column(scale=9, min_width=300, elem_id="workspace-main"):
                stages = gr.HTML(timeline(), elem_id="track")
                with gr.Tabs(elem_id="results"):
                    with gr.Tab("Отчёт"):
                        links = gr.HTML(EMPTY)
                        final_output = gr.Markdown()
                        review_status_output = gr.Textbox(label="Проверка итогового отчёта", interactive=False, elem_id="verdict")
                        with gr.Accordion("Заключение и замечания", open=False, elem_id="notes"):
                            review_summary = gr.Textbox(label="Заключение проверяющего", interactive=False)
                            review_doubts_output = gr.Textbox(label="Сомнительные утверждения итогового отчёта",
                                                             lines=2, interactive=False)
                            review_contradictions_output = gr.Textbox(label="Противоречия итогового отчёта",
                                                                      lines=2, interactive=False)
                    with gr.Tab("Анализ"):
                        analysis_output = gr.Markdown()
                    with gr.Tab("Сводка"):
                        summary_output = gr.Markdown()
                    with gr.Tab("Факты"):
                        fact_output = gr.Textbox(label="Первичная проверка анализа и сводки", lines=12, interactive=False)
                    with gr.Tab("Источники"):
                        gr.Markdown("Поиск по названию в Crossref или по ID в arXiv. "
                                    "Совпадение в выдаче требует проверки.")
                        with gr.Row():
                            query = gr.Textbox(label="Название или arXiv ID", placeholder="1706.03762",
                                               scale=4, max_lines=1)
                            find = gr.Button("Найти", variant="primary", scale=1, min_width=100)
                        references = gr.Button("Найти ссылки arXiv из выбранного файла")
                        gr.Markdown("При поиске отправляется введённый запрос. Для файла в arXiv "
                                    "уйдут только первые 20 уникальных ID.")
                        papers = gr.HTML()
                        for event in (find.click, query.submit):
                            event(lambda q: literature_cards(*search(q)), inputs=query, outputs=papers)
                        references.click(find_references, inputs=file_input, outputs=papers)
                        file_input.change(lambda: "", outputs=papers)
                    with gr.Tab("Токены"):
                        token_output = gr.JSON(label="Общий расход")
                        agent_output = gr.JSON(label="Расход по агентам")
                    with gr.Tab("История"):
                        history_button = gr.Button("Загрузить последние 50 анализов")
                        history_status = gr.Textbox(label="История анализов", interactive=False)
                        history_table = gr.Dataframe(headers=["ID", "Файл", "Время UTC", "Статус", "Токены"],
                                                     interactive=False)
                        gr.Markdown("Введите ID в поле «ID анализа» и нажмите «Открыть по ID».")
                        history_button.click(history, inputs=key, outputs=[history_table, history_status])
        outputs = [
            document_id, status_output, analysis_output, summary_output,
            fact_output, final_output, token_output, agent_output,
            review_status_output, review_doubts_output, review_contradictions_output, review_summary,
            stages, links,
        ]
        analyze_button.click(analyze_file, inputs=[file_input, key, lookup], outputs=outputs, show_progress="hidden")
        refresh_button.click(refresh, inputs=[document_id, key], outputs=outputs, show_progress="hidden")
    return demo


if __name__ == "__main__":
    import gradio as gr
    options = {}
    if int(gr.__version__.split(".")[0]) >= 6:
        options["css"] = Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8")
    build_dashboard().queue().launch(
        server_name=os.getenv("DASHBOARD_HOST", "127.0.0.1"),
        server_port=int(os.getenv("DASHBOARD_PORT", "7860")),
        share=False, **options,
    )
