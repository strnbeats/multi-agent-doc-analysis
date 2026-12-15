"""Local checks. No external model or existing database is used."""
import io
import json
import logging
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas

from multi_agent_docs.bootstrap import create_analysis_service
from multi_agent_docs.config import Settings
from multi_agent_docs.ingestion.loader import load_document
from multi_agent_docs.llm.mock_client import MockLLMClient
from multi_agent_docs.main import app
try:
    from multi_agent_docs.reports import export_report
except ModuleNotFoundError as e:
    if e.name != "multi_agent_docs.reports":
        raise
    from font_roboto import Roboto
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    pdfmetrics.registerFont(TTFont("Report", Roboto))
    export_report = None
from multi_agent_docs.runner import run_document
from live import PRIVATE, PUBLIC, BASE


def check(group, name, expected, actual):
    print(json.dumps([group, name, str(expected), str(actual), int(expected == actual)], ensure_ascii=False))


def formats(root):
    cells = ["Маяк", "Принято", "47", "Всего", "85"]
    doc = Document()
    table = doc.add_table(rows=1, cols=len(cells))
    for cell, value in zip(table.rows[0].cells, cells):
        cell.text = value
    doc.save(root / "table.docx")
    pdf = Canvas(str(root / "table.pdf"))
    pdf.showPage()
    pdf.setFont("Report", 12)
    pdf.drawString(40, 780, " ".join(cells[:3]))
    pdf.drawString(40, 755, " ".join(cells[3:]))
    pdf.save()
    for ext, text in {
        "csv": ",".join(cells), "txt": "\n".join(cells),
        "md": "| " + " | ".join(cells) + " |\n" + "|---"*5 + "|",
        "html": "<table><tr><td>" + "</td><td>".join(cells) + "</td></tr></table>",
    }.items():
        (root / f"table.{ext}").write_text(text, encoding="utf8")
    for path in sorted(root.glob("table.*")):
        try:
            actual = " ".join(re.findall(r"\w+", load_document(str(path))))
        except Exception as e:
            actual = type(e).__name__
        check("Форматы", path.suffix, " ".join(cells), actual)
    for ext, content, expected in [("pdf", b"broken", "CorruptDocumentError"),
                                   ("docx", b"broken", "CorruptDocumentError"),
                                   ("txt", b" ", "EmptyDocumentError"),
                                   ("txt", b"a\x00b", "CorruptDocumentError")]:
        path = root / ("broken." + ext)
        path.write_bytes(content)
        try:
            load_document(str(path))
            actual = "Принят"
        except Exception as e:
            actual = type(e).__name__
        check("Форматы", ext + (" пустой" if content == b" " else " повреждён"), expected, actual)


class Fault(MockLLMClient):
    def __init__(self, kind, n):
        self.kind, self.n, self.calls = kind, n, 0

    def ask(self, prompt, *, system_prompt=""):
        self.calls += 1
        ans = super().ask(prompt, system_prompt=system_prompt)
        if self.n and (self.kind != "JSON" or ans.content.startswith("{")):
            self.n -= 1
            if self.kind == "timeout":
                raise TimeoutError(PUBLIC)
            if self.kind in ("JSON", "empty"):
                return ans.model_copy(update={"content": "{" if self.kind == "JSON" else " "})
            req = httpx.Request("POST", "https://test.invalid/")
            httpx.Response(int(self.kind), request=req).raise_for_status()
        return ans


def faults(root, settings):
    path = root / "report.txt"
    path.write_text(BASE)
    for kind, n, expected in [("timeout", 1, "OK / 6"), ("429", 2, "OK / 7"),
                              ("503", 1, "OK / 6"), ("empty", 1, "OK / 6"),
                              ("JSON", 1, "OK / 6"), ("503", 5, "TransientLLMError / 3"),
                              ("400", 1, "LLMError / 1")]:
        client = Fault(kind, n)
        try:
            with patch("multi_agent_docs.llm.client.sleep"):
                run_document(str(path), client, settings)
            outcome = "OK"
        except Exception as e:
            outcome = type(e).__name__
        check("Сбои", f"{kind} × {n}", expected, f"{outcome} / {client.calls}")


def extract(raw, ext):
    stream = io.BytesIO(raw)
    if ext == "pdf":
        return " ".join(p.extract_text() for p in PdfReader(stream).pages)
    return " ".join(p.text for p in Document(stream).paragraphs)


def privacy(settings):
    service = create_analysis_service(settings)
    log = io.StringIO()
    handler = logging.StreamHandler(log)
    logger = logging.getLogger()
    old = logger.level
    logger.setLevel(logging.INFO)
    try:
        with patch("multi_agent_docs.main.create_analysis_service", return_value=service), TestClient(app) as c:
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)

            def upload():
                res = c.post("/analyze", files={"file": ("sample.txt", PUBLIC.encode(), "text/plain")})
                service._queue.join()
                return "/documents/" + str(res.json()["id"])

            c.headers["authorization"] = "Bearer " + settings.api_keys["a"]
            url = upload()
            detail = c.get(url)
            check("Доступ", "Владелец", 200, detail.status_code)
            check("Доступ", "Закрытые метки в ответе", False, any(x in detail.text for x in [PRIVATE, *settings.api_keys.values()]))
            for ext in ["pdf", "docx"]:
                res = c.get(url + "/export/" + ext)
                txt = extract(res.content, ext) if res.status_code == 200 else ""
                check("Доступ", "Экспорт владельца " + ext, True,
                      "Анализ документа" in txt and all(x not in txt for x in [PRIVATE, *settings.api_keys.values()]))
            service.llm_factory = lambda: Fault("timeout", 4)
            err = c.get(upload()).json()
            check("Доступ", "Сбой без текста документа", True, bool(err.get("error_code")) and PUBLIC not in str(err))
            c.headers["authorization"] = "Bearer " + settings.api_keys["b"]
            for suffix in ["", "/export/pdf", "/export/docx"]:
                check("Доступ", "Чужой документ " + suffix, 404, c.get(url + suffix).status_code)
            listing = c.get("/documents")
            check("Доступ", "Чужой список пуст", True, listing.status_code == 200 and "sample.txt" not in listing.text)
            del c.headers["authorization"]
            check("Доступ", "Без ключа", 401, c.get(url).status_code)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old)
    if "gigachat_error" not in log.getvalue():
        raise RuntimeError("Log capture unavailable")
    for item, token in [("документ", PUBLIC), ("настройки", PRIVATE), ("Bearer", settings.api_keys["a"])]:
        check("Журнал", item, False, token in log.getvalue())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = Settings(app_mode="mock", database_path=root/"bench.db", upload_dir=root/"jobs",
                          max_upload_bytes=1000000, max_document_tokens=250000, chunk_target_tokens=8000,
                          chunk_overlap_tokens=300, gigachat_credentials=PRIVATE, gigachat_scope="test",
                          gigachat_model="test", gigachat_verify_ssl=True, gigachat_ca_bundle_file=None,
                          **({"api_keys": {"a": "x"*40, "b": "y"*40}} if export_report else {}))
        formats(root)
        faults(root, config)
        if export_report:
            privacy(config)
        else:
            print("Access and exports skipped. Requires analysis-workspace.", file=sys.stderr)
