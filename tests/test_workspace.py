from dataclasses import replace
from io import BytesIO
from threading import Event

import pytest
from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfReader

from multi_agent_docs.api_schemas import DocumentDetail
from multi_agent_docs.bootstrap import create_analysis_service
from multi_agent_docs.dashboard import render_document
from multi_agent_docs.errors import LLMError
from multi_agent_docs.llm.mock_client import MockLLMClient
from multi_agent_docs.main import app
from multi_agent_docs.reports import export_report


@pytest.mark.parametrize("fail", [False, True])
def test_live_progress_and_downloads(settings, monkeypatch, fail):
    started, release = Event(), Event()

    class PausedMock(MockLLMClient):
        def ask(self, prompt, *, system_prompt=""):
            started.set()
            assert release.wait(5)
            if fail:
                raise LLMError()
            return super().ask(prompt, system_prompt=system_prompt)

    service = create_analysis_service(replace(settings, api_keys={"a": "x"*40, "b": "y"*40}))
    service.llm_factory = PausedMock
    monkeypatch.setattr("multi_agent_docs.main.create_analysis_service", lambda: service)
    with TestClient(app) as client:
        client.headers["authorization"] = "Bearer " + "x"*40
        result = client.post("/analyze", files={"file": ("Бюджет.txt", b"secret content", "text/plain")})
        url = f"/documents/{result.json()['id']}"
        try:
            assert started.wait(3)
            live = client.get(url).json()
            assert live["progress"][-1]["stage"] == "Analyzer"
            assert live["progress"][-1]["state"] == "running"
            assert "secret content" not in str(live["progress"])
            assert client.get(url + "/export/pdf").status_code == 409
        finally:
            release.set()
        service._queue.join()
        row = client.get(url).json()
        if fail:
            assert row["progress"][-1]["state"] == "failed"
            assert client.get(url + "/export/docx").status_code == 409
            return
        assert [e["stage"] for e in row["progress"]] == [
            "Prepare", "Analyzer", "Summary", "Fact Checker", "Final", "Final Verification"]
        assert all(e["state"] == "done" for e in row["progress"])
        view = render_document(DocumentDetail.model_validate(row))
        assert "Журнал выполнения" in view.stages and view.links.count("download=") == 2
        for fmt in ("pdf", "docx"):
            response = client.get(url + "/export/" + fmt)
            assert response.status_code == 200 and "attachment" in response.headers["content-disposition"]
            assert response.headers["cache-control"] == "no-store"
            stream = BytesIO(response.content)
            if fmt == "pdf":
                text = PdfReader(stream).pages[0].extract_text()
            else:
                text = " ".join(p.text for p in Document(stream).paragraphs)
            assert "Бюджет.txt" in text and row["results"]["final"] in text
        client.headers["authorization"] = "Bearer " + "y"*40
        assert client.get(url + "/export/pdf").status_code == 404
        assert client.get(url + "/export/docx").status_code == 404


def test_chunks_and_legacy_reports(settings, monkeypatch):
    service = create_analysis_service(replace(settings, chunk_target_tokens=16, chunk_overlap_tokens=1))
    monkeypatch.setattr("multi_agent_docs.main.create_analysis_service", lambda: service)
    with TestClient(app) as client:
        accepted = client.post("/analyze", files={"file": ("test.txt", b"several sentences. "*15, "text/plain")})
        service._queue.join()
        row = client.get(f"/documents/{accepted.json()['id']}").json()
        chunks = [e for e in row["progress"] if e["stage"] == "Analyzer"]
        assert len(chunks) > 1 and chunks[-1]["chunk"] == chunks[-1]["total"] == len(chunks)
        assert any(e["stage"] == "Reduce" for e in row.pop("progress"))
        row["results"].pop("final_review")
        row["results"]["final"] = ("Текст <b> & пример. " * 10 + "\n") * 80 + "Конец отчёта"
        row["filename"] = "<img>.txt"
        row["results"]["fact_check"]["contradictions"] = ["Сумма расходится"]
        detail = DocumentDetail.model_validate(row)
        view = render_document(detail)
        assert "Нет журнала" in view.stages and "<img>" not in view.stages
        pdf = PdfReader(BytesIO(export_report(detail, "pdf")))
        assert len(pdf.pages) > 1
        text = " ".join(page.extract_text() for page in pdf.pages)
        assert "Конец отчёта" in text and "Сумма расходится" in text
        assert "Итоговый отчёт не проверен" in text
