from dataclasses import replace
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from multi_agent_docs.bootstrap import create_analysis_service
from multi_agent_docs.dashboard_api import AnalysisAPI
from multi_agent_docs.errors import QueueFullError
from multi_agent_docs.main import app


def test_private_history(monkeypatch, settings):
    keys = {"one": "a" * 40, "two": "b" * 40}
    service = create_analysis_service(replace(settings, api_keys=keys))
    monkeypatch.setattr("multi_agent_docs.main.create_analysis_service", lambda: service)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/documents").status_code == 401
        assert client.post("/analyze").status_code == 401
        client.headers["authorization"] = "Bearer " + keys["one"]
        response = client.post("/analyze", files={"file": ("sample.txt", b"sample", "text/plain")})
        assert response.status_code == 202
        url = "/documents/" + str(response.json()["id"])
        assert client.get(url).status_code == 200
        assert client.get("/documents").json()["total"] == 1
        client.headers["authorization"] = "Bearer " + keys["two"]
        assert client.get("/documents").json() == {"items": [], "total": 0, "limit": 50, "offset": 0}
        assert client.get(url).status_code == 404
        assert keys["one"] not in repr(service.settings)


def test_remote_client_needs_keys(monkeypatch, settings):
    service = create_analysis_service(settings)
    monkeypatch.setattr("multi_agent_docs.main.create_analysis_service", lambda: service)
    with TestClient(app, client=("192.0.2.1", 1234)) as client:
        assert client.get("/documents").status_code == 403


def test_dashboard_history_key():
    def respond(request):
        assert request.headers["authorization"] == "Bearer " + "x" * 40
        return httpx.Response(200, json=dict(items=[], total=0, offset=0, limit=50))

    with AnalysisAPI("http://api.test", api_key="x" * 40, transport=httpx.MockTransport(respond)) as api:
        assert api.history().total == 0


@pytest.mark.parametrize("running,attempts,expected", [
    (False, 1, "completed"), (True, 1, "failed"), (True, 2, "completed"),
])
def test_restart_jobs(settings, running, attempts, expected):
    service = create_analysis_service(replace(settings, max_job_attempts=attempts))
    repo = service.repository
    repo.initialize()
    settings.upload_dir.mkdir()
    path = settings.upload_dir / "analysis-first.txt"
    path.write_text("На 2027 год запланирован запуск.", encoding="utf-8")
    row = repo.create("test.txt", upload_name=path.name, mode="mock")
    if running:
        repo.mark_running(row.id)
    other = repo.create("other.txt", upload_name="analysis-other.txt", mode="real")
    missing = repo.create("missing.txt", upload_name="analysis-missing.txt", mode="mock")
    service.initialize()
    try:
        service._queue.join()
        assert repo.get_by_id(row.id).status == expected
        assert repo.get_by_id(other.id).status == "queued"
        assert repo.get_by_id(missing.id).error_code == "missing_upload"
        assert not path.exists()
    finally:
        service.shutdown()


def test_single_worker_and_capacity(settings):
    service = create_analysis_service(settings)
    service.initialize()
    try:
        with pytest.raises(sqlite3.OperationalError):
            create_analysis_service(settings).initialize()
        service.repository.create("first.txt", limit=1)
        with pytest.raises(QueueFullError):
            service.repository.create("second.txt", limit=1)
    finally:
        service.shutdown()


def test_queue_full_response_cleans_upload(monkeypatch, settings):
    service = create_analysis_service(replace(settings, max_pending_jobs=1))
    monkeypatch.setattr("multi_agent_docs.main.create_analysis_service", lambda: service)
    with TestClient(app) as client:
        service.repository.create("first.txt", mode="mock")
        response = client.post("/analyze", files={"file": ("sample.txt", b"sample", "text/plain")})
        assert response.status_code == 429
        assert response.json()["detail"]["code"] == "queue_full"
        assert not list(settings.upload_dir.glob("analysis-*"))


def test_reject_duplicate_and_short_keys(settings):
    with pytest.raises(ValueError):
        replace(settings, api_keys={"user": "short"})
    with pytest.raises(ValueError):
        replace(settings, api_keys={"a": "x" * 40, "b": "x" * 40})
