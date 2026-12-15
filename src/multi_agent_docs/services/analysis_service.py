import logging
from dataclasses import replace
import sqlite3
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from time import perf_counter
from typing import Callable, List, Optional, Tuple

from ..config import Settings
from ..database.repository import DocumentRepository
from ..errors import AppError, PipelineError
from ..ingestion.loader import validate_document
from ..llm.client import LLMClient, get_default_client
from ..models import DocumentRecord, PipelineResult
from ..progress import Progress
from ..runner import run_document

logger = logging.getLogger(__name__)

Runner = Callable[[str, LLMClient, Settings], PipelineResult]


class AnalysisService:
    def __init__(
        self,
        repository: DocumentRepository,
        settings: Settings,
        runner: Runner = run_document,
        llm_factory: Callable[[], LLMClient] = get_default_client,
    ):
        """Собрать бизнес-сервис с repository, runner и LLM-фабрикой."""
        self.repository = repository
        self.settings = settings
        self.runner = runner
        self.llm_factory = llm_factory
        self._queue: Queue[Optional[Tuple[int, Path]]] = Queue()
        self._stop = Event()
        self._active = None
        self._worker: Optional[Thread] = None

    def initialize(self) -> None:
        """Подготовить БД, временный каталог и фоновый worker."""
        db = self.settings.database_path.resolve()
        db.parent.mkdir(parents=True, exist_ok=True)
        # Отдельная SQLite-блокировка освобождается ОС даже после аварийного выхода.
        lock = sqlite3.connect(str(db) + ".worker", timeout=0, check_same_thread=False)
        try:
            lock.execute("BEGIN EXCLUSIVE")
            self.repository.initialize()
            self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
            self._queue = Queue()
            for row in self.repository.recover(self.settings.app_mode, self.settings.max_job_attempts):
                name = row["upload_name"]
                path = self.settings.upload_dir / name
                if Path(name).name != name or not name.startswith("analysis-") or path.is_symlink():
                    self.repository.fail(row["id"], "invalid_upload", "Некорректный файл задачи")
                    self.repository.forget_upload(row["id"])
                elif row["status"] != "queued":
                    self._cleanup(row["id"], path)
                elif not path.is_file():
                    self.repository.fail(row["id"], "missing_upload", "Файл задачи недоступен")
                    self.repository.forget_upload(row["id"])
                else:
                    self._queue.put((row["id"], path))
            self._stop.clear()
            self._worker = Thread(target=self._run_locked, args=(lock,), name="analysis-worker", daemon=True)
            self._worker.start()
        except BaseException:
            lock.close()
            raise

    def _run_locked(self, lock):
        try:
            self._worker_loop()
        finally:
            lock.close()

    def _cleanup(self, document_id, path):
        try:
            path.unlink(missing_ok=True)
            self.repository.forget_upload(document_id)
        except (OSError, sqlite3.Error):
            logger.warning("Отложена очистка файла задачи %s", document_id)

    def shutdown(self) -> None:
        """Остановить приём фоновых задач и дождаться worker."""
        self._stop.set()
        self._queue.put(None)
        if self._worker:
            self._worker.join(timeout=5)

    def submit(self, file_path: Path, original_filename: str, owner="") -> DocumentRecord:
        """Проверить файл, зарегистрировать задачу и поставить её в очередь."""
        if file_path.parent.resolve() != self.settings.upload_dir.resolve() or file_path.is_symlink():
            raise PipelineError("Некорректный каталог документа")
        if not file_path.name.startswith("analysis-"):
            raise PipelineError("Некорректное имя временного файла")
        validate_document(str(file_path))
        record = self.repository.create(
            original_filename, owner=owner, upload_name=file_path.name,
            mode=self.settings.app_mode, limit=self.settings.max_pending_jobs,
        )
        self._queue.put((record.id, file_path))
        return record

    def get_document(self, document_id: int, owner="") -> Optional[DocumentRecord]:
        """Вернуть одну запись истории."""
        record = self.repository.get_by_id(document_id, owner)
        active = self._active
        if record and record.status == "running" and active and active[0] == document_id:
            record.result = {"progress": active[1].snapshot()}
        return record

    def list_documents(self, limit: int, offset: int, owner="") -> Tuple[List[DocumentRecord], int]:
        """Вернуть страницу истории анализов."""
        return self.repository.get_all(limit, offset, owner)

    def is_healthy(self) -> bool:
        """Проверить repository и состояние фонового worker."""
        return (
            self.repository.is_healthy()
            and self._worker is not None
            and self._worker.is_alive()
        )

    def _worker_loop(self) -> None:
        """Последовательно выполнять задачи очереди и сохранять результат."""
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            document_id, file_path = item
            started = perf_counter()
            try:
                progress = Progress()
                self._active = (document_id, progress)
                self.repository.mark_running(document_id)
                with progress.track():
                    # The server-generated upload name persists the opt-in across queue recovery.
                    settings = replace(self.settings, check_references=file_path.name.startswith("analysis-arxiv-"))
                    output = self.runner(str(file_path), self.llm_factory(), settings)
                result = {
                    "progress": progress.snapshot(),
                    "analysis": output.analysis,
                    "summary": output.summary,
                    "fact_check": output.fact_check.model_dump(),
                    "final": output.final,
                    "token_usage_by_agent": {
                        name: value.model_dump()
                        for name, value in output.token_usage.by_agent.items()
                    },
                }
                if output.final_review is not None:
                    result["final_review"] = output.final_review.model_dump()
                if output.metadata is not None:
                    result["metadata"] = output.metadata.model_dump()
                self.repository.complete(
                    document_id,
                    result,
                    output.fact_check.neuroslop.probability,
                    output.token_usage,
                )
            except AppError as error:
                # Причина исключения SDK может содержать ответ модели и заголовки.
                logger.error("Analysis %s failed: %s (%.2fs)", document_id, error.code,
                             perf_counter() - started)
                self._safe_fail(document_id, error.code, error.public_message)
            except Exception as cause:
                logger.error("Analysis %s failed: %s (%.2fs)", document_id, type(cause).__name__,
                             perf_counter() - started)
                error = PipelineError()
                self._safe_fail(document_id, error.code, error.public_message)
            finally:
                self._active = None
                self._cleanup(document_id, file_path)
                self._queue.task_done()

    def _safe_fail(self, document_id: int, code: str, message: str) -> None:
        """Попытаться сохранить ошибку, не завершая worker."""
        try:
            self.repository.fail(document_id, code, message, progress=self._active[1].snapshot())
        except AppError:
            logger.exception("Could not persist failure for analysis %s", document_id)
