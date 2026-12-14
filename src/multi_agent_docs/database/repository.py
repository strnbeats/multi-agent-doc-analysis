import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from ..errors import QueueFullError, StorageError
from ..models import DocumentRecord, DocumentStatus, TokenUsage
from .db import Database


def utc_now() -> datetime:
    """Вернуть текущее время UTC для записей базы."""
    return datetime.now(timezone.utc)


class DocumentRepository:
    def __init__(self, database: Database):
        """Привязать repository к SQLite-подключению."""
        self.database = database

    def initialize(self) -> None:
        """Применить миграции и подготовить базу."""
        try:
            self.database.initialize()
        except sqlite3.Error as error:
            raise StorageError() from error

    def create(self, filename: str, *, owner="", upload_name=None, mode=None, limit=None) -> DocumentRecord:
        """Создать запись анализа в статусе queued."""
        now = utc_now().isoformat()
        try:
            with self.database.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if limit is not None and connection.execute(
                    """SELECT count(*) FROM documents WHERE status IN ('queued', 'running')
                       AND run_mode IS ?""", (mode,)
                ).fetchone()[0] >= limit:
                    raise QueueFullError()
                cursor = connection.execute(
                    """INSERT INTO documents(filename, created_at, updated_at, status,
                                             owner, upload_name, run_mode)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (filename, now, now, DocumentStatus.QUEUED.value, owner, upload_name, mode),
                )
                document_id = cursor.lastrowid
                row = connection.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
                return self._to_record(row)
        except sqlite3.Error as error:
            raise StorageError() from error

    def mark_running(self, document_id: int) -> None:
        """Перевести анализ в статус running."""
        try:
            with self.database.connect() as connection:
                changed = connection.execute(
                    """UPDATE documents SET status='running', attempts=attempts+1, updated_at=?
                       WHERE id=? AND status='queued'""", (utc_now().isoformat(), document_id)
                )
                if not changed.rowcount:
                    raise StorageError()
        except sqlite3.Error as error:
            raise StorageError() from error

    def recover(self, mode, max_attempts):
        """Восстановить очередь текущего режима до запуска единственного worker."""
        with self.database.connect() as connection:
            connection.execute(
                """UPDATE documents SET status='failed', updated_at=?, error_code='backend_restarted',
                   error_message='Анализ прерван. Повторите загрузку.'
                   WHERE status IN ('running','queued') AND
                   (upload_name IS NULL OR run_mode IS NULL OR (run_mode=? AND attempts>=?))""",
                (utc_now().isoformat(), mode, max_attempts),
            )
            connection.execute(
                "UPDATE documents SET status='queued' WHERE status='running' AND run_mode=?", (mode,)
            )
            return connection.execute(
                """SELECT id, upload_name, status FROM documents
                   WHERE run_mode=? AND upload_name IS NOT NULL ORDER BY id""", (mode,)
            ).fetchall()

    def forget_upload(self, document_id):
        with self.database.connect() as connection:
            connection.execute("UPDATE documents SET upload_name=NULL WHERE id=?", (document_id,))

    def complete(
        self,
        document_id: int,
        result: Dict[str, Any],
        neuroslop: float,
        usage: TokenUsage,
    ) -> None:
        """Сохранить успешный результат и статистику токенов."""
        now = utc_now().isoformat()
        try:
            with self.database.connect() as connection:
                connection.execute(
                    """
                    UPDATE documents
                    SET status = ?, updated_at = ?, result = ?, neuroslop = ?,
                        input_tokens = ?, output_tokens = ?, total_tokens = ?,
                        error_code = NULL, error_message = NULL
                    WHERE id = ?
                    """,
                    (
                        DocumentStatus.COMPLETED.value,
                        now,
                        json.dumps(result, ensure_ascii=False),
                        neuroslop,
                        usage.input_tokens,
                        usage.output_tokens,
                        usage.total_tokens,
                        document_id,
                    ),
                )
        except (sqlite3.Error, TypeError, ValueError) as error:
            raise StorageError() from error

    def fail(self, document_id: int, error_code: str, error_message: str, *, progress=None) -> None:
        """Сохранить безопасную ошибку завершения анализа."""
        now = utc_now().isoformat()
        try:
            with self.database.connect() as connection:
                connection.execute(
                    """
                    UPDATE documents
                    SET status = ?, updated_at = ?, error_code = ?, error_message = ?, result = ?
                    WHERE id = ?
                    """,
                    (DocumentStatus.FAILED.value, now, error_code, error_message,
                     json.dumps({"progress": progress}) if progress else None, document_id),
                )
        except sqlite3.Error as error:
            raise StorageError() from error

    def mark_interrupted(self) -> int:
        """Пометить незавершённые после рестарта задачи ошибкой."""
        now = utc_now().isoformat()
        try:
            with self.database.connect() as connection:
                cursor = connection.execute(
                    """
                    UPDATE documents
                    SET status = 'failed', updated_at = ?, error_code = 'backend_restarted',
                        error_message = 'Анализ прерван перезапуском backend'
                    WHERE status IN ('queued', 'running')
                    """,
                    (now,),
                )
                return cursor.rowcount
        except sqlite3.Error as error:
            raise StorageError() from error

    def get_by_id(self, document_id: int, owner="") -> Optional[DocumentRecord]:
        """Получить анализ по идентификатору."""
        try:
            with self.database.connect() as connection:
                row = connection.execute(
                    "SELECT * FROM documents WHERE id = ? AND owner = ?", (document_id, owner)
                ).fetchone()
            return self._to_record(row) if row else None
        except (sqlite3.Error, ValueError, TypeError) as error:
            raise StorageError() from error

    def get_all(self, limit: int, offset: int, owner="") -> Tuple[List[DocumentRecord], int]:
        """Получить страницу истории и общее число записей."""
        try:
            with self.database.connect() as connection:
                total = connection.execute("SELECT COUNT(*) FROM documents WHERE owner=?", (owner,)).fetchone()[0]
                rows = connection.execute(
                    """
                    SELECT id, filename, created_at, updated_at, status, neuroslop,
                           input_tokens, output_tokens, total_tokens, error_code, error_message
                    FROM documents WHERE owner=?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (owner, limit, offset),
                ).fetchall()
            return [self._to_record(row) for row in rows], total
        except (sqlite3.Error, ValueError, TypeError) as error:
            raise StorageError() from error

    def is_healthy(self) -> bool:
        """Проверить доступность слоя хранения."""
        try:
            return self.database.is_healthy()
        except sqlite3.Error:
            return False

    @staticmethod
    def _to_record(row: sqlite3.Row) -> DocumentRecord:
        """Преобразовать SQLite-строку в доменную модель."""
        data = dict(row)
        data["result"] = json.loads(data["result"]) if data.get("result") else None
        return DocumentRecord.model_validate(data)
