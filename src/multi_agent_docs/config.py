from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _int_setting(name: str, default: int) -> int:
    """Прочитать положительное целочисленное значение окружения."""
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} должен быть положительным числом")
    return value


@dataclass(frozen=True)
class Settings:
    app_mode: str
    database_path: Path
    upload_dir: Path
    max_upload_bytes: int
    max_document_tokens: int
    chunk_target_tokens: int
    chunk_overlap_tokens: int
    gigachat_credentials: str | None = field(repr=False)
    gigachat_scope: str
    gigachat_model: str
    gigachat_verify_ssl: bool
    final_repair_enabled: bool = True
    final_review_context_tokens: int = 32_768
    gigachat_ca_bundle_file: Path | None = None
    chunk_workers: int = 1

    api_keys: dict[str, str] = field(default_factory=dict, repr=False)
    max_pending_jobs: int = 32
    max_job_attempts: int = 1
    reduction_context_tokens: int = 32768
    adaptive_routing: bool = True
    check_references: bool = False

    def __post_init__(self) -> None:
        """Проверить согласованность настроек после создания."""
        if self.reduction_context_tokens <= 4096:
            raise ValueError("REDUCTION_CONTEXT_TOKENS должен превышать резерв 4096")
        keys = self.api_keys
        if not isinstance(keys, dict) or any(
            not isinstance(user, str) or not user.strip() or not isinstance(key, str)
            or not key.isascii() or not key.isprintable() or " " in key or len(key) < 32
            for user, key in keys.items()
        ) or len(set(keys.values())) != len(keys):
            raise ValueError("API_KEYS должен содержать уникальные ключи длиной от 32 символов")
        if self.app_mode not in {"real", "mock"}:
            raise ValueError("APP_MODE должен быть real или mock")
        if not 1 <= self.chunk_workers <= 4:
            raise ValueError("CHUNK_WORKERS должен быть от 1 до 4")
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS должен быть меньше CHUNK_TARGET_TOKENS")

    @classmethod
    def from_env(cls) -> "Settings":
        """Загрузить настройки из .env и переменных окружения."""
        load_dotenv()

        ca_bundle_file = os.getenv("GIGACHAT_CA_BUNDLE_FILE")

        return cls(
            api_keys=json.loads(os.getenv("API_KEYS") or "{}"),
            adaptive_routing=os.getenv("ADAPTIVE_ROUTING", "true").lower() in {"1", "true", "yes"},
            reduction_context_tokens=_int_setting("REDUCTION_CONTEXT_TOKENS", 32768),
            max_pending_jobs=_int_setting("MAX_PENDING_JOBS", 32),
            max_job_attempts=_int_setting("MAX_JOB_ATTEMPTS", 1),
            app_mode=os.getenv("APP_MODE", "real").lower(),
            database_path=Path(os.getenv("DATABASE_PATH", "data/app.db")),
            upload_dir=Path(os.getenv("UPLOAD_DIR", "data/jobs")),
            max_upload_bytes=_int_setting("MAX_UPLOAD_BYTES", 100 * 1024 * 1024),
            final_repair_enabled=os.getenv("FINAL_REPAIR_ENABLED", "true").lower()
            in {"1", "true", "yes"},
            final_review_context_tokens=_int_setting("FINAL_REVIEW_CONTEXT_TOKENS", 32_768),
            max_document_tokens=_int_setting("MAX_DOCUMENT_TOKENS", 250_000),
            chunk_workers=_int_setting("CHUNK_WORKERS", 1),
            chunk_target_tokens=_int_setting("CHUNK_TARGET_TOKENS", 8_000),
            chunk_overlap_tokens=_int_setting("CHUNK_OVERLAP_TOKENS", 300),
            gigachat_credentials=os.getenv("GIGACHAT_CREDENTIALS"),
            gigachat_scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
            gigachat_model=os.getenv("GIGACHAT_MODEL", "GigaChat-3-Ultra"),
            gigachat_verify_ssl=os.getenv("GIGACHAT_VERIFY_SSL", "true").lower()
            in {"1", "true", "yes"},
            gigachat_ca_bundle_file=(
                Path(ca_bundle_file).expanduser() if ca_bundle_file else None
            ),
        )
