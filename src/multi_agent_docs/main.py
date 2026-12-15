from typing import Literal
from contextlib import asynccontextmanager
import logging
from secrets import compare_digest
from pathlib import Path
import tempfile

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPBearer
from starlette.concurrency import run_in_threadpool

from .api_schemas import (
    AcceptedAnalysis,
    AnalysisResults,
    DocumentDetail,
    DocumentListItem,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    TokenUsageResponse,
)
from .bootstrap import create_analysis_service
from .errors import AppError, DocumentTooLargeError, QueueFullError, StorageError, UnsupportedFormatError
from .ingestion.metadata import detect_file_type
from .models import NeuroslopResult, TokenCount
from .reports import MIME, export_report

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Создать сервис на старте и корректно остановить его при завершении."""
    service = create_analysis_service()
    service.initialize()
    app.state.analysis_service = service
    try:
        yield
    finally:
        service.shutdown()


app = FastAPI(
    title="Multi-Agent Document Analysis",
    description="Асинхронный API анализа PDF, TXT, DOCX, HTML, Markdown и CSV документов",
    version="0.2.0",
    lifespan=lifespan,
)


def _service(request: Request):
    """Получить бизнес-сервис из состояния FastAPI."""
    return request.app.state.analysis_service


@app.middleware("http")
async def document_access(request: Request, call_next):
    """Проверить ключ до разбора multipart и не передавать его в граф."""
    if request.url.path in {"/", "/health", "/docs", "/openapi.json", "/redoc"}:
        return await call_next(request)
    keys = _service(request).settings.api_keys
    if keys:
        supplied = request.headers.get("authorization", "").encode()
        owner = next((name for name, key in keys.items()
                      if compare_digest(supplied, f"Bearer {key}".encode())), None)
        if owner is None:
            return JSONResponse({"detail": {"code": "unauthorized", "message": "Нужен ключ доступа"}},
                                status_code=401, headers={"WWW-Authenticate": "Bearer"})
    else:
        if request.headers.get("authorization"):
            return JSONResponse({"detail": {"code": "keys_disabled", "message": "На сервере ключи отключены"}},
                                status_code=403)
        if not request.client or request.client.host not in {"127.0.0.1", "::1", "testclient"}:
            return JSONResponse({"detail": {"code": "local_only", "message": "Доступен только локальный режим"}},
                                status_code=403)
        owner = ""
    request.state.owner = owner
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def _error(error: AppError, status_code: int) -> HTTPException:
    """Преобразовать прикладную ошибку в безопасную HTTP-ошибку."""
    return HTTPException(
        status_code=status_code,
        detail={"code": error.code, "message": error.public_message},
    )


def _list_item(record) -> DocumentListItem:
    """Преобразовать запись БД в облегчённый элемент истории."""
    return DocumentListItem(
        id=record.id,
        filename=record.filename,
        created_at=record.created_at,
        updated_at=record.updated_at,
        status=record.status,
        neuroslop_probability=record.neuroslop,
        token_usage=TokenCount(
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            total_tokens=record.total_tokens,
        ),
        error_code=record.error_code,
        error_message=record.error_message,
    )


def _detail(record) -> DocumentDetail:
    """Преобразовать запись БД в полный публичный ответ API."""
    stored = record.result or {}
    fact_check = stored.get("fact_check")
    results = None
    neuroslop = None
    by_agent = stored.get("token_usage_by_agent", {})
    if record.status == "completed" and fact_check:
        results = AnalysisResults(
            analysis=stored["analysis"],
            summary=stored["summary"],
            fact_check=fact_check,
            final=stored["final"],
            final_review=stored.get("final_review"),
        )
        neuroslop = NeuroslopResult.model_validate(fact_check["neuroslop"])
    return DocumentDetail(
        progress=stored.get("progress", []),
        id=record.id,
        filename=record.filename,
        created_at=record.created_at,
        updated_at=record.updated_at,
        status=record.status,
        neuroslop=neuroslop,
        metadata=stored.get("metadata"),
        results=results,
        token_usage=TokenUsageResponse(
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            total_tokens=record.total_tokens,
            by_agent=by_agent,
        ),
        error_code=record.error_code,
        error_message=record.error_message,
    )


@app.get("/", include_in_schema=False)
def root():
    """Вернуть краткую информацию о backend и ссылку на Swagger."""
    return {"message": "Multi-Agent Document Analysis API", "docs": "/docs"}


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
    tags=["system"],
)
def health(request: Request):
    """Проверить доступность базы и фонового worker."""
    if not _service(request).is_healthy():
        return JSONResponse(status_code=503, content={"status": "unavailable"})
    return HealthResponse(status="ok")


# Middleware проверяет доступ до чтения тела. Зависимость описывает Bearer в Swagger.
document_auth = [Depends(HTTPBearer(auto_error=False))]


@app.post(
    "/analyze",
    dependencies=document_auth,
    response_model=AcceptedAnalysis,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    tags=["analysis"],
)
async def analyze_document(
    request: Request,
    check_references: bool = Query(False, description="Сверить до 20 ID с arXiv в режиме real"),
    file: UploadFile = File(..., description="PDF, TXT, DOCX, HTML (.html/.htm), Markdown (.md/.markdown) или CSV"),
):
    """Принять документ, ограничить загрузку и поставить анализ в очередь."""
    service = _service(request)
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail={"code": "missing_filename", "message": "Файл не имеет имени"})
    try:
        file_type = detect_file_type(filename)
    except UnsupportedFormatError as error:
        raise _error(error, 415) from error
    allowed_types = {
        "pdf": {"application/pdf", "application/octet-stream"},
        "txt": {"text/plain", "application/octet-stream"},
        "docx": {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/zip", "application/octet-stream",
        },
        "html": {"text/html", "application/xhtml+xml", "text/plain", "application/octet-stream"},
        "md": {"text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"},
        "csv": {
            "text/csv", "application/csv", "text/plain",
            "application/vnd.ms-excel", "application/octet-stream",
        },
    }
    content_type = (file.content_type or "").partition(";")[0].strip().lower()
    if content_type and content_type not in allowed_types[file_type]:
        raise _error(UnsupportedFormatError("Тип содержимого не соответствует расширению файла"), 415)

    service.settings.upload_dir.mkdir(parents=True, exist_ok=True)
    temp_path = None
    size = 0
    try:
        with tempfile.NamedTemporaryFile(
            dir=service.settings.upload_dir,
            prefix="analysis-arxiv-" if check_references else "analysis-local-",
            suffix=f".{file_type}",
            delete=False,
        ) as target:
            temp_path = Path(target.name)
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > service.settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail={"code": "upload_too_large", "message": f"Файл превышает лимит {service.settings.max_upload_bytes} байт"},
                    )
                target.write(chunk)
        if size == 0:
            raise HTTPException(
                status_code=400,
                detail={"code": "empty_document", "message": "Загружен пустой файл"},
            )
        record = await run_in_threadpool(service.submit, temp_path, filename, request.state.owner)
        temp_path = None
        return AcceptedAnalysis(
            id=record.id,
            filename=record.filename,
            created_at=record.created_at,
            status=record.status,
        )
    except HTTPException:
        raise
    except UnsupportedFormatError as error:
        raise _error(error, 415) from error
    except QueueFullError as error:
        raise _error(error, 429) from error
    except AppError as error:
        if isinstance(error, DocumentTooLargeError):
            status_code = 413
        else:
            status_code = 500 if isinstance(error, StorageError) else 400
        raise _error(error, status_code) from error
    except Exception as error:
        logger.exception("Unexpected upload error")
        raise HTTPException(
            status_code=500,
            detail={"code": "internal_error", "message": "Внутренняя ошибка backend"},
        ) from error
    finally:
        await file.close()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@app.get("/documents", dependencies=document_auth, response_model=DocumentListResponse, tags=["documents"])
def list_documents(
    request: Request,
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """Вернуть отсортированную страницу истории анализов."""
    try:
        records, total = _service(request).list_documents(limit, offset, request.state.owner)
        return DocumentListResponse(
            items=[_list_item(record) for record in records],
            total=total,
            limit=limit,
            offset=offset,
        )
    except AppError as error:
        raise _error(error, 500) from error


@app.get(
    "/documents/{document_id}",
    dependencies=document_auth,
    response_model=DocumentDetail,
    responses={404: {"model": ErrorResponse}},
    tags=["documents"],
)
def get_document(document_id: int, request: Request):
    """Вернуть состояние и результат конкретного анализа."""
    try:
        record = _service(request).get_document(document_id, request.state.owner)
    except AppError as error:
        raise _error(error, 500) from error
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "not_found", "message": "Анализ не найден"},
        )
    return _detail(record)


@app.get("/documents/{document_id}/export/{fmt}", dependencies=document_auth, tags=["documents"])
def download_report(document_id: int, fmt: Literal["pdf", "docx"], request: Request):
    """Сформировать отчёт в памяти после проверки владельца."""
    record = get_document(document_id, request)
    if not record.results:
        raise HTTPException(409, detail={"code": "not_ready", "message": "Отчёт ещё не готов"})
    return Response(export_report(record, fmt), media_type=MIME[fmt],
                    headers={"Content-Disposition": f'attachment; filename="analysis-{document_id}.{fmt}"'})
