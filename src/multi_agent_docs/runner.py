from __future__ import annotations

import logging
from time import perf_counter

from .config import Settings
from .agents.analyzer.tools import locate_quotes
from .progress import stage, fragment
from .bibliography import appendix
from .source_audit import normalize, pdf_pages
from .graph import app, chunk_app, synthesis_app
from .ingestion.chunking import count_document_tokens, split_document
from .ingestion.loader import load_document
from .ingestion.metadata import get_document_metadata
from .llm.client import LLMClient, RetryingLLM, get_default_client
from .llm.mock_client import MockLLMClient
from .models import FactCheckResult, FinalReview, PipelineResult, TokenUsage
from .orchestration import WorkflowState, build_document_graph


logger = logging.getLogger(__name__)

# Один вход для обоих сценариев; существующие графы работают как подграфы.
document_app = build_document_graph(app, chunk_app, synthesis_app)


def run_document(
    file_path: str,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
) -> PipelineResult:
    """Загрузить файл, подготовить фрагменты и запустить управляющий граф."""
    started = perf_counter()
    settings = settings or Settings.from_env()
    if llm is None:
        llm = MockLLMClient() if settings.app_mode == "mock" else get_default_client()
    llm = RetryingLLM(llm)
    with stage("Prepare"):
        metadata = get_document_metadata(file_path)
        text = load_document(file_path)
        source_tokens = count_document_tokens(text, llm, settings.max_document_tokens)
        chunks = split_document(
            text,
            llm,
            settings.chunk_target_tokens,
            settings.chunk_overlap_tokens,
        )

    logger.info("Подготовка документа, фрагментов %d, %.3f с", len(chunks), perf_counter() - started)
    initial_state: WorkflowState = {
        "text": text,
        "metadata": metadata,
        "llm": llm,
        "chunks": [
            {
                "chunk_id": f"chunk_{index:04d}",
                "text": chunk_text,
                "token_count": chunk_tokens,
            }
            for index, (chunk_text, chunk_tokens) in enumerate(chunks, start=1)
        ],
        "chunk_index": 0,
        "chunk_results": [],
        "analysis": "",
        "summary": "",
        "fact_check": {},
        "final": "",
        "final_review": None,
        "token_usage": TokenUsage(),
    }
    # Это лимит шагов графа, а не глубина стека Python. Один проход цикла
    # обрабатывает хотя бы один фрагмент; запас покрывает подготовку и финальные узлы.
    result = document_app.invoke(
        initial_state,
        config={
            "recursion_limit": max(25, len(chunks) + 10),
            "configurable": {
                "adaptive_routing": settings.adaptive_routing,
                "chunk_workers": settings.chunk_workers,
                "reduction_budget": settings.reduction_context_tokens - 4096,
                "final_repair_enabled": settings.final_repair_enabled,
                "source_tokens": source_tokens,
                # Запас на инструкции, служебные поля и ответ модели.
                "review_budget": settings.final_review_context_tokens - 4096,
            },
        },
    )
    if settings.check_references and settings.app_mode == "real":
        usage = result["token_usage"]
        client = llm.client
        fragment(0, 0)
        with stage("References"):
            try:
                pdf = str(file_path).lower().endswith(".pdf")
                pages = pdf_pages(file_path) if pdf else {1: normalize(text)}
                note = appendix(pages, client, usage, pdf)
            except Exception:
                logger.warning("Сверка arXiv прервана")
                note = "## Сверка arXiv\n\nПроверка недоступна."
        result["final"] += "\n\n" + note

    review = result.get("final_review")
    output = PipelineResult(
        analysis=locate_quotes(result["analysis"], text),
        summary=result["summary"],
        fact_check=FactCheckResult.model_validate(result["fact_check"]),
        final=result["final"],
        token_usage=result["token_usage"],
        metadata=result["metadata"],
        final_review=FinalReview.model_validate(review) if review is not None else None,
    )
    logger.info(
        "Анализ завершён, качество %s, повторов %d, запуск правки %s, токенов %d, всего %.3f с",
        output.final_review.status if output.final_review else "not_evaluated", llm.retries,
        "Final Repair" in output.token_usage.by_agent, output.token_usage.total_tokens,
        perf_counter() - started,
    )
    return output


if __name__ == "__main__":
    output = run_document("data/raw/load.pdf")
    print(output.model_dump_json(indent=2))
