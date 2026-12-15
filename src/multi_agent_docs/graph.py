from langgraph.graph import END, START, StateGraph

from .agent_contracts import AgentState as State
from .agent_contracts import (
    SourceInput,
    SourceOutput,
    agent_node,
)
from .agents.analyzer import analyzer
from .agents.fact_checker import fact_checker
from .agents.final import final_agent
from .agents.final_verification import (
    empty_review,
    mark_needs_review,
    mark_no_flags,
    route_review,
    source_budget,
    verify_final,
    verify_report,
)
from .agents.summary import summary
from .errors import PipelineError
from .llm.client import RetryingLLM, TransientLLMError
from .models import TokenUsage

__all__ = [
    "State",
    "app",
    "chunk_app",
    "mark_needs_review",
    "mark_no_flags",
    "prepare_sources",
    "route_review",
    "source_budget",
    "synthesis_app",
    "verify_final",
]


@agent_node("prepare_sources")
def prepare_sources(state: SourceInput) -> SourceOutput:
    """Положить весь входной текст в один элемент source_chunks.

    Этот узел не разбивает текст: разбиение выполняет ingestion.chunking.
    chunk_0001 — локальный идентификатор контейнера, без страниц, смещений,
    ссылок на исходный файл или проверяемых цитат.
    """
    text = state["text"]

    if not text.strip():
        raise PipelineError("Документ не содержит текста")

    return {
        "source_chunks": [
            {
                "chunk_id": "chunk_0001",
                "text": text
            }
        ]
    }


def _verify_short(state, config):
    llm = state["llm"]
    if not isinstance(llm, RetryingLLM):
        return _verify_with_budget(state, config)

    # Сохранить отчёт и стоимость полученных ответов при исчерпании повторов.
    received = TokenUsage()
    llm.received = received
    try:
        return _verify_with_budget(state, config)
    except TransientLLMError:
        usage = state["token_usage"].model_copy(deep=True)
        usage.add("Final Verification", received)
        return empty_review(usage)
    finally:
        llm.received = None


def _verify_with_budget(state, config):
    options = config["configurable"]
    if "review_budget" in options:
        size = options["source_tokens"]
        if size >= options["review_budget"] or size > source_budget(state, options):
            return empty_review(state["token_usage"])
    return verify_report(state)


def _compile(nodes, edges):
    """Собрать линейный LangGraph из узлов и переходов."""
    graph = StateGraph(State)
    for name, function in nodes:
        graph.add_node(name, function)
    graph.add_edge(START, nodes[0][0])
    for source, target in edges:
        graph.add_edge(source, target)
    graph.add_edge(nodes[-1][0], END)
    return graph.compile()


builder = StateGraph(State)

builder.add_node("prepare_sources", prepare_sources)
builder.add_node("analyzer", analyzer)
builder.add_node("summary", summary)
builder.add_node("fact_checker", fact_checker)
builder.add_node("final", final_agent)
builder.add_node("verify_final", _verify_short)
builder.add_node("mark_no_flags", mark_no_flags)
builder.add_node("mark_needs_review", mark_needs_review)

builder.add_edge(START, "prepare_sources")
builder.add_edge("prepare_sources", "analyzer")
builder.add_edge("analyzer", "summary")
builder.add_edge("summary", "fact_checker")
builder.add_edge("fact_checker", "final")
builder.add_edge("final", "verify_final")
builder.add_conditional_edges(
    "verify_final",
    route_review,
    {
        "no_flags": "mark_no_flags",
        "needs_review": "mark_needs_review",
    }
)
builder.add_edge("mark_no_flags", END)
builder.add_edge("mark_needs_review", END)

app = builder.compile()

chunk_app = _compile(
    [("analyzer", analyzer), ("fact_checker", fact_checker)],
    [("analyzer", "fact_checker")],
)

synthesis_app = _compile(
    [("summary", summary), ("final", final_agent)],
    [("summary", "final")],
)
