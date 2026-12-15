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
from .agents.final_evidence import select_sources
from .progress import stage
from .agents.final_verification import (
    PROVIDER_ERRORS,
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
    options = config["configurable"]
    try:
        if "review_budget" in options and options["source_tokens"] > source_budget(state, options):
            return empty_review(state["token_usage"])
    except PROVIDER_ERRORS:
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

def summarize_and_check(state, config):
    """Проверить общую сводку до Final, сохранив замечания всех частей."""
    generated = summary(state)
    state = {**state, **generated}
    opts = config["configurable"]
    usage = state["token_usage"]
    primary = state["fact_check"]
    flags = list(primary["doubtful_claims"])
    conflicts = list(primary["contradictions"])
    description = primary["verification_summary"]
    with stage("Summary Check"):
        budget = opts.get("review_budget", 0)
        source = state["text"]
        if budget > 0:
            budget -= state["llm"].count_tokens(state["summary"])
        if opts.get("source_tokens", budget + 1) > budget:
            parts, _ = select_sources(state["source_chunks"], state["summary"], budget)
            source = "\n\n".join(part["text"] for part in parts)
            description += (" Сводка проверена выборочно." if source else " Недостаточно контекста для проверки сводки.")
        if source:
            checked = fact_checker(dict(text=source, analysis="", summary=state["summary"],
                                        llm=state["llm"], token_usage=usage))
            usage = checked["token_usage"]
            review = checked["fact_check"]
            description += " Сводка: " + review["verification_summary"]
            flags.extend("Сводка: " + item for item in review["doubtful_claims"])
            conflicts.extend("Сводка: " + item for item in review["contradictions"])
    return {"summary": state["summary"], "fact_check": dict(primary, verification_summary=description,
                               doubtful_claims=flags, contradictions=conflicts),
            "token_usage": usage}


synthesis_app = _compile(
    [("summary", summarize_and_check), ("final", final_agent)],
    [("summary", "final")],
)
