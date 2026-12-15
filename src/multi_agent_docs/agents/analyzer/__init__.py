from ...agent_contracts import AnalyzerInput, AnalyzerOutput, agent_node
from .graph import analyzer_graph


@agent_node("analyzer")
def analyzer(state: AnalyzerInput) -> AnalyzerOutput:
    """Передать наружу только патч Analyzer v1."""
    result = analyzer_graph.invoke(state)
    return {"analysis": result["analysis"], "token_usage": result["token_usage"]}
