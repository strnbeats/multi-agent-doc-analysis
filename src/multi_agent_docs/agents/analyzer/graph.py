from langgraph.graph import END, START, StateGraph

from .agent import execute_tool, extract, format_output, refine, validate
from .state import AnalyzerState


def next_step(state):
    """Ограничить самокоррекцию одной попыткой на фрагмент."""
    return "refine" if state["errors"] and not state.get("refined") else "format"


def build_graph():
    """Скомпилировать приватный граф один раз без общей памяти между вызовами."""
    graph = StateGraph(AnalyzerState)
    for name, node in (("extract", extract), ("tool", execute_tool), ("refine", refine),
                       ("validate", validate), ("format", format_output)):
        graph.add_node(name, node)
    graph.add_edge(START, "extract")
    graph.add_conditional_edges("extract", lambda s: "tool" if s.get("messages") else "validate",
                                ["tool", "validate"])
    graph.add_edge("tool", "refine")
    graph.add_edge("refine", "validate")
    graph.add_conditional_edges("validate", next_step, ["refine", "format"])
    graph.add_edge("format", END)
    return graph.compile()


analyzer_graph = build_graph()
