"""
LangGraph wiring:

    router -> collect -> [config/l2/control-plane/identity/vuln] (parallel) -> synthesize -> review -> END

The five specialists fan out from `collect` and fan back into `synthesize`.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    SPECIALISTS,
    collect_node,
    make_specialist_node,
    review_node,
    router_node,
    synthesize_node,
)
from .schema import GraphState


def build_graph():
    g = StateGraph(GraphState)

    g.add_node("router", router_node)
    g.add_node("collect", collect_node)
    for domain in SPECIALISTS:
        g.add_node(_node_name(domain), make_specialist_node(domain))
    g.add_node("synthesize", synthesize_node)
    g.add_node("review", review_node)

    g.add_edge(START, "router")
    g.add_edge("router", "collect")

    # fan-out: collect -> each specialist
    for domain in SPECIALISTS:
        g.add_edge("collect", _node_name(domain))
    # fan-in: each specialist -> synthesize
    for domain in SPECIALISTS:
        g.add_edge(_node_name(domain), "synthesize")

    g.add_edge("synthesize", "review")
    g.add_edge("review", END)

    return g.compile()


def _node_name(domain: str) -> str:
    return f"specialist_{domain.replace('-', '_')}"


# Singleton compiled graph (compile once, reuse).
_COMPILED = None


def get_graph():
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = build_graph()
    return _COMPILED
