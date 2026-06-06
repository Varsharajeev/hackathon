from typing import Callable, Dict, Any, Optional

try:
    from langgraph import Graph, Node
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False


class LangGraphWorkflow:
    def __init__(
        self,
        router_fn: Callable[[str], str],
        general_fn: Callable[[str], Any],
        web_fn: Callable[[str], Any],
        rag_fn: Callable[[str], Any],
    ) -> None:
        self.router_fn = router_fn
        self.node_map = {
            "general": general_fn,
            "web": web_fn,
            "rag": rag_fn,
        }
        self.graph = self._init_graph() if LANGGRAPH_AVAILABLE else None

    def _init_graph(self) -> Optional[Any]:
        try:
            graph = Graph(name="intelligent_multimode_agent")
            graph.add_node(Node("router", func=self.router_fn))
            graph.add_node(Node("general", func=self.node_map["general"]))
            graph.add_node(Node("web", func=self.node_map["web"]))
            graph.add_node(Node("rag", func=self.node_map["rag"]))
            graph.add_edge("router", "general", condition=lambda route: route == "general")
            graph.add_edge("router", "web", condition=lambda route: route == "web")
            graph.add_edge("router", "rag", condition=lambda route: route == "rag")
            return graph
        except Exception:
            return None

    def run(self, query: str) -> Any:
        route = self.router_fn(query)
        selected_node = self.node_map.get(route, self.node_map["general"])
        return selected_node(query)


def build_workflow(
    router_fn: Callable[[str], str],
    general_fn: Callable[[str], Any],
    web_fn: Callable[[str], Any],
    rag_fn: Callable[[str], Any],
) -> LangGraphWorkflow:
    return LangGraphWorkflow(router_fn, general_fn, web_fn, rag_fn)


def execute_workflow(workflow: LangGraphWorkflow, query: str) -> Any:
    return workflow.run(query)
