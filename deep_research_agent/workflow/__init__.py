"""工作流模块 - 包含 LangGraph 状态图和路由逻辑

提供 DeepResearch Agent 的工作流组件：
- SupervisorNode: 路由协调节点
- EvaluatorNode: 研究完整性评估节点
- ResearchWorkflow: 完整的研究工作流
"""

from deep_research_agent.workflow.supervisor import (
    SupervisorNode,
    create_supervisor_node,
    RouteTarget,
)
from deep_research_agent.workflow.evaluator import (
    EvaluatorNode,
    create_evaluator_node,
    DEFAULT_MAX_ITERATIONS,
    COMPLETENESS_THRESHOLD,
)
from deep_research_agent.workflow.graph import (
    ResearchWorkflow,
    create_research_workflow,
    build_simple_graph,
    NODE_PLANNER,
    NODE_SEARCH,
    NODE_ANALYZE,
    NODE_EVALUATE,
    NODE_WRITE,
    NODE_SUPERVISOR,
)

__all__ = [
    # Supervisor
    "SupervisorNode",
    "create_supervisor_node",
    "RouteTarget",
    # Evaluator
    "EvaluatorNode",
    "create_evaluator_node",
    "DEFAULT_MAX_ITERATIONS",
    "COMPLETENESS_THRESHOLD",
    # Graph
    "ResearchWorkflow",
    "create_research_workflow",
    "build_simple_graph",
    "NODE_PLANNER",
    "NODE_SEARCH",
    "NODE_ANALYZE",
    "NODE_EVALUATE",
    "NODE_WRITE",
    "NODE_SUPERVISOR",
]
