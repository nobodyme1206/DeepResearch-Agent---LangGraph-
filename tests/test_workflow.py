"""工作流测试

测试 LangGraph 工作流的构建和基本功能。
"""

import pytest
from unittest.mock import MagicMock, patch

from deep_research_agent.state import (
    ResearchState,
    SubQuestion,
    SearchResult,
    Finding,
    create_initial_state,
)
from deep_research_agent.workflow.supervisor import (
    SupervisorNode,
    create_supervisor_node,
)
from deep_research_agent.workflow.evaluator import (
    EvaluatorNode,
    create_evaluator_node,
)
from deep_research_agent.workflow.graph import (
    build_simple_graph,
    NODE_PLANNER,
    NODE_SEARCH,
    NODE_ANALYZE,
    NODE_EVALUATE,
    NODE_WRITE,
)


class TestSupervisorNode:
    """测试 Supervisor 路由节点"""
    
    def test_route_to_search_when_no_results(self):
        """没有搜索结果时应该路由到搜索"""
        state = create_initial_state(topic="测试主题")
        state["research_plan"] = [
            SubQuestion(id="q1", question="问题1", priority=5, status="pending")
        ]
        
        supervisor = create_supervisor_node(use_llm=False)
        route = supervisor.route(state)
        
        assert route == "search"
    
    def test_route_to_analyze_when_has_results_no_findings(self):
        """有搜索结果但没有发现时应该路由到分析"""
        state = create_initial_state(topic="测试主题")
        state["research_plan"] = [
            SubQuestion(id="q1", question="问题1", priority=5, status="searching")
        ]
        state["search_results"] = [
            SearchResult(
                query="测试",
                title="标题",
                url="https://example.com",
                snippet="摘要",
                content=None,
                relevance_score=0.8,
            )
        ]
        
        supervisor = create_supervisor_node(use_llm=False)
        route = supervisor.route(state)
        
        assert route == "analyze"
    
    def test_route_to_write_when_analysis_complete(self):
        """分析完成且没有知识空白时应该路由到写作"""
        state = create_initial_state(topic="测试主题")
        state["research_plan"] = [
            SubQuestion(id="q1", question="问题1", priority=5, status="analyzed")
        ]
        state["search_results"] = [
            SearchResult(
                query="测试",
                title="标题",
                url="https://example.com",
                snippet="摘要",
                content=None,
                relevance_score=0.8,
            )
        ]
        state["findings"] = [
            Finding(
                content="发现内容",
                source_urls=["https://example.com"],
                confidence=0.9,
            )
        ]
        state["knowledge_gaps"] = []  # 没有知识空白
        
        supervisor = create_supervisor_node(use_llm=False)
        route = supervisor.route(state)
        
        assert route == "write"
    
    def test_route_to_end_when_report_exists(self):
        """报告已生成时应该结束"""
        state = create_initial_state(topic="测试主题")
        state["report"] = "# 研究报告\n\n内容..."
        
        supervisor = create_supervisor_node(use_llm=False)
        route = supervisor.route(state)
        
        assert route == "end"
    
    def test_route_to_search_when_has_gaps(self):
        """有知识空白且未达到最大迭代时应该继续搜索"""
        state = create_initial_state(topic="测试主题", max_iterations=5)
        state["iteration"] = 2
        state["research_plan"] = [
            SubQuestion(id="q1", question="问题1", priority=5, status="analyzed")
        ]
        state["findings"] = [
            Finding(
                content="发现内容",
                source_urls=["https://example.com"],
                confidence=0.5,
            )
        ]
        state["knowledge_gaps"] = ["需要更多信息"]
        
        supervisor = create_supervisor_node(use_llm=False)
        route = supervisor.route(state)
        
        assert route == "search"
    
    def test_validate_previous_output_success(self):
        """验证有效状态应该通过"""
        state = create_initial_state(topic="测试主题")
        state["research_plan"] = []
        
        supervisor = create_supervisor_node(use_llm=False)
        result = supervisor._validate_previous_output(state)
        
        assert result is True
    
    def test_validate_previous_output_invalid_finding(self):
        """验证无效发现应该失败"""
        state = create_initial_state(topic="测试主题")
        state["findings"] = [
            {"content": "内容", "source_urls": [], "confidence": 1.5}  # 无效置信度
        ]
        
        supervisor = create_supervisor_node(use_llm=False)
        result = supervisor._validate_previous_output(state)
        
        assert result is False


class TestSimpleGraph:
    """测试简化的工作流图构建"""
    
    def test_build_simple_graph_creates_valid_graph(self):
        """测试简化图构建"""
        # 创建模拟节点函数
        def mock_planner(state):
            state["research_plan"] = [
                SubQuestion(id="q1", question="问题1", priority=5, status="pending")
            ]
            return state
        
        def mock_search(state):
            state["search_results"] = [
                SearchResult(
                    query="测试",
                    title="标题",
                    url="https://example.com",
                    snippet="摘要",
                    content=None,
                    relevance_score=0.8,
                )
            ]
            for q in state["research_plan"]:
                q["status"] = "searching"
            return state
        
        def mock_analyze(state):
            state["findings"] = [
                Finding(
                    content="发现",
                    source_urls=["https://example.com"],
                    confidence=0.9,
                )
            ]
            for q in state["research_plan"]:
                q["status"] = "analyzed"
            return state
        
        def mock_evaluate(state):
            state["iteration"] = state.get("iteration", 0) + 1
            state["knowledge_gaps"] = []  # 清空知识空白以结束迭代
            return state
        
        def mock_write(state):
            state["report"] = "# 报告\n\n内容"
            return state
        
        def mock_route(state):
            if state.get("report"):
                return "end"
            if state.get("findings") and not state.get("knowledge_gaps"):
                return "write"
            return "search"
        
        # 构建图
        graph = build_simple_graph(
            planner_fn=mock_planner,
            search_fn=mock_search,
            analyze_fn=mock_analyze,
            evaluate_fn=mock_evaluate,
            write_fn=mock_write,
            route_fn=mock_route,
        )
        
        # 验证图已创建
        assert graph is not None
    
    def test_simple_graph_execution(self):
        """测试简化图执行"""
        call_order = []
        
        def mock_planner(state):
            call_order.append("planner")
            state["research_plan"] = [
                SubQuestion(id="q1", question="问题1", priority=5, status="pending")
            ]
            return state
        
        def mock_search(state):
            call_order.append("search")
            state["search_results"] = [
                SearchResult(
                    query="测试",
                    title="标题",
                    url="https://example.com",
                    snippet="摘要",
                    content=None,
                    relevance_score=0.8,
                )
            ]
            return state
        
        def mock_analyze(state):
            call_order.append("analyze")
            state["findings"] = [
                Finding(
                    content="发现",
                    source_urls=["https://example.com"],
                    confidence=0.9,
                )
            ]
            return state
        
        def mock_evaluate(state):
            call_order.append("evaluate")
            state["iteration"] = state.get("iteration", 0) + 1
            state["knowledge_gaps"] = []
            return state
        
        def mock_write(state):
            call_order.append("write")
            state["report"] = "# 报告"
            return state
        
        def mock_route(state):
            if state.get("report"):
                return "end"
            if state.get("findings"):
                return "write"
            return "search"
        
        graph = build_simple_graph(
            planner_fn=mock_planner,
            search_fn=mock_search,
            analyze_fn=mock_analyze,
            evaluate_fn=mock_evaluate,
            write_fn=mock_write,
            route_fn=mock_route,
        )
        
        # 执行图
        initial_state = create_initial_state(topic="测试主题")
        final_state = graph.invoke(initial_state)
        
        # 验证执行顺序
        assert "planner" in call_order
        assert "search" in call_order
        assert "analyze" in call_order
        assert "evaluate" in call_order
        assert "write" in call_order
        
        # 验证最终状态
        assert final_state["report"] is not None


class TestNodeConstants:
    """测试节点常量"""
    
    def test_node_constants_defined(self):
        """验证节点常量已定义"""
        assert NODE_PLANNER == "planner"
        assert NODE_SEARCH == "search"
        assert NODE_ANALYZE == "analyze"
        assert NODE_EVALUATE == "evaluate"
        assert NODE_WRITE == "write"
