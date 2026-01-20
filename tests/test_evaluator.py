"""Evaluator 节点属性测试

Property 8: Iteration Bound
*For any* research execution, the iteration count SHALL never exceed 
the configured maximum (default: 5).

**Validates: Requirements 8.2**
"""

import pytest
from hypothesis import given, settings, strategies as st, assume

from deep_research_agent.state import (
    ResearchState,
    SubQuestion,
    SearchResult,
    Finding,
    create_initial_state,
)
from deep_research_agent.workflow.evaluator import (
    EvaluatorNode,
    create_evaluator_node,
    DEFAULT_MAX_ITERATIONS,
    COMPLETENESS_THRESHOLD,
)


# ============================================================================
# Strategies for generating test data
# ============================================================================

# 生成有效的文本
valid_text = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ",
    min_size=1,
    max_size=50
)

# 生成有效的 URL
valid_url = st.sampled_from([
    "https://example.com",
    "https://test.org/page",
    "https://docs.python.org",
    "https://github.com/repo",
])

# 生成有效的状态值
valid_status = st.sampled_from(("pending", "searching", "analyzed", "complete"))

# 生成有效的分数 (0.0-1.0)
valid_score = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)

# 生成有效的迭代次数
valid_iteration = st.integers(min_value=0, max_value=20)
valid_max_iterations = st.integers(min_value=1, max_value=10)


# 生成 SubQuestion
@st.composite
def sub_question_strategy(draw):
    return SubQuestion(
        id=draw(st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8)),
        question=draw(valid_text),
        priority=draw(st.integers(min_value=0, max_value=10)),
        status=draw(valid_status),
    )


# 生成 SearchResult
@st.composite
def search_result_strategy(draw):
    return SearchResult(
        query=draw(valid_text),
        title=draw(valid_text),
        url=draw(valid_url),
        snippet=draw(valid_text),
        content=draw(st.one_of(st.none(), valid_text)),
        relevance_score=draw(valid_score),
    )


# 生成 Finding
@st.composite
def finding_strategy(draw):
    return Finding(
        content=draw(valid_text),
        source_urls=draw(st.lists(valid_url, min_size=0, max_size=3)),
        confidence=draw(valid_score),
    )


# 生成完整的 ResearchState
@st.composite
def research_state_strategy(draw):
    max_iter = draw(valid_max_iterations)
    # 允许 iteration 超过 max_iterations 来测试边界条件
    iteration = draw(st.integers(min_value=0, max_value=max_iter + 5))
    
    return ResearchState(
        topic=draw(valid_text),
        user_files=draw(st.lists(valid_text, min_size=0, max_size=2)),
        research_plan=draw(st.lists(sub_question_strategy(), min_size=0, max_size=3)),
        current_question_id=draw(st.one_of(st.none(), st.text(min_size=1, max_size=8))),
        search_results=draw(st.lists(search_result_strategy(), min_size=0, max_size=3)),
        findings=draw(st.lists(finding_strategy(), min_size=0, max_size=3)),
        themes=draw(st.lists(valid_text, min_size=0, max_size=3)),
        iteration=iteration,
        max_iterations=max_iter,
        knowledge_gaps=draw(st.lists(valid_text, min_size=0, max_size=3)),
        report=draw(st.one_of(st.none(), valid_text)),
        report_path=draw(st.one_of(st.none(), valid_text)),
        messages=draw(st.lists(valid_text, min_size=0, max_size=2)),
        errors=draw(st.lists(valid_text, min_size=0, max_size=2)),
    )


# ============================================================================
# Property Tests
# ============================================================================

class TestIterationBound:
    """Property 8: Iteration Bound
    
    Feature: deep-research-agent, Property 8: Iteration Bound
    Validates: Requirements 8.2
    """
    
    @given(
        max_iterations=valid_max_iterations,
        initial_iteration=st.integers(min_value=0, max_value=20),
    )
    @settings(max_examples=100)
    def test_iteration_never_exceeds_maximum(
        self,
        max_iterations: int,
        initial_iteration: int,
    ):
        """Property 8: 对于任何研究执行，迭代次数永远不会超过配置的最大值
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.2
        
        无论初始迭代次数是多少，evaluate 后的迭代次数都不应超过 max_iterations。
        """
        # 创建初始状态
        state = create_initial_state(
            topic="测试主题",
            max_iterations=max_iterations,
        )
        state["iteration"] = initial_iteration
        
        # 创建 Evaluator
        evaluator = create_evaluator_node(use_llm=False)
        
        # 执行评估
        updated_state = evaluator.evaluate(state)
        
        # Property 8: 迭代次数永远不超过最大值
        assert updated_state["iteration"] <= max_iterations, (
            f"迭代次数 {updated_state['iteration']} 超过了最大值 {max_iterations}"
        )
    
    @given(state=research_state_strategy())
    @settings(max_examples=100)
    def test_iteration_bound_check_returns_correct_result(
        self,
        state: ResearchState,
    ):
        """验证 check_iteration_bound 方法正确检查迭代边界
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.2
        """
        evaluator = create_evaluator_node(use_llm=False)
        
        result = evaluator.check_iteration_bound(state)
        expected = state["iteration"] <= state["max_iterations"]
        
        assert result == expected, (
            f"check_iteration_bound 返回 {result}，"
            f"但 iteration={state['iteration']}, max={state['max_iterations']}"
        )
    
    @given(
        max_iterations=valid_max_iterations,
        num_evaluations=st.integers(min_value=1, max_value=15),
    )
    @settings(max_examples=100)
    def test_multiple_evaluations_respect_bound(
        self,
        max_iterations: int,
        num_evaluations: int,
    ):
        """验证多次评估后迭代次数仍然不超过最大值
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.2
        
        模拟多次迭代评估，确保迭代次数始终在边界内。
        """
        # 创建初始状态
        state = create_initial_state(
            topic="测试主题",
            max_iterations=max_iterations,
        )
        # 添加一些知识空白以触发继续迭代
        state["knowledge_gaps"] = ["gap1", "gap2"]
        state["findings"] = [
            Finding(content="发现1", source_urls=["https://example.com"], confidence=0.3)
        ]
        
        evaluator = create_evaluator_node(use_llm=False)
        
        # 执行多次评估
        for i in range(num_evaluations):
            state = evaluator.evaluate(state)
            
            # Property 8: 每次评估后，迭代次数都不应超过最大值
            assert state["iteration"] <= max_iterations, (
                f"第 {i+1} 次评估后，迭代次数 {state['iteration']} "
                f"超过了最大值 {max_iterations}"
            )
    
    @given(max_iterations=valid_max_iterations)
    @settings(max_examples=100)
    def test_iteration_increments_until_max(
        self,
        max_iterations: int,
    ):
        """验证迭代次数正确递增直到达到最大值
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.2
        """
        state = create_initial_state(
            topic="测试主题",
            max_iterations=max_iterations,
        )
        
        evaluator = create_evaluator_node(use_llm=False)
        
        # 执行 max_iterations + 5 次评估
        for i in range(max_iterations + 5):
            prev_iteration = state["iteration"]
            state = evaluator.evaluate(state)
            
            # 如果之前未达到最大值，应该递增
            if prev_iteration < max_iterations:
                assert state["iteration"] == prev_iteration + 1, (
                    f"迭代次数应该从 {prev_iteration} 递增到 {prev_iteration + 1}，"
                    f"但实际是 {state['iteration']}"
                )
            else:
                # 达到最大值后，应该保持在最大值
                assert state["iteration"] == max_iterations, (
                    f"达到最大值后，迭代次数应该保持在 {max_iterations}，"
                    f"但实际是 {state['iteration']}"
                )


class TestEvaluatorCompleteness:
    """测试 Evaluator 完整性评估功能"""
    
    @given(state=research_state_strategy())
    @settings(max_examples=50)
    def test_completeness_score_in_valid_range(
        self,
        state: ResearchState,
    ):
        """验证完整性分数在有效范围内 (0.0-1.0)
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.1
        """
        evaluator = create_evaluator_node(use_llm=False)
        
        score = evaluator._calculate_completeness(state)
        
        assert 0.0 <= score <= 1.0, (
            f"完整性分数 {score} 超出有效范围 [0.0, 1.0]"
        )
    
    @given(state=research_state_strategy())
    @settings(max_examples=50)
    def test_evaluation_summary_contains_required_fields(
        self,
        state: ResearchState,
    ):
        """验证评估摘要包含所有必需字段
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.1
        """
        evaluator = create_evaluator_node(use_llm=False)
        
        summary = evaluator.get_evaluation_summary(state)
        
        required_fields = [
            "completeness_score",
            "iteration",
            "max_iterations",
            "within_bound",
            "questions_total",
            "questions_pending",
            "questions_analyzed",
            "findings_count",
            "themes_count",
            "knowledge_gaps_count",
        ]
        
        for field in required_fields:
            assert field in summary, f"评估摘要缺少字段: {field}"
    
    @given(state=research_state_strategy())
    @settings(max_examples=50)
    def test_evaluation_preserves_existing_data(
        self,
        state: ResearchState,
    ):
        """验证评估不会丢失现有数据
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.1, 8.3
        """
        evaluator = create_evaluator_node(use_llm=False)
        
        # 保存原始数据
        original_topic = state["topic"]
        original_findings = list(state["findings"])
        original_search_results = list(state["search_results"])
        original_themes = list(state["themes"])
        
        # 执行评估
        updated_state = evaluator.evaluate(state)
        
        # 验证原始数据被保留
        assert updated_state["topic"] == original_topic
        assert updated_state["findings"] == original_findings
        assert updated_state["search_results"] == original_search_results
        assert updated_state["themes"] == original_themes


class TestEvaluatorIterationControl:
    """测试 Evaluator 迭代控制功能"""
    
    def test_stops_iteration_when_max_reached(self):
        """验证达到最大迭代次数时停止迭代
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.2
        """
        state = create_initial_state(topic="测试", max_iterations=3)
        state["iteration"] = 3  # 已达到最大值
        state["knowledge_gaps"] = ["gap1"]  # 有知识空白
        
        evaluator = create_evaluator_node(use_llm=False)
        
        should_continue = evaluator._should_continue_iteration(
            state,
            completeness_score=0.5,
            current_iteration=3,
            max_iterations=3,
        )
        
        assert should_continue is False, "达到最大迭代次数时应该停止迭代"
    
    def test_stops_iteration_when_completeness_high(self):
        """验证完整性分数足够高时停止迭代
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.1
        """
        state = create_initial_state(topic="测试", max_iterations=5)
        state["iteration"] = 2
        state["knowledge_gaps"] = ["gap1"]
        
        evaluator = create_evaluator_node(
            use_llm=False,
            completeness_threshold=0.7,
        )
        
        should_continue = evaluator._should_continue_iteration(
            state,
            completeness_score=0.8,  # 高于阈值
            current_iteration=2,
            max_iterations=5,
        )
        
        assert should_continue is False, "完整性分数足够高时应该停止迭代"
    
    def test_continues_iteration_when_gaps_exist(self):
        """验证存在知识空白且未达到最大迭代次数时继续迭代
        
        Feature: deep-research-agent, Property 8: Iteration Bound
        Validates: Requirements 8.1
        """
        state = create_initial_state(topic="测试", max_iterations=5)
        state["iteration"] = 2
        state["knowledge_gaps"] = ["gap1", "gap2"]
        
        evaluator = create_evaluator_node(
            use_llm=False,
            completeness_threshold=0.7,
        )
        
        should_continue = evaluator._should_continue_iteration(
            state,
            completeness_score=0.5,  # 低于阈值
            current_iteration=2,
            max_iterations=5,
        )
        
        assert should_continue is True, "存在知识空白且未达到最大迭代次数时应该继续迭代"
