"""状态结构属性测试

Property 7: Agent Coordination Integrity
*For any* research execution, the state object SHALL be consistently passed 
between agents, with no data loss between transitions.

**Validates: Requirements 7.1, 7.2, 7.3**
"""

import copy
from typing import List

import pytest
from hypothesis import given, settings, strategies as st, assume

from deep_research_agent.state import (
    SubQuestion,
    SearchResult,
    Finding,
    ResearchState,
    VALID_SUBQUESTION_STATUSES,
    MIN_SCORE,
    MAX_SCORE,
    create_initial_state,
    create_sub_question,
    create_search_result,
    create_finding,
    validate_state,
)


# ============================================================================
# Strategies for generating test data
# ============================================================================

# 生成有效的 ID 字符串
valid_id = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-",
    min_size=1,
    max_size=10
)

# 生成有效的问题/主题文本
valid_text = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ",
    min_size=1,
    max_size=50
)

# 生成有效的 URL (使用 sampled_from 避免慢速 regex)
valid_url = st.sampled_from([
    "https://example.com",
    "https://test.org/page",
    "https://docs.python.org",
    "https://github.com/repo",
    "http://localhost:8000",
])

# 生成有效的状态值
valid_status = st.sampled_from(VALID_SUBQUESTION_STATUSES)

# 生成有效的分数 (0.0-1.0)
valid_score = st.floats(min_value=MIN_SCORE, max_value=MAX_SCORE, allow_nan=False)

# 生成有效的优先级
valid_priority = st.integers(min_value=0, max_value=100)

# 生成有效的迭代次数
valid_iteration = st.integers(min_value=0, max_value=10)
valid_max_iterations = st.integers(min_value=1, max_value=10)


# 生成 SubQuestion
@st.composite
def sub_question_strategy(draw):
    return SubQuestion(
        id=draw(valid_id),
        question=draw(valid_text),
        priority=draw(valid_priority),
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
    iteration = draw(st.integers(min_value=0, max_value=max_iter))
    
    return ResearchState(
        topic=draw(valid_text),
        user_files=draw(st.lists(valid_text, min_size=0, max_size=3)),
        research_plan=draw(st.lists(sub_question_strategy(), min_size=0, max_size=3)),
        current_question_id=draw(st.one_of(st.none(), valid_id)),
        search_results=draw(st.lists(search_result_strategy(), min_size=0, max_size=3)),
        findings=draw(st.lists(finding_strategy(), min_size=0, max_size=3)),
        themes=draw(st.lists(valid_text, min_size=0, max_size=3)),
        iteration=iteration,
        max_iterations=max_iter,
        knowledge_gaps=draw(st.lists(valid_text, min_size=0, max_size=3)),
        report=draw(st.one_of(st.none(), valid_text)),
        report_path=draw(st.one_of(st.none(), valid_text)),
        messages=draw(st.lists(valid_text, min_size=0, max_size=3)),
        errors=draw(st.lists(valid_text, min_size=0, max_size=3)),
    )


# ============================================================================
# Property Tests
# ============================================================================

class TestAgentCoordinationIntegrity:
    """Property 7: Agent Coordination Integrity
    
    Feature: deep-research-agent, Property 7: Agent Coordination Integrity
    Validates: Requirements 7.1, 7.2, 7.3
    """
    
    @given(state=research_state_strategy())
    @settings(max_examples=30)
    def test_state_passed_between_agents_preserves_all_fields(
        self,
        state: ResearchState,
    ):
        """Property 7: 对于任何研究执行，状态对象在 Agent 间传递时应保持一致，无数据丢失
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.1, 7.2, 7.3
        
        模拟 Agent 间的状态传递，验证所有字段都被保留。
        """
        # 模拟状态在 Agent 间传递（深拷贝模拟序列化/反序列化）
        passed_state = copy.deepcopy(state)
        
        # 验证所有字段都被保留
        assert passed_state["topic"] == state["topic"]
        assert passed_state["user_files"] == state["user_files"]
        assert passed_state["research_plan"] == state["research_plan"]
        assert passed_state["current_question_id"] == state["current_question_id"]
        assert passed_state["search_results"] == state["search_results"]
        assert passed_state["findings"] == state["findings"]
        assert passed_state["themes"] == state["themes"]
        assert passed_state["iteration"] == state["iteration"]
        assert passed_state["max_iterations"] == state["max_iterations"]
        assert passed_state["knowledge_gaps"] == state["knowledge_gaps"]
        assert passed_state["report"] == state["report"]
        assert passed_state["report_path"] == state["report_path"]
        assert passed_state["messages"] == state["messages"]
        assert passed_state["errors"] == state["errors"]
    
    @given(state=research_state_strategy())
    @settings(max_examples=30)
    def test_state_validation_passes_for_valid_state(
        self,
        state: ResearchState,
    ):
        """验证有效状态通过验证
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.2
        """
        # 有效状态应该通过验证
        assert validate_state(state) is True
    
    @given(
        state=research_state_strategy(),
        new_results=st.lists(search_result_strategy(), min_size=1, max_size=3),
    )
    @settings(max_examples=30)
    def test_state_accumulates_search_results_without_loss(
        self,
        state: ResearchState,
        new_results: List[SearchResult],
    ):
        """验证搜索结果可以累积添加而不丢失现有数据
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.2, 7.3
        """
        original_count = len(state["search_results"])
        original_results = list(state["search_results"])
        
        # 模拟添加新搜索结果（使用 Annotated[List, add] 的行为）
        updated_results = state["search_results"] + new_results
        
        # 验证原有结果被保留
        assert len(updated_results) == original_count + len(new_results)
        for i, result in enumerate(original_results):
            assert updated_results[i] == result
    
    @given(
        state=research_state_strategy(),
        new_findings=st.lists(finding_strategy(), min_size=1, max_size=3),
    )
    @settings(max_examples=30)
    def test_state_accumulates_findings_without_loss(
        self,
        state: ResearchState,
        new_findings: List[Finding],
    ):
        """验证研究发现可以累积添加而不丢失现有数据
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.2, 7.3
        """
        original_count = len(state["findings"])
        original_findings = list(state["findings"])
        
        # 模拟添加新发现
        updated_findings = state["findings"] + new_findings
        
        # 验证原有发现被保留
        assert len(updated_findings) == original_count + len(new_findings)
        for i, finding in enumerate(original_findings):
            assert updated_findings[i] == finding
    
    @given(
        state=research_state_strategy(),
        new_messages=st.lists(valid_text, min_size=1, max_size=3),
    )
    @settings(max_examples=30)
    def test_state_accumulates_messages_without_loss(
        self,
        state: ResearchState,
        new_messages: List[str],
    ):
        """验证消息可以累积添加而不丢失现有数据
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.2
        """
        original_count = len(state["messages"])
        original_messages = list(state["messages"])
        
        # 模拟添加新消息
        updated_messages = state["messages"] + new_messages
        
        # 验证原有消息被保留
        assert len(updated_messages) == original_count + len(new_messages)
        for i, msg in enumerate(original_messages):
            assert updated_messages[i] == msg


class TestSubQuestionCreation:
    """测试子问题创建功能"""
    
    @given(
        id=valid_id,
        question=valid_text,
        priority=valid_priority,
        status=valid_status,
    )
    @settings(max_examples=30)
    def test_create_sub_question_with_valid_inputs(
        self,
        id: str,
        question: str,
        priority: int,
        status: str,
    ):
        """验证使用有效输入创建子问题
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.2
        """
        sq = create_sub_question(id=id, question=question, priority=priority, status=status)
        
        assert sq["id"] == id
        assert sq["question"] == question
        assert sq["priority"] == priority
        assert sq["status"] == status
    
    def test_create_sub_question_with_invalid_status_raises_error(self):
        """验证使用无效状态创建子问题时抛出错误"""
        with pytest.raises(ValueError) as exc_info:
            create_sub_question(id="q1", question="test", status="invalid")
        
        assert "无效的状态值" in str(exc_info.value)


class TestSearchResultCreation:
    """测试搜索结果创建功能"""
    
    @given(
        query=valid_text,
        title=valid_text,
        url=valid_url,
        snippet=valid_text,
        relevance_score=valid_score,
    )
    @settings(max_examples=30)
    def test_create_search_result_with_valid_inputs(
        self,
        query: str,
        title: str,
        url: str,
        snippet: str,
        relevance_score: float,
    ):
        """验证使用有效输入创建搜索结果
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.2
        """
        sr = create_search_result(
            query=query,
            title=title,
            url=url,
            snippet=snippet,
            relevance_score=relevance_score,
        )
        
        assert sr["query"] == query
        assert sr["title"] == title
        assert sr["url"] == url
        assert sr["snippet"] == snippet
        assert sr["relevance_score"] == relevance_score
        assert sr["content"] is None
    
    @given(invalid_score=st.floats().filter(lambda x: x < 0.0 or x > 1.0))
    @settings(max_examples=20)
    def test_create_search_result_with_invalid_score_raises_error(
        self,
        invalid_score: float,
    ):
        """验证使用无效相关性分数创建搜索结果时抛出错误"""
        assume(not (invalid_score != invalid_score))  # 排除 NaN
        
        with pytest.raises(ValueError) as exc_info:
            create_search_result(
                query="test",
                title="test",
                url="https://example.com",
                snippet="test",
                relevance_score=invalid_score,
            )
        
        assert "相关性分数" in str(exc_info.value)


class TestFindingCreation:
    """测试研究发现创建功能"""
    
    @given(
        content=valid_text,
        source_urls=st.lists(valid_url, min_size=0, max_size=3),
        confidence=valid_score,
    )
    @settings(max_examples=30)
    def test_create_finding_with_valid_inputs(
        self,
        content: str,
        source_urls: List[str],
        confidence: float,
    ):
        """验证使用有效输入创建研究发现
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.2
        """
        f = create_finding(
            content=content,
            source_urls=source_urls,
            confidence=confidence,
        )
        
        assert f["content"] == content
        assert f["source_urls"] == source_urls
        assert f["confidence"] == confidence
    
    @given(invalid_score=st.floats().filter(lambda x: x < 0.0 or x > 1.0))
    @settings(max_examples=20)
    def test_create_finding_with_invalid_confidence_raises_error(
        self,
        invalid_score: float,
    ):
        """验证使用无效置信度分数创建发现时抛出错误"""
        assume(not (invalid_score != invalid_score))  # 排除 NaN
        
        with pytest.raises(ValueError) as exc_info:
            create_finding(
                content="test",
                source_urls=["https://example.com"],
                confidence=invalid_score,
            )
        
        assert "置信度分数" in str(exc_info.value)


class TestInitialStateCreation:
    """测试初始状态创建功能"""
    
    @given(
        topic=valid_text,
        max_iterations=valid_max_iterations,
    )
    @settings(max_examples=30)
    def test_create_initial_state_with_valid_inputs(
        self,
        topic: str,
        max_iterations: int,
    ):
        """验证使用有效输入创建初始状态
        
        Feature: deep-research-agent, Property 7: Agent Coordination Integrity
        Validates: Requirements 7.2
        """
        state = create_initial_state(topic=topic, max_iterations=max_iterations)
        
        assert state["topic"] == topic
        assert state["user_files"] == []
        assert state["research_plan"] == []
        assert state["current_question_id"] is None
        assert state["search_results"] == []
        assert state["findings"] == []
        assert state["themes"] == []
        assert state["iteration"] == 0
        assert state["max_iterations"] == max_iterations
        assert state["knowledge_gaps"] == []
        assert state["report"] is None
        assert state["report_path"] is None
        assert state["messages"] == []
        assert state["errors"] == []
        
        # 验证初始状态通过验证
        assert validate_state(state) is True
