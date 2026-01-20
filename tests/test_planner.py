"""研究计划属性测试

Property 1: Research Plan Structure
*For any* valid research topic, the generated research plan SHALL contain 
between 3-7 sub-questions, each with a unique ID, priority score, and 
initial status of "pending".

**Validates: Requirements 1.1, 1.2, 1.3**
"""

import json
from typing import List
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings, strategies as st, assume

from deep_research_agent.state import (
    ResearchState,
    SubQuestion,
    create_initial_state,
    VALID_SUBQUESTION_STATUSES,
)
from deep_research_agent.agents.planner import (
    PlannerNode,
    MIN_SUB_QUESTIONS,
    MAX_SUB_QUESTIONS,
)


# ============================================================================
# Strategies for generating test data
# ============================================================================

# 生成有效的研究主题
valid_topic = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 中文研究主题",
    min_size=10,
    max_size=100,
).filter(lambda x: len(x.strip()) >= 5)

# 生成有效的子问题数量
valid_question_count = st.integers(min_value=MIN_SUB_QUESTIONS, max_value=MAX_SUB_QUESTIONS)

# 生成有效的优先级
valid_priority = st.integers(min_value=1, max_value=10)


# 生成模拟的 LLM 响应
@st.composite
def mock_llm_response_strategy(draw, min_q=MIN_SUB_QUESTIONS, max_q=MAX_SUB_QUESTIONS):
    """生成模拟的 LLM 响应 JSON"""
    num_questions = draw(st.integers(min_value=min_q, max_value=max_q))
    questions = []
    
    for i in range(num_questions):
        question_text = draw(st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz ",
            min_size=10,
            max_size=50,
        ).filter(lambda x: len(x.strip()) >= 5))
        
        priority = draw(valid_priority)
        questions.append({
            "question": question_text,
            "priority": priority,
        })
    
    return json.dumps({"sub_questions": questions})


# ============================================================================
# Property Tests
# ============================================================================

class TestResearchPlanStructure:
    """Property 1: Research Plan Structure
    
    Feature: deep-research-agent, Property 1: Research Plan Structure
    Validates: Requirements 1.1, 1.2, 1.3
    """
    
    @given(
        topic=valid_topic,
        mock_response=mock_llm_response_strategy(),
    )
    @settings(max_examples=100)
    def test_research_plan_contains_valid_sub_questions(
        self,
        topic: str,
        mock_response: str,
    ):
        """Property 1: 对于任何有效研究主题，生成的研究计划应包含 3-7 个子问题，
        每个子问题都有唯一 ID、优先级分数和初始状态 "pending"
        
        Feature: deep-research-agent, Property 1: Research Plan Structure
        Validates: Requirements 1.1, 1.2, 1.3
        """
        # 创建模拟的 OpenAI 客户端响应
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_response
        
        with patch('deep_research_agent.agents.planner.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            # 创建 Planner 节点
            planner = PlannerNode(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            # 创建初始状态
            state = create_initial_state(topic=topic)
            
            # 执行计划生成
            result_state = planner.plan(state)
            
            # 验证研究计划结构
            research_plan = result_state["research_plan"]
            
            # 1. 验证子问题数量在 3-7 之间
            assert MIN_SUB_QUESTIONS <= len(research_plan) <= MAX_SUB_QUESTIONS, \
                f"子问题数量 {len(research_plan)} 不在 {MIN_SUB_QUESTIONS}-{MAX_SUB_QUESTIONS} 范围内"
            
            # 2. 验证每个子问题的结构
            seen_ids = set()
            for sq in research_plan:
                # 验证有唯一 ID
                assert "id" in sq and sq["id"], "子问题缺少 ID"
                assert sq["id"] not in seen_ids, f"子问题 ID 重复: {sq['id']}"
                seen_ids.add(sq["id"])
                
                # 验证有问题内容
                assert "question" in sq and sq["question"], "子问题缺少问题内容"
                
                # 验证有优先级分数
                assert "priority" in sq, "子问题缺少优先级"
                assert isinstance(sq["priority"], int), "优先级应为整数"
                assert 1 <= sq["priority"] <= 10, f"优先级 {sq['priority']} 不在 1-10 范围内"
                
                # 验证初始状态为 "pending"
                assert "status" in sq, "子问题缺少状态"
                assert sq["status"] == "pending", f"初始状态应为 'pending'，实际为 '{sq['status']}'"
    
    @given(
        topic=valid_topic,
        mock_response=mock_llm_response_strategy(),
    )
    @settings(max_examples=100)
    def test_sub_questions_sorted_by_priority(
        self,
        topic: str,
        mock_response: str,
    ):
        """验证子问题按优先级降序排列
        
        Feature: deep-research-agent, Property 1: Research Plan Structure
        Validates: Requirements 1.3
        """
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_response
        
        with patch('deep_research_agent.agents.planner.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            planner = PlannerNode(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic=topic)
            result_state = planner.plan(state)
            
            research_plan = result_state["research_plan"]
            
            # 验证按优先级降序排列
            priorities = [sq["priority"] for sq in research_plan]
            assert priorities == sorted(priorities, reverse=True), \
                "子问题应按优先级降序排列"
    
    @given(topic=valid_topic)
    @settings(max_examples=50)
    def test_all_sub_question_ids_are_unique(
        self,
        topic: str,
    ):
        """验证所有子问题 ID 都是唯一的
        
        Feature: deep-research-agent, Property 1: Research Plan Structure
        Validates: Requirements 1.2
        """
        # 生成包含多个子问题的响应
        mock_response = json.dumps({
            "sub_questions": [
                {"question": f"问题 {i}", "priority": 10 - i}
                for i in range(5)
            ]
        })
        
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_response
        
        with patch('deep_research_agent.agents.planner.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            planner = PlannerNode(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic=topic)
            result_state = planner.plan(state)
            
            research_plan = result_state["research_plan"]
            ids = [sq["id"] for sq in research_plan]
            
            # 验证 ID 唯一性
            assert len(ids) == len(set(ids)), "存在重复的子问题 ID"


class TestPlannerEdgeCases:
    """测试 Planner 边界情况"""
    
    def test_empty_topic_adds_error(self):
        """验证空主题会添加错误信息"""
        with patch('deep_research_agent.agents.planner.OpenAI') as mock_openai:
            planner = PlannerNode(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="")
            result_state = planner.plan(state)
            
            assert len(result_state["errors"]) > 0
            assert "研究主题为空" in result_state["errors"][0]
    
    def test_whitespace_only_topic_adds_error(self):
        """验证仅包含空白的主题会添加错误信息"""
        with patch('deep_research_agent.agents.planner.OpenAI') as mock_openai:
            planner = PlannerNode(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="   ")
            result_state = planner.plan(state)
            
            assert len(result_state["errors"]) > 0
    
    def test_truncates_excess_sub_questions(self):
        """验证超过最大数量的子问题会被截断"""
        # 生成超过最大数量的子问题
        mock_response = json.dumps({
            "sub_questions": [
                {"question": f"问题 {i}", "priority": 10 - i % 10}
                for i in range(10)  # 超过 MAX_SUB_QUESTIONS
            ]
        })
        
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_response
        
        with patch('deep_research_agent.agents.planner.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            planner = PlannerNode(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            result_state = planner.plan(state)
            
            # 验证被截断到最大数量
            assert len(result_state["research_plan"]) <= MAX_SUB_QUESTIONS


class TestVagueTopicDetection:
    """测试模糊主题检测"""
    
    def test_short_topic_is_vague(self):
        """验证过短的主题被识别为模糊"""
        with patch('deep_research_agent.agents.planner.OpenAI'):
            planner = PlannerNode(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            assert planner.is_topic_vague("AI") is True
            assert planner.is_topic_vague("") is True
            assert planner.is_topic_vague("   ") is True
    
    def test_detailed_topic_is_not_vague(self):
        """验证详细的主题不被识别为模糊"""
        with patch('deep_research_agent.agents.planner.OpenAI'):
            planner = PlannerNode(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            assert planner.is_topic_vague("人工智能在医疗领域的应用研究") is False
            assert planner.is_topic_vague("2024年全球气候变化趋势分析") is False
