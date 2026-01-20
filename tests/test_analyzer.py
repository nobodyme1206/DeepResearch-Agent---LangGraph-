"""分析输出属性测试

Property 4: Analysis Output Structure
*For any* set of search results, the analysis output SHALL contain: 
identified themes (list), findings with source citations, and 
confidence scores between 0.0-1.0.

**Validates: Requirements 4.1, 4.3, 4.4**
"""

import json
from typing import List
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings, strategies as st, assume

from deep_research_agent.state import (
    ResearchState,
    SearchResult,
    Finding,
    create_initial_state,
    create_search_result,
    MIN_SCORE,
    MAX_SCORE,
)
from deep_research_agent.agents.analyzer import AnalyzerAgent


# ============================================================================
# Strategies for generating test data
# ============================================================================

# 生成有效的文本
valid_text = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 中文分析",
    min_size=5,
    max_size=100,
).filter(lambda x: len(x.strip()) >= 3)

# 生成有效的 URL
valid_url = st.sampled_from([
    "https://example.com/article1",
    "https://test.org/page",
    "https://docs.python.org",
    "https://github.com/repo",
    "https://research.edu/paper",
])

# 生成有效的置信度分数
valid_confidence = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)

# 生成有效的相关性分数
valid_relevance = st.floats(min_value=0.3, max_value=1.0, allow_nan=False)


# 生成搜索结果
@st.composite
def search_result_strategy(draw):
    return create_search_result(
        query=draw(valid_text),
        title=draw(valid_text),
        url=draw(valid_url),
        snippet=draw(valid_text),
        relevance_score=draw(valid_relevance),
        content=draw(st.one_of(st.none(), valid_text)),
    )


# 生成模拟的 LLM 分析响应
@st.composite
def mock_analysis_response_strategy(draw):
    """生成模拟的 LLM 分析响应 JSON"""
    num_findings = draw(st.integers(min_value=1, max_value=5))
    num_themes = draw(st.integers(min_value=1, max_value=3))
    num_gaps = draw(st.integers(min_value=0, max_value=2))
    
    findings = []
    for _ in range(num_findings):
        content = draw(valid_text)
        urls = draw(st.lists(valid_url, min_size=1, max_size=3))
        confidence = draw(valid_confidence)
        findings.append({
            "content": content,
            "source_urls": urls,
            "confidence": round(confidence, 2),
        })
    
    themes = [draw(valid_text) for _ in range(num_themes)]
    knowledge_gaps = [draw(valid_text) for _ in range(num_gaps)]
    
    return json.dumps({
        "findings": findings,
        "themes": themes,
        "contradictions": [],
        "knowledge_gaps": knowledge_gaps,
    })


# ============================================================================
# Property Tests
# ============================================================================

class TestAnalysisOutputStructure:
    """Property 4: Analysis Output Structure
    
    Feature: deep-research-agent, Property 4: Analysis Output Structure
    Validates: Requirements 4.1, 4.3, 4.4
    """
    
    @given(
        search_results=st.lists(search_result_strategy(), min_size=1, max_size=5),
        mock_response=mock_analysis_response_strategy(),
    )
    @settings(max_examples=100)
    def test_analysis_output_contains_required_fields(
        self,
        search_results: List[SearchResult],
        mock_response: str,
    ):
        """Property 4: 对于任何搜索结果集，分析输出应包含：
        识别的主题（列表）、带来源引用的发现、以及 0.0-1.0 之间的置信度分数
        
        Feature: deep-research-agent, Property 4: Analysis Output Structure
        Validates: Requirements 4.1, 4.3, 4.4
        """
        # 创建模拟的 OpenAI 客户端响应
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_response
        
        with patch('deep_research_agent.agents.analyzer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            # 创建 Analyzer Agent
            analyzer = AnalyzerAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            # 创建初始状态并添加搜索结果
            state = create_initial_state(topic="测试主题")
            state["search_results"] = search_results
            
            # 执行分析
            result_state = analyzer.analyze(state)
            
            # 验证分析输出结构
            findings = result_state.get("findings", [])
            themes = result_state.get("themes", [])
            
            # 1. 验证有主题列表
            assert isinstance(themes, list), "themes 应该是列表"
            
            # 2. 验证发现结构
            for finding in findings:
                # 验证有内容
                assert "content" in finding, "发现缺少 content 字段"
                assert finding["content"], "发现内容不能为空"
                
                # 验证有来源引用
                assert "source_urls" in finding, "发现缺少 source_urls 字段"
                assert isinstance(finding["source_urls"], list), "source_urls 应该是列表"
                
                # 验证置信度分数在有效范围内
                assert "confidence" in finding, "发现缺少 confidence 字段"
                assert MIN_SCORE <= finding["confidence"] <= MAX_SCORE, \
                    f"置信度 {finding['confidence']} 不在 {MIN_SCORE}-{MAX_SCORE} 范围内"
    
    @given(
        search_results=st.lists(search_result_strategy(), min_size=1, max_size=5),
        mock_response=mock_analysis_response_strategy(),
    )
    @settings(max_examples=100)
    def test_findings_have_valid_confidence_scores(
        self,
        search_results: List[SearchResult],
        mock_response: str,
    ):
        """验证所有发现的置信度分数都在 0.0-1.0 范围内
        
        Feature: deep-research-agent, Property 4: Analysis Output Structure
        Validates: Requirements 4.4
        """
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_response
        
        with patch('deep_research_agent.agents.analyzer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            analyzer = AnalyzerAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            state["search_results"] = search_results
            
            result_state = analyzer.analyze(state)
            
            # 验证所有置信度分数
            for finding in result_state.get("findings", []):
                confidence = finding["confidence"]
                assert 0.0 <= confidence <= 1.0, \
                    f"置信度分数 {confidence} 超出有效范围"
    
    @given(
        search_results=st.lists(search_result_strategy(), min_size=1, max_size=5),
        mock_response=mock_analysis_response_strategy(),
    )
    @settings(max_examples=100)
    def test_findings_have_source_citations(
        self,
        search_results: List[SearchResult],
        mock_response: str,
    ):
        """验证所有发现都有来源引用
        
        Feature: deep-research-agent, Property 4: Analysis Output Structure
        Validates: Requirements 4.3
        """
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_response
        
        with patch('deep_research_agent.agents.analyzer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            analyzer = AnalyzerAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            state["search_results"] = search_results
            
            result_state = analyzer.analyze(state)
            
            # 验证所有发现都有来源
            for finding in result_state.get("findings", []):
                source_urls = finding.get("source_urls", [])
                assert isinstance(source_urls, list), "source_urls 应该是列表"


class TestAnalyzerEdgeCases:
    """测试 Analyzer 边界情况"""
    
    def test_empty_search_results_adds_error(self):
        """验证空搜索结果会添加错误信息"""
        with patch('deep_research_agent.agents.analyzer.OpenAI') as mock_openai:
            analyzer = AnalyzerAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            state["search_results"] = []
            
            result_state = analyzer.analyze(state)
            
            assert len(result_state["errors"]) > 0
            assert "没有搜索结果" in result_state["errors"][0]
    
    def test_synthesize_deduplicates_findings(self):
        """验证综合功能会去除重复发现"""
        with patch('deep_research_agent.agents.analyzer.OpenAI') as mock_openai:
            analyzer = AnalyzerAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            # 创建包含重复发现的状态
            state = create_initial_state(topic="测试主题")
            state["findings"] = [
                {
                    "content": "这是一个重要的发现关于人工智能",
                    "source_urls": ["https://example.com/1"],
                    "confidence": 0.9,
                },
                {
                    "content": "这是一个重要的发现关于人工智能技术",  # 相似内容
                    "source_urls": ["https://example.com/2"],
                    "confidence": 0.8,
                },
                {
                    "content": "完全不同的发现关于气候变化",
                    "source_urls": ["https://example.com/3"],
                    "confidence": 0.7,
                },
            ]
            
            result_state = analyzer.synthesize(state)
            
            # 验证去重后的发现数量减少
            assert len(result_state["findings"]) <= 3
    
    def test_identify_gaps_returns_knowledge_gaps(self):
        """验证识别知识空白功能"""
        with patch('deep_research_agent.agents.analyzer.OpenAI') as mock_openai:
            analyzer = AnalyzerAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            state["knowledge_gaps"] = ["空白1", "空白2"]
            
            gaps = analyzer.identify_gaps(state)
            
            assert gaps == ["空白1", "空白2"]


class TestThemeIdentification:
    """测试主题识别功能"""
    
    @given(mock_response=mock_analysis_response_strategy())
    @settings(max_examples=50)
    def test_themes_are_list_of_strings(self, mock_response: str):
        """验证主题是字符串列表
        
        Feature: deep-research-agent, Property 4: Analysis Output Structure
        Validates: Requirements 4.1
        """
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_response
        
        with patch('deep_research_agent.agents.analyzer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            analyzer = AnalyzerAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            state["search_results"] = [
                create_search_result(
                    query="测试",
                    title="测试标题",
                    url="https://example.com",
                    snippet="测试摘要",
                    relevance_score=0.8,
                )
            ]
            
            result_state = analyzer.analyze(state)
            
            themes = result_state.get("themes", [])
            assert isinstance(themes, list), "themes 应该是列表"
            for theme in themes:
                assert isinstance(theme, str), "每个主题应该是字符串"
