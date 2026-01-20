"""中文输出属性测试

Property 10: Chinese Output Consistency
*For any* generated report, the main content SHALL be in Chinese, 
while source URLs and titles SHALL remain in their original language.

**Validates: Requirements 11.1, 11.4**
"""

import re
from typing import List
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings, strategies as st

from deep_research_agent.state import (
    Finding,
    SearchResult,
    create_initial_state,
    create_search_result,
    create_finding,
)
from deep_research_agent.agents.writer import WriterAgent


# ============================================================================
# Strategies for generating test data
# ============================================================================

# 生成中文文本
chinese_text = st.text(
    alphabet="中文测试研究报告分析发现结论摘要主题内容",
    min_size=5,
    max_size=50,
).filter(lambda x: len(x.strip()) >= 3)

# 生成英文文本
english_text = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ",
    min_size=5,
    max_size=50,
).filter(lambda x: len(x.strip()) >= 3)

# 生成有效的 URL（保持英文）
valid_url = st.sampled_from([
    "https://example.com/article",
    "https://en.wikipedia.org/wiki/Test",
    "https://docs.python.org/3/",
    "https://github.com/test/repo",
    "https://research.edu/paper.pdf",
])

# 生成英文标题
english_title = st.sampled_from([
    "Introduction to Machine Learning",
    "Climate Change Research 2024",
    "Python Programming Guide",
    "Data Science Fundamentals",
    "AI in Healthcare",
])

# 生成有效的置信度分数
valid_confidence = st.floats(min_value=0.1, max_value=1.0, allow_nan=False)

# 生成有效的相关性分数
valid_relevance = st.floats(min_value=0.3, max_value=1.0, allow_nan=False)


# 生成研究发现（中文内容）
@st.composite
def chinese_finding_strategy(draw):
    return create_finding(
        content=draw(chinese_text),
        source_urls=draw(st.lists(valid_url, min_size=1, max_size=3)),
        confidence=draw(valid_confidence),
    )


# 生成搜索结果（英文标题和 URL）
@st.composite
def english_search_result_strategy(draw):
    return create_search_result(
        query=draw(english_text),
        title=draw(english_title),
        url=draw(valid_url),
        snippet=draw(english_text),
        relevance_score=draw(valid_relevance),
    )


# 生成模拟的中文报告
@st.composite
def mock_chinese_report_strategy(draw):
    """生成模拟的中文报告"""
    topic = draw(chinese_text)
    english_url = draw(valid_url)
    english_title_text = draw(english_title)
    
    report = f"""# {topic} - 深度研究报告

## 执行摘要

这是关于{topic}的研究摘要。本研究通过多个来源收集信息，分析了相关主题的各个方面。
主要发现包括技术发展趋势、应用场景分析和未来展望。

## 研究背景

{topic}是当前研究的热点领域。随着技术的不断发展，该领域呈现出新的特点和趋势。

## 主要发现

### 发现一：技术进展
近年来，该领域取得了显著的技术进步。研究表明，新技术的应用正在加速。

### 发现二：应用场景
该技术在多个领域都有广泛的应用前景，包括医疗、教育和金融等。

## 详细分析

### 技术分析
详细的技术分析显示，核心算法的效率提升了显著。

### 市场分析
市场研究表明，该领域的增长潜力巨大。

## 信息来源

1. [{english_title_text}]({english_url})
2. [Python Documentation](https://docs.python.org)

## 结论

基于以上分析，我们得出以下结论：该领域具有重要的研究价值和应用前景。
建议继续关注技术发展动态，把握发展机遇。

---
*报告生成时间: 2024-01-01 12:00:00*
"""
    return report


# ============================================================================
# Helper Functions
# ============================================================================

def contains_chinese(text: str) -> bool:
    """检查文本是否包含中文字符"""
    return bool(re.search(r'[\u4e00-\u9fff]', text))


def extract_urls(text: str) -> List[str]:
    """从文本中提取 URL"""
    url_pattern = r'https?://[^\s\)\]>]+'
    return re.findall(url_pattern, text)


def extract_markdown_links(text: str) -> List[tuple]:
    """从文本中提取 Markdown 链接 [title](url)"""
    link_pattern = r'\[([^\]]+)\]\(([^\)]+)\)'
    return re.findall(link_pattern, text)


# ============================================================================
# Property Tests
# ============================================================================

class TestChineseOutputConsistency:
    """Property 10: Chinese Output Consistency
    
    Feature: deep-research-agent, Property 10: Chinese Output Consistency
    Validates: Requirements 11.1, 11.4
    """
    
    @given(
        findings=st.lists(chinese_finding_strategy(), min_size=1, max_size=3),
        search_results=st.lists(english_search_result_strategy(), min_size=1, max_size=3),
        mock_report=mock_chinese_report_strategy(),
    )
    @settings(max_examples=100)
    def test_report_main_content_is_chinese(
        self,
        findings: List[Finding],
        search_results: List[SearchResult],
        mock_report: str,
    ):
        """Property 10: 对于任何生成的报告，主要内容应为中文，
        而来源 URL 和标题应保持原始语言
        
        Feature: deep-research-agent, Property 10: Chinese Output Consistency
        Validates: Requirements 11.1, 11.4
        """
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_report
        
        with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            writer = WriterAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="人工智能研究")
            state["findings"] = findings
            state["search_results"] = search_results
            
            result_state = writer.write_report(state)
            report = result_state.get("report", "")
            
            # 验证报告包含中文内容
            assert contains_chinese(report), "报告主要内容应包含中文"
            
            # 验证报告章节标题是中文
            chinese_sections = ["执行摘要", "主要发现", "结论"]
            for section in chinese_sections:
                assert section in report, f"报告应包含中文章节: {section}"
    
    @given(
        findings=st.lists(chinese_finding_strategy(), min_size=1, max_size=3),
        search_results=st.lists(english_search_result_strategy(), min_size=1, max_size=3),
        mock_report=mock_chinese_report_strategy(),
    )
    @settings(max_examples=100)
    def test_source_urls_preserved_in_original_language(
        self,
        findings: List[Finding],
        search_results: List[SearchResult],
        mock_report: str,
    ):
        """验证来源 URL 保持原始语言（不被翻译）
        
        Feature: deep-research-agent, Property 10: Chinese Output Consistency
        Validates: Requirements 11.4
        """
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_report
        
        with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            writer = WriterAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            state["findings"] = findings
            state["search_results"] = search_results
            
            result_state = writer.write_report(state)
            report = result_state.get("report", "")
            
            # 提取报告中的 URL
            urls = extract_urls(report)
            
            # 验证 URL 是有效的英文 URL（不包含中文）
            for url in urls:
                assert not contains_chinese(url), f"URL 不应包含中文: {url}"
                assert url.startswith("http"), f"URL 应以 http 开头: {url}"
    
    @given(
        mock_report=mock_chinese_report_strategy(),
    )
    @settings(max_examples=100)
    def test_markdown_link_titles_can_be_original_language(
        self,
        mock_report: str,
    ):
        """验证 Markdown 链接中的标题可以保持原始语言
        
        Feature: deep-research-agent, Property 10: Chinese Output Consistency
        Validates: Requirements 11.4
        """
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_report
        
        with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            writer = WriterAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            state["findings"] = [
                create_finding(
                    content="测试发现",
                    source_urls=["https://example.com"],
                    confidence=0.8,
                )
            ]
            
            result_state = writer.write_report(state)
            report = result_state.get("report", "")
            
            # 提取 Markdown 链接
            links = extract_markdown_links(report)
            
            # 验证链接格式正确
            for title, url in links:
                # URL 不应包含中文
                assert not contains_chinese(url), f"链接 URL 不应包含中文: {url}"


class TestChineseOutputEdgeCases:
    """测试中文输出边界情况"""
    
    def test_report_title_is_chinese(self):
        """验证报告标题是中文"""
        mock_report = """# 人工智能研究 - 深度研究报告

## 执行摘要
这是研究摘要。

## 结论
这是结论。
"""
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_report
        
        with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            writer = WriterAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="人工智能研究")
            state["findings"] = [
                create_finding(
                    content="测试发现",
                    source_urls=["https://example.com"],
                    confidence=0.8,
                )
            ]
            
            result_state = writer.write_report(state)
            report = result_state.get("report", "")
            
            # 获取第一行（标题）
            first_line = report.split("\n")[0]
            
            # 验证标题包含中文
            assert contains_chinese(first_line), "报告标题应包含中文"
    
    def test_mixed_language_sources_preserved(self):
        """验证混合语言来源被正确保留"""
        mock_report = """# 测试报告

## 信息来源

1. [Introduction to AI](https://example.com/ai)
2. [机器学习入门](https://chinese-site.com/ml)
3. [Python Docs](https://docs.python.org)

## 结论
测试结论。
"""
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_report
        
        with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            writer = WriterAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试")
            state["findings"] = [
                create_finding(
                    content="发现",
                    source_urls=["https://example.com"],
                    confidence=0.8,
                )
            ]
            
            result_state = writer.write_report(state)
            report = result_state.get("report", "")
            
            # 验证英文标题被保留
            assert "Introduction to AI" in report
            assert "Python Docs" in report
            
            # 验证中文标题也被保留
            assert "机器学习入门" in report
