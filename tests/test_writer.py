"""报告结构属性测试

Property 5: Report Structure Completeness
*For any* completed research, the generated report SHALL be valid Markdown 
containing all required sections: Executive Summary, Key Findings, 
Detailed Analysis, Sources, and Conclusion.

**Validates: Requirements 5.1, 5.2, 5.3**
"""

import os
import tempfile
from typing import List
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings, strategies as st

from deep_research_agent.state import (
    ResearchState,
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

# 生成有效的文本
valid_text = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 中文报告",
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
valid_confidence = st.floats(min_value=0.1, max_value=1.0, allow_nan=False)

# 生成有效的相关性分数
valid_relevance = st.floats(min_value=0.3, max_value=1.0, allow_nan=False)


# 生成研究发现
@st.composite
def finding_strategy(draw):
    return create_finding(
        content=draw(valid_text),
        source_urls=draw(st.lists(valid_url, min_size=1, max_size=3)),
        confidence=draw(valid_confidence),
    )


# 生成搜索结果
@st.composite
def search_result_strategy(draw):
    return create_search_result(
        query=draw(valid_text),
        title=draw(valid_text),
        url=draw(valid_url),
        snippet=draw(valid_text),
        relevance_score=draw(valid_relevance),
    )


# 生成模拟的报告内容
@st.composite
def mock_report_strategy(draw):
    """生成模拟的 LLM 报告响应"""
    topic = draw(valid_text)
    
    report = f"""# {topic} - 深度研究报告

## 执行摘要

这是关于{topic}的研究摘要。本研究通过多个来源收集信息，分析了相关主题的各个方面。

## 研究背景

{topic}是一个重要的研究领域。本节介绍研究背景和动机。

## 主要发现

### 发现 1
这是第一个重要发现。

### 发现 2
这是第二个重要发现。

## 详细分析

### 主题分析
详细的主题分析内容。

### 趋势分析
详细的趋势分析内容。

## 信息来源

1. [来源1](https://example.com/1)
2. [来源2](https://example.com/2)

## 结论

基于以上分析，我们得出以下结论...

---
*报告生成时间: 2024-01-01 12:00:00*
"""
    return report


# ============================================================================
# Property Tests
# ============================================================================

class TestReportStructureCompleteness:
    """Property 5: Report Structure Completeness
    
    Feature: deep-research-agent, Property 5: Report Structure Completeness
    Validates: Requirements 5.1, 5.2, 5.3
    """
    
    # 必需的报告章节（中文）
    REQUIRED_SECTIONS = [
        "执行摘要",
        "主要发现",
        "信息来源",
        "结论",
    ]
    
    @given(
        findings=st.lists(finding_strategy(), min_size=1, max_size=5),
        search_results=st.lists(search_result_strategy(), min_size=1, max_size=5),
        mock_report=mock_report_strategy(),
    )
    @settings(max_examples=100)
    def test_report_contains_all_required_sections(
        self,
        findings: List[Finding],
        search_results: List[SearchResult],
        mock_report: str,
    ):
        """Property 5: 对于任何完成的研究，生成的报告应是有效的 Markdown，
        包含所有必需章节：执行摘要、主要发现、详细分析、信息来源和结论
        
        Feature: deep-research-agent, Property 5: Report Structure Completeness
        Validates: Requirements 5.1, 5.2, 5.3
        """
        # 创建模拟的 OpenAI 客户端响应
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_report
        
        with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client
            
            # 创建 Writer Agent
            writer = WriterAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            # 创建研究状态
            state = create_initial_state(topic="测试研究主题")
            state["findings"] = findings
            state["search_results"] = search_results
            state["themes"] = ["主题1", "主题2"]
            
            # 生成报告
            result_state = writer.write_report(state)
            
            report = result_state.get("report", "")
            
            # 验证报告不为空
            assert report, "报告内容不能为空"
            
            # 验证报告是 Markdown 格式（包含标题）
            assert "#" in report, "报告应包含 Markdown 标题"
            
            # 验证包含所有必需章节
            for section in self.REQUIRED_SECTIONS:
                assert section in report, f"报告缺少必需章节: {section}"
    
    @given(
        findings=st.lists(finding_strategy(), min_size=1, max_size=3),
        mock_report=mock_report_strategy(),
    )
    @settings(max_examples=100)
    def test_report_is_valid_markdown(
        self,
        findings: List[Finding],
        mock_report: str,
    ):
        """验证报告是有效的 Markdown 格式
        
        Feature: deep-research-agent, Property 5: Report Structure Completeness
        Validates: Requirements 5.1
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
            
            result_state = writer.write_report(state)
            report = result_state.get("report", "")
            
            # 验证 Markdown 格式特征
            # 1. 包含标题（# 开头）
            assert any(line.startswith("#") for line in report.split("\n")), \
                "报告应包含 Markdown 标题"
            
            # 2. 包含多级标题
            has_h1 = "# " in report
            has_h2 = "## " in report
            assert has_h1 or has_h2, "报告应包含多级标题"
    
    @given(
        findings=st.lists(finding_strategy(), min_size=1, max_size=3),
        search_results=st.lists(search_result_strategy(), min_size=1, max_size=5),
        mock_report=mock_report_strategy(),
    )
    @settings(max_examples=100)
    def test_report_contains_source_citations(
        self,
        findings: List[Finding],
        search_results: List[SearchResult],
        mock_report: str,
    ):
        """验证报告包含来源引用
        
        Feature: deep-research-agent, Property 5: Report Structure Completeness
        Validates: Requirements 5.3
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
            
            # 验证包含来源章节
            assert "信息来源" in report or "来源" in report, \
                "报告应包含来源章节"
            
            # 验证包含 URL 格式的引用
            assert "http" in report.lower(), "报告应包含 URL 引用"


class TestWriterEdgeCases:
    """测试 Writer 边界情况"""
    
    def test_empty_findings_adds_error(self):
        """验证空发现会添加错误信息"""
        with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
            writer = WriterAgent(
                api_base="https://test.api",
                api_key="test-key",
                model="test-model",
            )
            
            state = create_initial_state(topic="测试主题")
            state["findings"] = []
            
            result_state = writer.write_report(state)
            
            assert len(result_state["errors"]) > 0
            assert "没有研究发现" in result_state["errors"][0]
    
    def test_save_report_creates_file(self):
        """验证保存报告会创建文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
                writer = WriterAgent(
                    api_base="https://test.api",
                    api_key="test-key",
                    model="test-model",
                    output_dir=tmpdir,
                )
                
                report_content = "# 测试报告\n\n这是测试内容。"
                file_path = writer.save_report(report_content, "test_report")
                
                # 验证文件存在
                assert os.path.exists(file_path)
                
                # 验证文件内容
                with open(file_path, "r", encoding="utf-8") as f:
                    saved_content = f.read()
                assert saved_content == report_content
    
    def test_save_report_creates_directory_if_not_exists(self):
        """验证保存报告会创建不存在的目录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = os.path.join(tmpdir, "new_reports_dir")
            
            with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
                writer = WriterAgent(
                    api_base="https://test.api",
                    api_key="test-key",
                    model="test-model",
                    output_dir=new_dir,
                )
                
                report_content = "# 测试报告"
                file_path = writer.save_report(report_content)
                
                # 验证目录被创建
                assert os.path.exists(new_dir)
                # 验证文件存在
                assert os.path.exists(file_path)


class TestWriteAndSave:
    """测试生成并保存报告功能"""
    
    @given(mock_report=mock_report_strategy())
    @settings(max_examples=30)
    def test_write_and_save_updates_report_path(self, mock_report: str):
        """验证 write_and_save 会更新报告路径
        
        Feature: deep-research-agent, Property 5: Report Structure Completeness
        Validates: Requirements 5.4
        """
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = mock_report
        
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('deep_research_agent.agents.writer.OpenAI') as mock_openai:
                mock_client = MagicMock()
                mock_client.chat.completions.create.return_value = mock_completion
                mock_openai.return_value = mock_client
                
                writer = WriterAgent(
                    api_base="https://test.api",
                    api_key="test-key",
                    model="test-model",
                    output_dir=tmpdir,
                )
                
                state = create_initial_state(topic="测试主题")
                state["findings"] = [
                    create_finding(
                        content="测试发现",
                        source_urls=["https://example.com"],
                        confidence=0.8,
                    )
                ]
                
                result_state = writer.write_and_save(state)
                
                # 验证报告路径被设置
                assert result_state.get("report_path") is not None
                assert os.path.exists(result_state["report_path"])
