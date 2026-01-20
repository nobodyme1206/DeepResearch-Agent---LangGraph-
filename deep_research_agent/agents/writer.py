"""Writer Agent 模块 - 负责生成研究报告

实现中文报告生成和保存功能。
"""

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from openai import OpenAI

from deep_research_agent.config import Config, get_config
from deep_research_agent.state import (
    ResearchState,
    Finding,
    SearchResult,
)

logger = logging.getLogger(__name__)

# 报告生成系统提示词
WRITER_SYSTEM_PROMPT = """你是一个专业的研究报告撰写助手。你的任务是根据研究发现生成结构化的中文研究报告。

请遵循以下规则：
1. 报告必须使用中文撰写
2. 报告必须包含以下章节：执行摘要、研究背景、主要发现、详细分析、信息来源、结论
3. 使用 Markdown 格式
4. 引用来源时保留原始 URL
5. 保持客观、专业的语气
6. 突出关键发现和洞察

报告格式：
# {研究主题} - 深度研究报告

## 执行摘要
{简要总结主要发现，2-3段}

## 研究背景
{研究主题的背景介绍}

## 主要发现
{列出3-5个最重要的发现}

## 详细分析
{按主题组织的详细分析}

## 信息来源
{列出所有引用的来源}

## 结论
{总结和建议}

---
*报告生成时间: {timestamp}*
"""


class WriterAgent:
    """Writer Agent
    
    负责生成结构化的中文研究报告。
    
    Attributes:
        client: OpenAI 兼容的 API 客户端
        model: 使用的模型名称
        output_dir: 报告输出目录
    """
    
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        output_dir: str = "./reports",
    ):
        """初始化 Writer Agent
        
        Args:
            api_base: API 基础 URL
            api_key: API 密钥
            model: 模型名称
            output_dir: 报告输出目录
        """
        self.client = OpenAI(
            base_url=api_base,
            api_key=api_key,
        )
        self.model = model
        self.output_dir = output_dir
    
    def write_report(self, state: ResearchState) -> ResearchState:
        """生成研究报告
        
        根据研究状态中的发现和分析生成完整的研究报告。
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的研究状态，包含报告内容
        """
        topic = state.get("topic", "")
        findings = state.get("findings", [])
        themes = state.get("themes", [])
        search_results = state.get("search_results", [])
        
        if not findings:
            logger.warning("没有研究发现，无法生成报告")
            state["errors"] = [*state.get("errors", []), "没有研究发现，无法生成报告"]
            return state
        
        logger.info(f"开始生成研究报告: {topic}")
        
        try:
            # 调用 LLM 生成报告
            report = self._generate_report_with_llm(
                topic=topic,
                findings=findings,
                themes=themes,
                search_results=search_results,
                iteration=state.get("iteration", 0),
            )
            
            state["report"] = report
            state["messages"] = [
                *state.get("messages", []),
                "研究报告生成完成"
            ]
            
            logger.info("研究报告生成完成")
            
        except Exception as e:
            logger.error(f"生成报告失败: {e}")
            state["errors"] = [*state.get("errors", []), f"生成报告失败: {str(e)}"]
        
        return state
    
    def _generate_report_with_llm(
        self,
        topic: str,
        findings: List[Finding],
        themes: List[str],
        search_results: List[SearchResult],
        iteration: int,
    ) -> str:
        """使用 LLM 生成报告
        
        Args:
            topic: 研究主题
            findings: 研究发现列表
            themes: 主题列表
            search_results: 搜索结果列表
            iteration: 迭代次数
            
        Returns:
            str: 生成的报告内容
        """
        # 构建报告输入
        findings_text = self._format_findings(findings)
        themes_text = "、".join(themes) if themes else "无"
        sources_text = self._format_sources(search_results)
        
        user_prompt = f"""请为以下研究生成一份完整的中文研究报告：

研究主题：{topic}

识别的主题：{themes_text}

研究发现：
{findings_text}

信息来源：
{sources_text}

研究迭代次数：{iteration}

请生成一份结构完整、内容详实的研究报告。"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": WRITER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=4000,
        )
        
        report = response.choices[0].message.content
        
        # 添加元数据
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if "报告生成时间" not in report:
            report += f"\n\n---\n*报告生成时间: {timestamp}*\n*研究迭代次数: {iteration}*"
        
        return report
    
    def _format_findings(self, findings: List[Finding]) -> str:
        """格式化研究发现
        
        Args:
            findings: 研究发现列表
            
        Returns:
            str: 格式化的文本
        """
        parts = []
        for i, finding in enumerate(findings, 1):
            confidence_pct = int(finding["confidence"] * 100)
            sources = ", ".join(finding["source_urls"][:3])  # 最多显示3个来源
            
            part = f"""
【发现 {i}】（置信度: {confidence_pct}%）
{finding['content']}
来源: {sources}
"""
            parts.append(part)
        
        return "\n".join(parts)
    
    def _format_sources(self, search_results: List[SearchResult]) -> str:
        """格式化信息来源
        
        Args:
            search_results: 搜索结果列表
            
        Returns:
            str: 格式化的来源列表
        """
        # 去重并按相关性排序
        seen_urls = set()
        unique_results = []
        
        for result in sorted(
            search_results,
            key=lambda x: x["relevance_score"],
            reverse=True,
        ):
            if result["url"] not in seen_urls:
                seen_urls.add(result["url"])
                unique_results.append(result)
        
        parts = []
        for i, result in enumerate(unique_results[:10], 1):  # 最多10个来源
            parts.append(f"{i}. [{result['title']}]({result['url']})")
        
        return "\n".join(parts)
    
    def save_report(
        self,
        report: str,
        filename: Optional[str] = None,
    ) -> str:
        """保存报告到文件
        
        Args:
            report: 报告内容
            filename: 文件名（不含扩展名），如果为 None 则自动生成
            
        Returns:
            str: 保存的文件路径
        """
        # 确保输出目录存在
        output_path = Path(self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 生成文件名
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"research_report_{timestamp}"
        
        # 清理文件名
        filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
        
        file_path = output_path / f"{filename}.md"
        
        # 写入文件
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(report)
        
        logger.info(f"报告已保存到: {file_path}")
        
        return str(file_path)
    
    def write_and_save(self, state: ResearchState) -> ResearchState:
        """生成并保存报告
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的研究状态
        """
        # 先生成报告
        state = self.write_report(state)
        
        report = state.get("report")
        if not report:
            return state
        
        # 保存报告
        try:
            topic = state.get("topic", "research")
            # 从主题生成文件名
            safe_topic = re.sub(r'[<>:"/\\|?*\s]', '_', topic)[:50]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{safe_topic}_{timestamp}"
            
            report_path = self.save_report(report, filename)
            state["report_path"] = report_path
            
            state["messages"] = [
                *state.get("messages", []),
                f"报告已保存到: {report_path}"
            ]
            
        except Exception as e:
            logger.error(f"保存报告失败: {e}")
            state["errors"] = [*state.get("errors", []), f"保存报告失败: {str(e)}"]
        
        return state


def create_writer_agent(config: Optional[Config] = None) -> WriterAgent:
    """创建 Writer Agent 实例
    
    Args:
        config: 配置对象，如果为 None 则自动加载
        
    Returns:
        WriterAgent: Writer Agent 实例
    """
    if config is None:
        config = get_config(validate=True)
    
    return WriterAgent(
        api_base=config.llm_api_base,
        api_key=config.llm_api_key,
        model=config.llm_model,
        output_dir=config.output_dir,
    )
