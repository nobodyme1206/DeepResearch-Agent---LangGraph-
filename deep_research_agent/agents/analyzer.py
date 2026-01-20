"""Analyzer Agent 模块 - 负责信息分析和综合

实现信息分析、主题识别、知识空白识别等功能。
"""

import json
import logging
import re
from typing import List, Optional, Tuple

from openai import OpenAI

from deep_research_agent.config import Config, get_config
from deep_research_agent.state import (
    ResearchState,
    SearchResult,
    Finding,
    create_finding,
)

logger = logging.getLogger(__name__)

# 分析系统提示词
ANALYZER_SYSTEM_PROMPT = """你是一个专业的研究分析助手。你的任务是分析搜索结果，提取关键发现，识别主题和知识空白。

请遵循以下规则：
1. 从搜索结果中提取关键发现
2. 识别信息中的共同主题
3. 检测不同来源之间的矛盾信息
4. 为每个发现提供置信度分数 (0.0-1.0)
5. 识别需要进一步研究的知识空白
6. 所有输出使用中文

请以 JSON 格式返回结果：
{
    "findings": [
        {
            "content": "发现内容（中文）",
            "source_urls": ["来源URL1", "来源URL2"],
            "confidence": 0.8
        }
    ],
    "themes": ["主题1", "主题2"],
    "contradictions": [
        {
            "description": "矛盾描述",
            "sources": ["来源1", "来源2"]
        }
    ],
    "knowledge_gaps": ["知识空白1", "知识空白2"]
}

只返回 JSON，不要包含其他内容。"""


class AnalyzerAgent:
    """Analyzer Agent
    
    负责分析搜索结果，提取关键发现，识别主题和知识空白。
    
    Attributes:
        client: OpenAI 兼容的 API 客户端
        model: 使用的模型名称
    """
    
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
    ):
        """初始化 Analyzer Agent
        
        Args:
            api_base: API 基础 URL
            api_key: API 密钥
            model: 模型名称
        """
        self.client = OpenAI(
            base_url=api_base,
            api_key=api_key,
        )
        self.model = model
    
    def analyze(self, state: ResearchState) -> ResearchState:
        """分析搜索结果
        
        从搜索结果中提取关键发现、识别主题和知识空白。
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的研究状态
        """
        search_results = state.get("search_results", [])
        
        if not search_results:
            logger.warning("没有搜索结果可供分析")
            state["errors"] = [*state.get("errors", []), "没有搜索结果可供分析"]
            return state
        
        topic = state.get("topic", "")
        logger.info(f"开始分析 {len(search_results)} 条搜索结果")
        
        try:
            # 调用 LLM 进行分析
            analysis_result = self._analyze_with_llm(topic, search_results)
            
            # 更新状态
            new_findings = analysis_result.get("findings", [])
            new_themes = analysis_result.get("themes", [])
            new_gaps = analysis_result.get("knowledge_gaps", [])
            
            state["findings"] = [*state.get("findings", []), *new_findings]
            state["themes"] = list(set(state.get("themes", []) + new_themes))
            state["knowledge_gaps"] = list(set(state.get("knowledge_gaps", []) + new_gaps))
            
            # 更新子问题状态
            for q in state.get("research_plan", []):
                if q["status"] == "searching":
                    q["status"] = "analyzed"
            
            state["messages"] = [
                *state.get("messages", []),
                f"分析完成：发现 {len(new_findings)} 个关键点，"
                f"识别 {len(new_themes)} 个主题，"
                f"发现 {len(new_gaps)} 个知识空白"
            ]
            
            logger.info(
                f"分析完成：{len(new_findings)} 个发现，"
                f"{len(new_themes)} 个主题，{len(new_gaps)} 个知识空白"
            )
            
        except Exception as e:
            logger.error(f"分析失败: {e}")
            state["errors"] = [*state.get("errors", []), f"分析失败: {str(e)}"]
        
        return state
    
    def _analyze_with_llm(
        self,
        topic: str,
        search_results: List[SearchResult],
    ) -> dict:
        """使用 LLM 分析搜索结果
        
        Args:
            topic: 研究主题
            search_results: 搜索结果列表
            
        Returns:
            dict: 分析结果
        """
        # 构建分析输入
        results_text = self._format_results_for_analysis(search_results)
        
        user_prompt = f"""研究主题：{topic}

搜索结果：
{results_text}

请分析以上搜索结果，提取关键发现、识别主题和知识空白。"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": ANALYZER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.5,
            max_tokens=3000,
        )
        
        content = response.choices[0].message.content
        return self._parse_analysis_response(content)
    
    def _format_results_for_analysis(
        self,
        search_results: List[SearchResult],
    ) -> str:
        """格式化搜索结果用于分析
        
        Args:
            search_results: 搜索结果列表
            
        Returns:
            str: 格式化的文本
        """
        formatted_parts = []
        
        for i, result in enumerate(search_results, 1):
            part = f"""
【结果 {i}】
标题: {result['title']}
URL: {result['url']}
摘要: {result['snippet']}
"""
            if result.get("content"):
                # 截断过长的内容
                content = result["content"][:2000]
                if len(result["content"]) > 2000:
                    content += "..."
                part += f"内容: {content}\n"
            
            formatted_parts.append(part)
        
        return "\n".join(formatted_parts)
    
    def _parse_analysis_response(self, content: str) -> dict:
        """解析 LLM 分析响应
        
        Args:
            content: LLM 响应内容
            
        Returns:
            dict: 解析后的分析结果
        """
        # 尝试提取 JSON
        json_match = re.search(r'\{[\s\S]*\}', content)
        if not json_match:
            raise ValueError("无法从响应中提取 JSON")
        
        json_str = json_match.group()
        data = json.loads(json_str)
        
        # 转换 findings 为 Finding 类型
        findings = []
        for item in data.get("findings", []):
            content_text = item.get("content", "").strip()
            if not content_text:
                continue
            
            source_urls = item.get("source_urls", [])
            confidence = item.get("confidence", 0.5)
            # 确保置信度在有效范围内
            confidence = max(0.0, min(1.0, float(confidence)))
            
            finding = create_finding(
                content=content_text,
                source_urls=source_urls,
                confidence=confidence,
            )
            findings.append(finding)
        
        return {
            "findings": findings,
            "themes": data.get("themes", []),
            "contradictions": data.get("contradictions", []),
            "knowledge_gaps": data.get("knowledge_gaps", []),
        }
    
    def identify_gaps(self, state: ResearchState) -> List[str]:
        """识别知识空白
        
        基于当前研究状态识别需要进一步研究的领域。
        
        Args:
            state: 当前研究状态
            
        Returns:
            List[str]: 知识空白列表
        """
        return state.get("knowledge_gaps", [])
    
    def synthesize(self, state: ResearchState) -> ResearchState:
        """综合多源信息
        
        将多个来源的信息综合成连贯的分析。
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的研究状态
        """
        findings = state.get("findings", [])
        
        if not findings:
            logger.info("没有发现可供综合")
            return state
        
        # 按置信度排序
        sorted_findings = sorted(
            findings,
            key=lambda x: x["confidence"],
            reverse=True,
        )
        
        # 去重（基于内容相似度）
        unique_findings = self._deduplicate_findings(sorted_findings)
        
        state["findings"] = unique_findings
        state["messages"] = [
            *state.get("messages", []),
            f"综合完成：保留 {len(unique_findings)} 个独特发现"
        ]
        
        logger.info(f"综合完成：{len(unique_findings)} 个独特发现")
        
        return state
    
    def _deduplicate_findings(
        self,
        findings: List[Finding],
        similarity_threshold: float = 0.8,
    ) -> List[Finding]:
        """去除重复的发现
        
        Args:
            findings: 发现列表
            similarity_threshold: 相似度阈值
            
        Returns:
            List[Finding]: 去重后的发现列表
        """
        if not findings:
            return []
        
        unique = [findings[0]]
        
        for finding in findings[1:]:
            is_duplicate = False
            for existing in unique:
                if self._is_similar(finding["content"], existing["content"]):
                    is_duplicate = True
                    # 合并来源 URL
                    existing["source_urls"] = list(set(
                        existing["source_urls"] + finding["source_urls"]
                    ))
                    break
            
            if not is_duplicate:
                unique.append(finding)
        
        return unique
    
    def _is_similar(self, text1: str, text2: str) -> bool:
        """简单的文本相似度检查
        
        Args:
            text1: 第一个文本
            text2: 第二个文本
            
        Returns:
            bool: 如果相似返回 True
        """
        # 简单的基于词重叠的相似度
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return False
        
        intersection = words1 & words2
        union = words1 | words2
        
        jaccard = len(intersection) / len(union)
        return jaccard > 0.5


def create_analyzer_agent(config: Optional[Config] = None) -> AnalyzerAgent:
    """创建 Analyzer Agent 实例
    
    Args:
        config: 配置对象，如果为 None 则自动加载
        
    Returns:
        AnalyzerAgent: Analyzer Agent 实例
    """
    if config is None:
        config = get_config(validate=True)
    
    return AnalyzerAgent(
        api_base=config.llm_api_base,
        api_key=config.llm_api_key,
        model=config.llm_model,
    )
