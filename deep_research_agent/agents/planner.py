"""Planner 节点模块 - 研究主题分解和计划生成

负责分析研究主题并生成结构化的研究计划，将主题分解为 3-7 个子问题。
"""

import json
import logging
import re
import uuid
from typing import List, Optional

from openai import OpenAI

from deep_research_agent.config import Config, get_config
from deep_research_agent.state import (
    ResearchState,
    SubQuestion,
    create_sub_question,
)

logger = logging.getLogger(__name__)

# 子问题数量范围
MIN_SUB_QUESTIONS = 3
MAX_SUB_QUESTIONS = 7

# 系统提示词
PLANNER_SYSTEM_PROMPT = """你是一个专业的研究规划助手。你的任务是分析用户提供的研究主题，并将其分解为具体的子问题。

请遵循以下规则：
1. 将研究主题分解为 3-7 个子问题
2. 每个子问题应该是具体、可搜索的
3. 子问题应该覆盖主题的不同方面
4. 按重要性和逻辑顺序排列子问题
5. 优先级分数范围为 1-10，数值越高越重要

请以 JSON 格式返回结果，格式如下：
{
    "sub_questions": [
        {
            "question": "子问题内容",
            "priority": 优先级分数(1-10)
        }
    ]
}

只返回 JSON，不要包含其他内容。"""


class PlannerNode:
    """Planner 节点
    
    负责分析研究主题并生成研究计划，将主题分解为多个子问题。
    
    Attributes:
        client: OpenAI 兼容的 API 客户端
        model: 使用的模型名称
        min_questions: 最少子问题数
        max_questions: 最多子问题数
    """
    
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        min_questions: int = MIN_SUB_QUESTIONS,
        max_questions: int = MAX_SUB_QUESTIONS,
    ):
        """初始化 Planner 节点
        
        Args:
            api_base: API 基础 URL
            api_key: API 密钥
            model: 模型名称
            min_questions: 最少子问题数
            max_questions: 最多子问题数
        """
        self.client = OpenAI(
            base_url=api_base,
            api_key=api_key,
        )
        self.model = model
        self.min_questions = max(1, min_questions)
        self.max_questions = max(self.min_questions, max_questions)
    
    def plan(self, state: ResearchState) -> ResearchState:
        """生成研究计划
        
        分析研究主题并生成包含子问题的研究计划。
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的研究状态，包含研究计划
        """
        topic = state["topic"]
        
        if not topic or not topic.strip():
            logger.warning("研究主题为空")
            state["errors"] = [*state.get("errors", []), "研究主题为空"]
            return state
        
        logger.info(f"开始为主题生成研究计划: {topic}")
        
        try:
            sub_questions = self._generate_sub_questions(topic)
            
            # 验证子问题数量
            if len(sub_questions) < self.min_questions:
                logger.warning(
                    f"生成的子问题数量 ({len(sub_questions)}) "
                    f"少于最小要求 ({self.min_questions})"
                )
            
            if len(sub_questions) > self.max_questions:
                logger.info(
                    f"截断子问题数量从 {len(sub_questions)} 到 {self.max_questions}"
                )
                sub_questions = sub_questions[:self.max_questions]
            
            state["research_plan"] = sub_questions
            state["messages"] = [
                *state.get("messages", []),
                f"已生成研究计划，包含 {len(sub_questions)} 个子问题"
            ]
            
            logger.info(f"成功生成研究计划，包含 {len(sub_questions)} 个子问题")
            
        except Exception as e:
            logger.error(f"生成研究计划失败: {e}")
            state["errors"] = [*state.get("errors", []), f"生成研究计划失败: {str(e)}"]
        
        return state
    
    def _generate_sub_questions(self, topic: str) -> List[SubQuestion]:
        """调用 LLM 生成子问题
        
        Args:
            topic: 研究主题
            
        Returns:
            List[SubQuestion]: 子问题列表
        """
        user_prompt = f"请为以下研究主题生成研究计划：\n\n{topic}"
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=2000,
        )
        
        content = response.choices[0].message.content
        return self._parse_response(content)
    
    def _parse_response(self, content: str) -> List[SubQuestion]:
        """解析 LLM 响应
        
        Args:
            content: LLM 响应内容
            
        Returns:
            List[SubQuestion]: 解析后的子问题列表
        """
        # 尝试提取 JSON
        json_match = re.search(r'\{[\s\S]*\}', content)
        if not json_match:
            raise ValueError("无法从响应中提取 JSON")
        
        json_str = json_match.group()
        data = json.loads(json_str)
        
        raw_questions = data.get("sub_questions", [])
        
        if not raw_questions:
            raise ValueError("响应中没有子问题")
        
        sub_questions = []
        for i, item in enumerate(raw_questions):
            question_text = item.get("question", "").strip()
            if not question_text:
                continue
            
            priority = item.get("priority", 5)
            # 确保优先级在有效范围内
            priority = max(1, min(10, int(priority)))
            
            sq = create_sub_question(
                id=f"q_{uuid.uuid4().hex[:8]}",
                question=question_text,
                priority=priority,
                status="pending",
            )
            sub_questions.append(sq)
        
        # 按优先级排序（高优先级在前）
        sub_questions.sort(key=lambda x: x["priority"], reverse=True)
        
        return sub_questions
    
    def is_topic_vague(self, topic: str) -> bool:
        """检查主题是否过于模糊
        
        Args:
            topic: 研究主题
            
        Returns:
            bool: 如果主题过于模糊返回 True
        """
        if not topic or len(topic.strip()) < 5:
            return True
        
        # 检查是否只包含非常通用的词
        vague_patterns = [
            r'^(什么|怎么|如何|为什么)$',
            r'^(研究|分析|了解|学习)$',
            r'^.{1,3}$',  # 太短
        ]
        
        topic_clean = topic.strip()
        for pattern in vague_patterns:
            if re.match(pattern, topic_clean):
                return True
        
        return False
    
    def generate_clarifying_questions(self, topic: str) -> List[str]:
        """为模糊主题生成澄清问题
        
        Args:
            topic: 研究主题
            
        Returns:
            List[str]: 澄清问题列表
        """
        clarifying_prompt = f"""用户提供了一个可能过于模糊的研究主题："{topic}"

请生成 2-3 个澄清问题，帮助用户明确他们的研究需求。
以 JSON 格式返回：{{"questions": ["问题1", "问题2"]}}"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个帮助用户明确研究需求的助手。"},
                    {"role": "user", "content": clarifying_prompt},
                ],
                temperature=0.7,
                max_tokens=500,
            )
            
            content = response.choices[0].message.content
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                data = json.loads(json_match.group())
                return data.get("questions", [])
        except Exception as e:
            logger.error(f"生成澄清问题失败: {e}")
        
        # 返回默认澄清问题
        return [
            "您希望研究这个主题的哪些具体方面？",
            "您的研究目的是什么？",
            "您希望了解哪个时间范围或地区的信息？",
        ]


def create_planner_node(config: Optional[Config] = None) -> PlannerNode:
    """创建 Planner 节点实例
    
    Args:
        config: 配置对象，如果为 None 则自动加载
        
    Returns:
        PlannerNode: Planner 节点实例
    """
    if config is None:
        config = get_config(validate=True)
    
    return PlannerNode(
        api_base=config.llm_api_base,
        api_key=config.llm_api_key,
        model=config.llm_model,
        min_questions=config.min_sub_questions,
        max_questions=config.max_sub_questions,
    )
