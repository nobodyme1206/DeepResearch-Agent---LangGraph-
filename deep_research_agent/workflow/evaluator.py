"""Evaluator 节点模块 - 研究完整性评估和迭代控制

负责评估研究的完整性，决定是否需要继续迭代。
实现 Requirements 8.1, 8.2 的迭代研究能力。
"""

import logging
from typing import Optional, Tuple

from openai import OpenAI

from deep_research_agent.config import Config, get_config
from deep_research_agent.state import ResearchState

logger = logging.getLogger(__name__)

# 默认最大迭代次数
DEFAULT_MAX_ITERATIONS = 5

# 完整性评估阈值
COMPLETENESS_THRESHOLD = 0.7

# Evaluator 系统提示词
EVALUATOR_SYSTEM_PROMPT = """你是一个研究完整性评估专家。根据当前研究状态，评估研究的完整性并决定是否需要继续迭代。

评估标准：
1. 子问题覆盖率：已分析的子问题占总数的比例
2. 发现质量：发现的数量和置信度
3. 知识空白：是否存在明显的知识空白
4. 主题覆盖：是否覆盖了研究主题的主要方面

请返回 JSON 格式：
{
    "completeness_score": 0.0-1.0,
    "should_continue": true/false,
    "reason": "评估理由",
    "suggested_focus": "如果继续，建议关注的方向"
}"""


class EvaluatorNode:
    """Evaluator 节点
    
    评估研究的完整性，控制迭代流程。
    
    Attributes:
        client: OpenAI 兼容的 API 客户端（可选）
        model: 使用的模型名称
        use_llm: 是否使用 LLM 进行评估
        completeness_threshold: 完整性阈值
    """
    
    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        use_llm: bool = False,
        completeness_threshold: float = COMPLETENESS_THRESHOLD,
    ):
        """初始化 Evaluator 节点
        
        Args:
            api_base: API 基础 URL
            api_key: API 密钥
            model: 模型名称
            use_llm: 是否使用 LLM 进行评估
            completeness_threshold: 完整性阈值
        """
        self.use_llm = use_llm
        self.client = None
        self.model = model
        self.completeness_threshold = completeness_threshold
        
        if use_llm and api_base and api_key:
            self.client = OpenAI(
                base_url=api_base,
                api_key=api_key,
            )
    
    def evaluate(self, state: ResearchState) -> ResearchState:
        """评估研究完整性并更新迭代状态
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的研究状态
        """
        # 增加迭代计数
        current_iteration = state.get("iteration", 0)
        max_iterations = state.get("max_iterations", DEFAULT_MAX_ITERATIONS)
        
        # 强制执行迭代上限（Property 8: Iteration Bound）
        new_iteration = min(current_iteration + 1, max_iterations)
        state["iteration"] = new_iteration
        
        logger.info(f"评估研究完整性，当前迭代: {new_iteration}/{max_iterations}")
        
        # 计算完整性分数
        completeness_score = self._calculate_completeness(state)
        
        # 决定是否继续迭代
        should_continue = self._should_continue_iteration(
            state, completeness_score, new_iteration, max_iterations
        )
        
        # 更新状态消息
        status_msg = (
            f"迭代 {new_iteration}/{max_iterations}，"
            f"完整性分数: {completeness_score:.2f}，"
            f"{'继续迭代' if should_continue else '准备生成报告'}"
        )
        state["messages"] = [*state.get("messages", []), status_msg]
        
        logger.info(status_msg)
        
        # 如果需要继续迭代，识别知识空白
        if should_continue:
            gaps = self._identify_knowledge_gaps(state)
            if gaps:
                # 合并新的知识空白
                existing_gaps = state.get("knowledge_gaps", [])
                state["knowledge_gaps"] = list(set(existing_gaps + gaps))
        else:
            # 清空知识空白，表示研究完成
            state["knowledge_gaps"] = []
        
        return state
    
    def _calculate_completeness(self, state: ResearchState) -> float:
        """计算研究完整性分数
        
        Args:
            state: 当前研究状态
            
        Returns:
            float: 完整性分数 (0.0-1.0)
        """
        scores = []
        
        # 1. 子问题覆盖率
        research_plan = state.get("research_plan", [])
        if research_plan:
            analyzed = len([q for q in research_plan if q["status"] in ("analyzed", "complete")])
            coverage = analyzed / len(research_plan)
            scores.append(coverage)
        else:
            scores.append(0.0)
        
        # 2. 发现数量和质量
        findings = state.get("findings", [])
        if findings:
            # 发现数量分数（最多10个发现得满分）
            quantity_score = min(len(findings) / 10, 1.0)
            
            # 平均置信度
            avg_confidence = sum(f["confidence"] for f in findings) / len(findings)
            
            findings_score = (quantity_score + avg_confidence) / 2
            scores.append(findings_score)
        else:
            scores.append(0.0)
        
        # 3. 主题覆盖
        themes = state.get("themes", [])
        if themes:
            # 主题数量分数（最多5个主题得满分）
            themes_score = min(len(themes) / 5, 1.0)
            scores.append(themes_score)
        else:
            scores.append(0.0)
        
        # 4. 知识空白惩罚
        knowledge_gaps = state.get("knowledge_gaps", [])
        if knowledge_gaps:
            # 知识空白越多，分数越低
            gap_penalty = max(0, 1 - len(knowledge_gaps) * 0.1)
            scores.append(gap_penalty)
        else:
            scores.append(1.0)
        
        # 计算加权平均
        if scores:
            return sum(scores) / len(scores)
        return 0.0
    
    def _should_continue_iteration(
        self,
        state: ResearchState,
        completeness_score: float,
        current_iteration: int,
        max_iterations: int,
    ) -> bool:
        """决定是否继续迭代
        
        Args:
            state: 当前研究状态
            completeness_score: 完整性分数
            current_iteration: 当前迭代次数
            max_iterations: 最大迭代次数
            
        Returns:
            bool: 是否继续迭代
        """
        # 强制执行迭代上限（Property 8）
        if current_iteration >= max_iterations:
            logger.info(f"已达到最大迭代次数 {max_iterations}，停止迭代")
            return False
        
        # 如果完整性分数足够高，停止迭代
        if completeness_score >= self.completeness_threshold:
            logger.info(
                f"完整性分数 {completeness_score:.2f} >= "
                f"阈值 {self.completeness_threshold}，停止迭代"
            )
            return False
        
        # 如果没有知识空白，停止迭代
        knowledge_gaps = state.get("knowledge_gaps", [])
        if not knowledge_gaps:
            logger.info("没有知识空白，停止迭代")
            return False
        
        # 如果没有发现且已经搜索过，可能需要停止
        findings = state.get("findings", [])
        search_results = state.get("search_results", [])
        if not findings and search_results:
            logger.info("有搜索结果但没有发现，可能需要分析")
            return True
        
        # 继续迭代
        return True
    
    def _identify_knowledge_gaps(self, state: ResearchState) -> list:
        """识别知识空白
        
        Args:
            state: 当前研究状态
            
        Returns:
            list: 知识空白列表
        """
        gaps = []
        
        research_plan = state.get("research_plan", [])
        findings = state.get("findings", [])
        
        # 检查未完成的子问题
        for question in research_plan:
            if question["status"] == "pending":
                gaps.append(f"未研究: {question['question']}")
        
        # 检查低置信度的发现
        low_confidence_findings = [
            f for f in findings
            if f["confidence"] < 0.5
        ]
        if low_confidence_findings:
            gaps.append(f"有 {len(low_confidence_findings)} 个低置信度发现需要验证")
        
        # 使用已有的知识空白
        existing_gaps = state.get("knowledge_gaps", [])
        gaps.extend(existing_gaps)
        
        return list(set(gaps))  # 去重
    
    def check_iteration_bound(self, state: ResearchState) -> bool:
        """检查是否超过迭代上限
        
        Property 8: Iteration Bound - 确保迭代次数不超过最大值
        
        Args:
            state: 当前研究状态
            
        Returns:
            bool: 如果在边界内返回 True
        """
        iteration = state.get("iteration", 0)
        max_iterations = state.get("max_iterations", DEFAULT_MAX_ITERATIONS)
        
        return iteration <= max_iterations
    
    def get_evaluation_summary(self, state: ResearchState) -> dict:
        """获取评估摘要
        
        Args:
            state: 当前研究状态
            
        Returns:
            dict: 评估摘要
        """
        completeness_score = self._calculate_completeness(state)
        iteration = state.get("iteration", 0)
        max_iterations = state.get("max_iterations", DEFAULT_MAX_ITERATIONS)
        
        research_plan = state.get("research_plan", [])
        pending = len([q for q in research_plan if q["status"] == "pending"])
        analyzed = len([q for q in research_plan if q["status"] in ("analyzed", "complete")])
        
        return {
            "completeness_score": completeness_score,
            "iteration": iteration,
            "max_iterations": max_iterations,
            "within_bound": iteration <= max_iterations,
            "questions_total": len(research_plan),
            "questions_pending": pending,
            "questions_analyzed": analyzed,
            "findings_count": len(state.get("findings", [])),
            "themes_count": len(state.get("themes", [])),
            "knowledge_gaps_count": len(state.get("knowledge_gaps", [])),
        }


def create_evaluator_node(
    config: Optional[Config] = None,
    use_llm: bool = False,
    completeness_threshold: float = COMPLETENESS_THRESHOLD,
) -> EvaluatorNode:
    """创建 Evaluator 节点实例
    
    Args:
        config: 配置对象
        use_llm: 是否使用 LLM 进行评估
        completeness_threshold: 完整性阈值
        
    Returns:
        EvaluatorNode: Evaluator 节点实例
    """
    if use_llm:
        if config is None:
            config = get_config(validate=True)
        
        return EvaluatorNode(
            api_base=config.llm_api_base,
            api_key=config.llm_api_key,
            model=config.llm_model,
            use_llm=True,
            completeness_threshold=completeness_threshold,
        )
    
    return EvaluatorNode(
        use_llm=False,
        completeness_threshold=completeness_threshold,
    )
