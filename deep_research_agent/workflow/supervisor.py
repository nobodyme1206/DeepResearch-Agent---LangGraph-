"""Supervisor 路由节点模块 - 协调各 Agent 的路由决策

负责根据当前研究状态决定下一步执行哪个 Agent。
实现 Requirements 7.1, 7.3 的 Agent 协调和输出验证功能。
"""

import logging
from typing import Literal, Optional

from openai import OpenAI

from deep_research_agent.config import Config, get_config
from deep_research_agent.state import ResearchState

logger = logging.getLogger(__name__)

# 路由目标类型
RouteTarget = Literal["search", "analyze", "write", "end"]

# Supervisor 系统提示词
SUPERVISOR_SYSTEM_PROMPT = """你是一个研究流程协调器。根据当前研究状态，决定下一步应该执行哪个操作。

可选操作：
- search: 执行搜索，获取更多信息
- analyze: 分析已收集的信息
- write: 生成最终报告
- end: 结束研究流程

决策规则：
1. 如果没有搜索结果，选择 "search"
2. 如果有搜索结果但没有分析，选择 "analyze"
3. 如果分析完成且没有知识空白或已达到最大迭代次数，选择 "write"
4. 如果有知识空白且未达到最大迭代次数，选择 "search"
5. 如果报告已生成，选择 "end"

只返回一个词：search、analyze、write 或 end"""


class SupervisorNode:
    """Supervisor 路由节点
    
    协调各 Agent 的执行顺序，根据当前状态决定下一步操作。
    
    Attributes:
        client: OpenAI 兼容的 API 客户端（可选，用于复杂决策）
        model: 使用的模型名称
        use_llm: 是否使用 LLM 进行路由决策
    """
    
    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        use_llm: bool = False,
    ):
        """初始化 Supervisor 节点
        
        Args:
            api_base: API 基础 URL（use_llm=True 时需要）
            api_key: API 密钥（use_llm=True 时需要）
            model: 模型名称（use_llm=True 时需要）
            use_llm: 是否使用 LLM 进行路由决策
        """
        self.use_llm = use_llm
        self.client = None
        self.model = model
        
        if use_llm and api_base and api_key:
            self.client = OpenAI(
                base_url=api_base,
                api_key=api_key,
            )
    
    def route(self, state: ResearchState) -> RouteTarget:
        """决定下一步执行哪个 Agent
        
        根据当前研究状态，使用规则或 LLM 决定下一步操作。
        
        Args:
            state: 当前研究状态
            
        Returns:
            RouteTarget: 下一步操作目标
        """
        # 首先验证上一步的输出
        if not self._validate_previous_output(state):
            logger.warning("上一步输出验证失败，可能需要重试")
        
        # 使用规则进行路由决策
        route_target = self._rule_based_route(state)
        
        logger.info(f"Supervisor 路由决策: {route_target}")
        state["messages"] = [
            *state.get("messages", []),
            f"路由决策: {route_target}"
        ]
        
        return route_target
    
    def _rule_based_route(self, state: ResearchState) -> RouteTarget:
        """基于规则的路由决策
        
        Args:
            state: 当前研究状态
            
        Returns:
            RouteTarget: 下一步操作目标
        """
        research_plan = state.get("research_plan", [])
        search_results = state.get("search_results", [])
        findings = state.get("findings", [])
        report = state.get("report")
        iteration = state.get("iteration", 0)
        max_iterations = state.get("max_iterations", 5)
        knowledge_gaps = state.get("knowledge_gaps", [])
        
        # 1. 如果报告已生成，结束流程
        if report:
            logger.info("报告已生成，结束流程")
            return "end"
        
        # 2. 如果没有研究计划，这是异常状态
        if not research_plan:
            logger.warning("没有研究计划，无法继续")
            return "end"
        
        # 3. 检查是否有待搜索的子问题
        pending_questions = [q for q in research_plan if q["status"] == "pending"]
        searching_questions = [q for q in research_plan if q["status"] == "searching"]
        analyzed_questions = [q for q in research_plan if q["status"] == "analyzed"]
        
        # 4. 如果没有搜索结果且有待搜索的问题，执行搜索
        if not search_results and pending_questions:
            logger.info("没有搜索结果，开始搜索")
            return "search"
        
        # 5. 如果有搜索中的问题但没有分析结果，执行分析
        if searching_questions and not findings:
            logger.info("有搜索结果待分析")
            return "analyze"
        
        # 6. 如果有搜索结果但没有分析，执行分析
        if search_results and not findings:
            logger.info("有搜索结果，开始分析")
            return "analyze"
        
        # 7. 检查是否需要继续迭代
        if findings:
            # 如果有知识空白且未达到最大迭代次数，继续搜索
            if knowledge_gaps and iteration < max_iterations:
                logger.info(
                    f"发现 {len(knowledge_gaps)} 个知识空白，"
                    f"当前迭代 {iteration}/{max_iterations}，继续搜索"
                )
                return "search"
            
            # 否则生成报告
            logger.info("分析完成，开始生成报告")
            return "write"
        
        # 8. 默认情况：如果有待搜索的问题，搜索；否则结束
        if pending_questions:
            return "search"
        
        return "end"
    
    def _validate_previous_output(self, state: ResearchState) -> bool:
        """验证上一步 Agent 的输出
        
        检查状态对象的完整性和有效性。
        
        Args:
            state: 当前研究状态
            
        Returns:
            bool: 验证通过返回 True
        """
        # 检查必需字段是否存在
        required_fields = ["topic", "research_plan", "iteration", "max_iterations"]
        
        for field in required_fields:
            if field not in state:
                logger.error(f"状态缺少必需字段: {field}")
                return False
        
        # 验证迭代次数
        if state.get("iteration", 0) < 0:
            logger.error("迭代次数不能为负数")
            return False
        
        # 验证搜索结果的完整性
        for result in state.get("search_results", []):
            if not all(k in result for k in ["title", "url", "snippet"]):
                logger.warning("搜索结果缺少必需字段")
                return False
        
        # 验证发现的完整性
        for finding in state.get("findings", []):
            if not all(k in finding for k in ["content", "source_urls", "confidence"]):
                logger.warning("发现缺少必需字段")
                return False
            
            # 验证置信度范围
            if not (0.0 <= finding["confidence"] <= 1.0):
                logger.warning(f"发现的置信度超出范围: {finding['confidence']}")
                return False
        
        return True
    
    def _llm_based_route(self, state: ResearchState) -> RouteTarget:
        """基于 LLM 的路由决策（备用方法）
        
        Args:
            state: 当前研究状态
            
        Returns:
            RouteTarget: 下一步操作目标
        """
        if not self.client:
            logger.warning("LLM 客户端未配置，回退到规则路由")
            return self._rule_based_route(state)
        
        # 构建状态摘要
        state_summary = self._summarize_state(state)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT},
                    {"role": "user", "content": state_summary},
                ],
                temperature=0.1,
                max_tokens=10,
            )
            
            decision = response.choices[0].message.content.strip().lower()
            
            if decision in ("search", "analyze", "write", "end"):
                return decision
            else:
                logger.warning(f"LLM 返回无效决策: {decision}，回退到规则路由")
                return self._rule_based_route(state)
                
        except Exception as e:
            logger.error(f"LLM 路由决策失败: {e}，回退到规则路由")
            return self._rule_based_route(state)
    
    def _summarize_state(self, state: ResearchState) -> str:
        """生成状态摘要用于 LLM 决策
        
        Args:
            state: 当前研究状态
            
        Returns:
            str: 状态摘要
        """
        research_plan = state.get("research_plan", [])
        pending = len([q for q in research_plan if q["status"] == "pending"])
        searching = len([q for q in research_plan if q["status"] == "searching"])
        analyzed = len([q for q in research_plan if q["status"] == "analyzed"])
        
        return f"""当前研究状态：
- 研究主题: {state.get('topic', '未知')}
- 子问题总数: {len(research_plan)}
- 待搜索: {pending}, 搜索中: {searching}, 已分析: {analyzed}
- 搜索结果数: {len(state.get('search_results', []))}
- 发现数: {len(state.get('findings', []))}
- 知识空白数: {len(state.get('knowledge_gaps', []))}
- 当前迭代: {state.get('iteration', 0)}/{state.get('max_iterations', 5)}
- 报告状态: {'已生成' if state.get('report') else '未生成'}

请决定下一步操作。"""


def create_supervisor_node(
    config: Optional[Config] = None,
    use_llm: bool = False,
) -> SupervisorNode:
    """创建 Supervisor 节点实例
    
    Args:
        config: 配置对象，如果为 None 则自动加载
        use_llm: 是否使用 LLM 进行路由决策
        
    Returns:
        SupervisorNode: Supervisor 节点实例
    """
    if use_llm:
        if config is None:
            config = get_config(validate=True)
        
        return SupervisorNode(
            api_base=config.llm_api_base,
            api_key=config.llm_api_key,
            model=config.llm_model,
            use_llm=True,
        )
    
    return SupervisorNode(use_llm=False)
