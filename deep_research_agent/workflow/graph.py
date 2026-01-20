"""LangGraph 工作流图模块 - 构建完整的研究工作流

定义节点、边和条件路由，实现完整的深度研究工作流。
实现 Requirements 7.1, 8.1, 8.2, 8.3, 8.4 的工作流功能。
"""

import logging
from typing import Literal, Optional, Callable

from langgraph.graph import StateGraph, END

from deep_research_agent.config import Config, get_config
from deep_research_agent.state import ResearchState, create_initial_state
from deep_research_agent.agents.planner import PlannerNode, create_planner_node
from deep_research_agent.agents.search_agent import SearchAgent, create_search_agent
from deep_research_agent.agents.analyzer import AnalyzerAgent, create_analyzer_agent
from deep_research_agent.agents.writer import WriterAgent, create_writer_agent
from deep_research_agent.workflow.supervisor import SupervisorNode, create_supervisor_node
from deep_research_agent.workflow.evaluator import EvaluatorNode, create_evaluator_node

logger = logging.getLogger(__name__)

# 节点名称常量
NODE_PLANNER = "planner"
NODE_SEARCH = "search"
NODE_ANALYZE = "analyze"
NODE_EVALUATE = "evaluate"
NODE_WRITE = "write"
NODE_SUPERVISOR = "supervisor"


class ResearchWorkflow:
    """研究工作流
    
    封装完整的 LangGraph 工作流，协调各 Agent 执行深度研究任务。
    
    Attributes:
        config: 配置对象
        planner: Planner 节点
        search_agent: Search Agent
        analyzer: Analyzer Agent
        writer: Writer Agent
        supervisor: Supervisor 节点
        evaluator: Evaluator 节点
        graph: 编译后的 StateGraph
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        use_llm_routing: bool = False,
    ):
        """初始化研究工作流
        
        Args:
            config: 配置对象，如果为 None 则自动加载
            use_llm_routing: 是否使用 LLM 进行路由决策
        """
        self.config = config
        self.use_llm_routing = use_llm_routing
        
        # 延迟初始化组件
        self._planner: Optional[PlannerNode] = None
        self._search_agent: Optional[SearchAgent] = None
        self._analyzer: Optional[AnalyzerAgent] = None
        self._writer: Optional[WriterAgent] = None
        self._supervisor: Optional[SupervisorNode] = None
        self._evaluator: Optional[EvaluatorNode] = None
        self._graph = None
    
    @property
    def planner(self) -> PlannerNode:
        """获取 Planner 节点（延迟初始化）"""
        if self._planner is None:
            self._planner = create_planner_node(self.config)
        return self._planner
    
    @property
    def search_agent(self) -> SearchAgent:
        """获取 Search Agent（延迟初始化）"""
        if self._search_agent is None:
            self._search_agent = create_search_agent(self.config)
        return self._search_agent
    
    @property
    def analyzer(self) -> AnalyzerAgent:
        """获取 Analyzer Agent（延迟初始化）"""
        if self._analyzer is None:
            self._analyzer = create_analyzer_agent(self.config)
        return self._analyzer
    
    @property
    def writer(self) -> WriterAgent:
        """获取 Writer Agent（延迟初始化）"""
        if self._writer is None:
            self._writer = create_writer_agent(self.config)
        return self._writer
    
    @property
    def supervisor(self) -> SupervisorNode:
        """获取 Supervisor 节点（延迟初始化）"""
        if self._supervisor is None:
            self._supervisor = create_supervisor_node(
                self.config,
                use_llm=self.use_llm_routing,
            )
        return self._supervisor
    
    @property
    def evaluator(self) -> EvaluatorNode:
        """获取 Evaluator 节点（延迟初始化）"""
        if self._evaluator is None:
            self._evaluator = create_evaluator_node(
                self.config,
                use_llm=False,
            )
        return self._evaluator
    
    @property
    def graph(self):
        """获取编译后的工作流图（延迟构建）"""
        if self._graph is None:
            self._graph = self._build_graph()
        return self._graph
    
    def _build_graph(self):
        """构建 LangGraph 工作流图
        
        Returns:
            编译后的 StateGraph
        """
        # 创建 StateGraph
        workflow = StateGraph(ResearchState)
        
        # 添加节点
        workflow.add_node(NODE_PLANNER, self._planner_node)
        workflow.add_node(NODE_SEARCH, self._search_node)
        workflow.add_node(NODE_ANALYZE, self._analyze_node)
        workflow.add_node(NODE_EVALUATE, self._evaluate_node)
        workflow.add_node(NODE_WRITE, self._write_node)
        
        # 设置入口点
        workflow.set_entry_point(NODE_PLANNER)
        
        # 添加边
        # Planner -> Supervisor 路由
        workflow.add_conditional_edges(
            NODE_PLANNER,
            self._route_after_planner,
            {
                "search": NODE_SEARCH,
                "end": END,
            }
        )
        
        # Search -> Analyze
        workflow.add_edge(NODE_SEARCH, NODE_ANALYZE)
        
        # Analyze -> Evaluate
        workflow.add_edge(NODE_ANALYZE, NODE_EVALUATE)
        
        # Evaluate -> 条件路由
        workflow.add_conditional_edges(
            NODE_EVALUATE,
            self._route_after_evaluate,
            {
                "search": NODE_SEARCH,
                "write": NODE_WRITE,
                "end": END,
            }
        )
        
        # Write -> END
        workflow.add_edge(NODE_WRITE, END)
        
        # 编译图
        return workflow.compile()
    
    def _planner_node(self, state: ResearchState) -> ResearchState:
        """Planner 节点处理函数
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的状态
        """
        logger.info("执行 Planner 节点")
        return self.planner.plan(state)
    
    def _search_node(self, state: ResearchState) -> ResearchState:
        """Search 节点处理函数
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的状态
        """
        logger.info("执行 Search 节点")
        # 执行搜索
        state = self.search_agent.search(state)
        # 提取内容
        state = self.search_agent.fetch_contents_for_results(state)
        return state
    
    def _analyze_node(self, state: ResearchState) -> ResearchState:
        """Analyze 节点处理函数
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的状态
        """
        logger.info("执行 Analyze 节点")
        # 分析搜索结果
        state = self.analyzer.analyze(state)
        # 综合信息
        state = self.analyzer.synthesize(state)
        return state
    
    def _evaluate_node(self, state: ResearchState) -> ResearchState:
        """Evaluate 节点处理函数
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的状态
        """
        logger.info("执行 Evaluate 节点")
        return self.evaluator.evaluate(state)
    
    def _write_node(self, state: ResearchState) -> ResearchState:
        """Write 节点处理函数
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的状态
        """
        logger.info("执行 Write 节点")
        return self.writer.write_and_save(state)
    
    def _route_after_planner(
        self,
        state: ResearchState,
    ) -> Literal["search", "end"]:
        """Planner 后的路由决策
        
        Args:
            state: 当前研究状态
            
        Returns:
            下一个节点名称
        """
        research_plan = state.get("research_plan", [])
        
        if not research_plan:
            logger.warning("研究计划为空，结束流程")
            return "end"
        
        return "search"
    
    def _route_after_evaluate(
        self,
        state: ResearchState,
    ) -> Literal["search", "write", "end"]:
        """Evaluate 后的路由决策
        
        Args:
            state: 当前研究状态
            
        Returns:
            下一个节点名称
        """
        # 使用 Supervisor 进行路由决策
        route = self.supervisor.route(state)
        
        # 映射路由结果
        if route == "search":
            return "search"
        elif route == "write":
            return "write"
        elif route == "analyze":
            # 如果需要分析，先搜索
            return "search"
        else:
            return "end"
    
    def run(
        self,
        topic: str,
        user_files: Optional[list] = None,
        max_iterations: int = 5,
    ) -> ResearchState:
        """运行研究工作流
        
        Args:
            topic: 研究主题
            user_files: 用户提供的文件列表
            max_iterations: 最大迭代次数
            
        Returns:
            ResearchState: 最终研究状态
        """
        logger.info(f"开始研究: {topic}")
        
        # 创建初始状态
        initial_state = create_initial_state(
            topic=topic,
            user_files=user_files,
            max_iterations=max_iterations,
        )
        
        # 运行工作流
        final_state = self.graph.invoke(initial_state)
        
        logger.info("研究完成")
        return final_state
    
    async def arun(
        self,
        topic: str,
        user_files: Optional[list] = None,
        max_iterations: int = 5,
    ) -> ResearchState:
        """异步运行研究工作流
        
        Args:
            topic: 研究主题
            user_files: 用户提供的文件列表
            max_iterations: 最大迭代次数
            
        Returns:
            ResearchState: 最终研究状态
        """
        logger.info(f"开始异步研究: {topic}")
        
        # 创建初始状态
        initial_state = create_initial_state(
            topic=topic,
            user_files=user_files,
            max_iterations=max_iterations,
        )
        
        # 异步运行工作流
        final_state = await self.graph.ainvoke(initial_state)
        
        logger.info("异步研究完成")
        return final_state
    
    def stream(
        self,
        topic: str,
        user_files: Optional[list] = None,
        max_iterations: int = 5,
    ):
        """流式运行研究工作流
        
        Args:
            topic: 研究主题
            user_files: 用户提供的文件列表
            max_iterations: 最大迭代次数
            
        Yields:
            每个节点执行后的状态更新
        """
        logger.info(f"开始流式研究: {topic}")
        
        # 创建初始状态
        initial_state = create_initial_state(
            topic=topic,
            user_files=user_files,
            max_iterations=max_iterations,
        )
        
        # 流式运行工作流
        for state_update in self.graph.stream(initial_state):
            yield state_update
        
        logger.info("流式研究完成")


def create_research_workflow(
    config: Optional[Config] = None,
    use_llm_routing: bool = False,
) -> ResearchWorkflow:
    """创建研究工作流实例
    
    Args:
        config: 配置对象，如果为 None 则自动加载
        use_llm_routing: 是否使用 LLM 进行路由决策
        
    Returns:
        ResearchWorkflow: 研究工作流实例
    """
    if config is None:
        config = get_config(validate=True)
    
    return ResearchWorkflow(
        config=config,
        use_llm_routing=use_llm_routing,
    )


# 简化的工作流构建函数（用于测试或简单场景）
def build_simple_graph(
    planner_fn: Callable[[ResearchState], ResearchState],
    search_fn: Callable[[ResearchState], ResearchState],
    analyze_fn: Callable[[ResearchState], ResearchState],
    evaluate_fn: Callable[[ResearchState], ResearchState],
    write_fn: Callable[[ResearchState], ResearchState],
    route_fn: Callable[[ResearchState], str],
):
    """构建简化的工作流图
    
    用于测试或自定义场景，允许注入自定义的节点函数。
    
    Args:
        planner_fn: Planner 节点函数
        search_fn: Search 节点函数
        analyze_fn: Analyze 节点函数
        evaluate_fn: Evaluate 节点函数
        write_fn: Write 节点函数
        route_fn: 路由函数
        
    Returns:
        编译后的 StateGraph
    """
    workflow = StateGraph(ResearchState)
    
    # 添加节点
    workflow.add_node(NODE_PLANNER, planner_fn)
    workflow.add_node(NODE_SEARCH, search_fn)
    workflow.add_node(NODE_ANALYZE, analyze_fn)
    workflow.add_node(NODE_EVALUATE, evaluate_fn)
    workflow.add_node(NODE_WRITE, write_fn)
    
    # 设置入口点
    workflow.set_entry_point(NODE_PLANNER)
    
    # 添加边
    def route_after_planner(state: ResearchState) -> str:
        if not state.get("research_plan"):
            return "end"
        return "search"
    
    workflow.add_conditional_edges(
        NODE_PLANNER,
        route_after_planner,
        {
            "search": NODE_SEARCH,
            "end": END,
        }
    )
    
    workflow.add_edge(NODE_SEARCH, NODE_ANALYZE)
    workflow.add_edge(NODE_ANALYZE, NODE_EVALUATE)
    
    def route_after_evaluate(state: ResearchState) -> str:
        route = route_fn(state)
        if route in ("search", "write"):
            return route
        return "end"
    
    workflow.add_conditional_edges(
        NODE_EVALUATE,
        route_after_evaluate,
        {
            "search": NODE_SEARCH,
            "write": NODE_WRITE,
            "end": END,
        }
    )
    
    workflow.add_edge(NODE_WRITE, END)
    
    return workflow.compile()
