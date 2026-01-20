"""研究状态定义模块 - 定义 Agent 间传递的状态数据结构

本模块定义了 DeepResearch Agent 系统中使用的所有状态类型，
包括子问题、搜索结果、发现和完整的研究状态。

这些 TypedDict 类型用于在 LangGraph 工作流中的各 Agent 之间传递状态。
"""

from typing import List, Optional, Annotated
from typing_extensions import TypedDict
from operator import add


class SubQuestion(TypedDict):
    """研究子问题
    
    表示研究计划中的一个子问题，包含唯一标识、问题内容、优先级和状态。
    
    Attributes:
        id: 子问题的唯一标识符
        question: 子问题的具体内容
        priority: 优先级分数，数值越高优先级越高
        status: 当前状态，可选值: "pending", "searching", "analyzed", "complete"
    """
    id: str
    question: str
    priority: int
    status: str  # "pending", "searching", "analyzed", "complete"


class SearchResult(TypedDict):
    """搜索结果
    
    表示一条网络搜索结果，包含查询、标题、URL、摘要等信息。
    
    Attributes:
        query: 产生此结果的搜索查询
        title: 搜索结果的标题
        url: 搜索结果的 URL
        snippet: 搜索结果的摘要片段
        content: 可选的完整内容（网页提取后填充）
        relevance_score: 相关性分数，范围 0.0-1.0
    """
    query: str
    title: str
    url: str
    snippet: str
    content: Optional[str]
    relevance_score: float


class Finding(TypedDict):
    """研究发现
    
    表示从搜索结果中提取的一个关键发现。
    
    Attributes:
        content: 发现的具体内容
        source_urls: 支持此发现的来源 URL 列表
        confidence: 置信度分数，范围 0.0-1.0
    """
    content: str
    source_urls: List[str]
    confidence: float


class ResearchState(TypedDict):
    """研究状态
    
    在 LangGraph 工作流中各 Agent 之间传递的完整状态对象。
    使用 Annotated 类型支持状态的增量更新（通过 add 操作符）。
    
    Attributes:
        topic: 研究主题
        user_files: 用户提供的本地文件路径列表
        research_plan: 研究计划，包含子问题列表
        current_question_id: 当前正在处理的子问题 ID
        search_results: 搜索结果列表（支持增量添加）
        findings: 研究发现列表（支持增量添加）
        themes: 识别出的主题列表
        iteration: 当前迭代次数
        max_iterations: 最大迭代次数
        knowledge_gaps: 识别出的知识空白列表
        report: 生成的报告内容
        report_path: 报告保存路径
        messages: 执行过程中的消息列表（支持增量添加）
        errors: 执行过程中的错误列表（支持增量添加）
    """
    # 输入
    topic: str
    user_files: List[str]
    
    # 计划
    research_plan: List[SubQuestion]
    current_question_id: Optional[str]
    
    # 搜索结果（支持增量添加）
    search_results: Annotated[List[SearchResult], add]
    
    # 分析结果
    findings: Annotated[List[Finding], add]
    themes: List[str]
    
    # 迭代控制
    iteration: int
    max_iterations: int
    knowledge_gaps: List[str]
    
    # 输出
    report: Optional[str]
    report_path: Optional[str]
    
    # 元数据（支持增量添加）
    messages: Annotated[List[str], add]
    errors: Annotated[List[str], add]


# 状态字段的有效值常量
VALID_SUBQUESTION_STATUSES = ("pending", "searching", "analyzed", "complete")

# 置信度和相关性分数的有效范围
MIN_SCORE = 0.0
MAX_SCORE = 1.0


def create_initial_state(
    topic: str,
    user_files: Optional[List[str]] = None,
    max_iterations: int = 5,
) -> ResearchState:
    """创建初始研究状态
    
    Args:
        topic: 研究主题
        user_files: 用户提供的文件路径列表
        max_iterations: 最大迭代次数
        
    Returns:
        ResearchState: 初始化的研究状态对象
    """
    return ResearchState(
        topic=topic,
        user_files=user_files or [],
        research_plan=[],
        current_question_id=None,
        search_results=[],
        findings=[],
        themes=[],
        iteration=0,
        max_iterations=max_iterations,
        knowledge_gaps=[],
        report=None,
        report_path=None,
        messages=[],
        errors=[],
    )


def create_sub_question(
    id: str,
    question: str,
    priority: int = 0,
    status: str = "pending",
) -> SubQuestion:
    """创建子问题
    
    Args:
        id: 子问题唯一标识符
        question: 子问题内容
        priority: 优先级分数
        status: 初始状态
        
    Returns:
        SubQuestion: 子问题对象
        
    Raises:
        ValueError: 当状态值无效时
    """
    if status not in VALID_SUBQUESTION_STATUSES:
        raise ValueError(
            f"无效的状态值: {status}。有效值: {VALID_SUBQUESTION_STATUSES}"
        )
    
    return SubQuestion(
        id=id,
        question=question,
        priority=priority,
        status=status,
    )


def create_search_result(
    query: str,
    title: str,
    url: str,
    snippet: str,
    relevance_score: float,
    content: Optional[str] = None,
) -> SearchResult:
    """创建搜索结果
    
    Args:
        query: 搜索查询
        title: 结果标题
        url: 结果 URL
        snippet: 结果摘要
        relevance_score: 相关性分数 (0.0-1.0)
        content: 可选的完整内容
        
    Returns:
        SearchResult: 搜索结果对象
        
    Raises:
        ValueError: 当相关性分数超出有效范围时
    """
    if not (MIN_SCORE <= relevance_score <= MAX_SCORE):
        raise ValueError(
            f"相关性分数必须在 {MIN_SCORE} 到 {MAX_SCORE} 之间，"
            f"当前值: {relevance_score}"
        )
    
    return SearchResult(
        query=query,
        title=title,
        url=url,
        snippet=snippet,
        content=content,
        relevance_score=relevance_score,
    )


def create_finding(
    content: str,
    source_urls: List[str],
    confidence: float,
) -> Finding:
    """创建研究发现
    
    Args:
        content: 发现内容
        source_urls: 来源 URL 列表
        confidence: 置信度分数 (0.0-1.0)
        
    Returns:
        Finding: 研究发现对象
        
    Raises:
        ValueError: 当置信度分数超出有效范围时
    """
    if not (MIN_SCORE <= confidence <= MAX_SCORE):
        raise ValueError(
            f"置信度分数必须在 {MIN_SCORE} 到 {MAX_SCORE} 之间，"
            f"当前值: {confidence}"
        )
    
    return Finding(
        content=content,
        source_urls=source_urls,
        confidence=confidence,
    )


def validate_state(state: ResearchState) -> bool:
    """验证研究状态的完整性
    
    检查状态对象是否包含所有必需字段，以及字段值是否有效。
    
    Args:
        state: 要验证的研究状态
        
    Returns:
        bool: 状态有效返回 True
        
    Raises:
        ValueError: 当状态无效时
    """
    # 检查必需字段
    required_fields = [
        "topic", "user_files", "research_plan", "current_question_id",
        "search_results", "findings", "themes", "iteration", "max_iterations",
        "knowledge_gaps", "report", "report_path", "messages", "errors"
    ]
    
    for field in required_fields:
        if field not in state:
            raise ValueError(f"状态缺少必需字段: {field}")
    
    # 验证迭代次数
    if state["iteration"] < 0:
        raise ValueError(f"迭代次数不能为负数: {state['iteration']}")
    
    if state["max_iterations"] < 1:
        raise ValueError(f"最大迭代次数必须至少为 1: {state['max_iterations']}")
    
    # 验证子问题状态
    for sq in state["research_plan"]:
        if sq["status"] not in VALID_SUBQUESTION_STATUSES:
            raise ValueError(
                f"子问题 {sq['id']} 的状态无效: {sq['status']}"
            )
    
    # 验证搜索结果的相关性分数
    for sr in state["search_results"]:
        if not (MIN_SCORE <= sr["relevance_score"] <= MAX_SCORE):
            raise ValueError(
                f"搜索结果的相关性分数超出范围: {sr['relevance_score']}"
            )
    
    # 验证发现的置信度分数
    for f in state["findings"]:
        if not (MIN_SCORE <= f["confidence"] <= MAX_SCORE):
            raise ValueError(
                f"发现的置信度分数超出范围: {f['confidence']}"
            )
    
    return True
