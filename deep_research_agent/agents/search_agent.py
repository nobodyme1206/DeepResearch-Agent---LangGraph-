"""Search Agent 模块 - 负责网络搜索和内容提取

集成 Tavily 搜索和网页内容提取工具，支持并行搜索能力。
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

from deep_research_agent.config import Config, get_config
from deep_research_agent.state import (
    ResearchState,
    SearchResult,
    SubQuestion,
)
from deep_research_agent.tools.search import TavilySearchTool, create_search_tool
from deep_research_agent.tools.web_fetch import WebFetchTool, create_web_fetch_tool

logger = logging.getLogger(__name__)

# 默认并行搜索数
DEFAULT_MAX_WORKERS = 3

# 搜索重试次数
MAX_SEARCH_RETRIES = 3


class SearchAgent:
    """Search Agent
    
    负责执行网络搜索和内容提取，支持并行搜索多个查询。
    
    Attributes:
        search_tool: Tavily 搜索工具
        web_fetch_tool: 网页内容提取工具
        max_workers: 最大并行工作线程数
    """
    
    def __init__(
        self,
        search_tool: TavilySearchTool,
        web_fetch_tool: Optional[WebFetchTool] = None,
        max_workers: int = DEFAULT_MAX_WORKERS,
    ):
        """初始化 Search Agent
        
        Args:
            search_tool: Tavily 搜索工具实例
            web_fetch_tool: 网页内容提取工具实例
            max_workers: 最大并行工作线程数
        """
        self.search_tool = search_tool
        self.web_fetch_tool = web_fetch_tool or create_web_fetch_tool()
        self.max_workers = max(1, max_workers)
    
    def search(self, state: ResearchState) -> ResearchState:
        """执行搜索任务
        
        根据当前研究计划中的子问题执行搜索。
        
        Args:
            state: 当前研究状态
            
        Returns:
            ResearchState: 更新后的研究状态，包含搜索结果
        """
        research_plan = state.get("research_plan", [])
        
        if not research_plan:
            logger.warning("研究计划为空，无法执行搜索")
            state["errors"] = [*state.get("errors", []), "研究计划为空"]
            return state
        
        # 获取待搜索的子问题
        pending_questions = [
            q for q in research_plan
            if q["status"] == "pending"
        ]
        
        if not pending_questions:
            logger.info("没有待搜索的子问题")
            state["messages"] = [*state.get("messages", []), "所有子问题已搜索完成"]
            return state
        
        logger.info(f"开始搜索 {len(pending_questions)} 个子问题")
        
        # 并行搜索
        all_results = self._parallel_search(pending_questions)
        
        # 更新状态
        state["search_results"] = [*state.get("search_results", []), *all_results]
        
        # 更新子问题状态
        for q in research_plan:
            if q["status"] == "pending":
                q["status"] = "searching"
        
        state["messages"] = [
            *state.get("messages", []),
            f"搜索完成，获得 {len(all_results)} 条结果"
        ]
        
        logger.info(f"搜索完成，共获得 {len(all_results)} 条结果")
        
        return state
    
    def _parallel_search(
        self,
        questions: List[SubQuestion],
    ) -> List[SearchResult]:
        """并行执行多个搜索查询
        
        Args:
            questions: 子问题列表
            
        Returns:
            List[SearchResult]: 所有搜索结果
        """
        all_results = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有搜索任务
            future_to_question = {
                executor.submit(self._search_with_retry, q["question"]): q
                for q in questions
            }
            
            # 收集结果
            for future in as_completed(future_to_question):
                question = future_to_question[future]
                try:
                    results = future.result()
                    all_results.extend(results)
                    logger.info(
                        f"子问题 '{question['question'][:30]}...' "
                        f"获得 {len(results)} 条结果"
                    )
                except Exception as e:
                    logger.error(
                        f"搜索子问题 '{question['question'][:30]}...' 失败: {e}"
                    )
        
        return all_results
    
    def _search_with_retry(
        self,
        query: str,
        max_retries: int = MAX_SEARCH_RETRIES,
    ) -> List[SearchResult]:
        """带重试的搜索
        
        如果搜索返回空结果，尝试重新构造查询并重试。
        
        Args:
            query: 搜索查询
            max_retries: 最大重试次数
            
        Returns:
            List[SearchResult]: 搜索结果列表
        """
        results = []
        current_query = query
        
        for attempt in range(max_retries):
            try:
                results = self.search_tool.search(current_query)
                
                if results:
                    return results
                
                # 如果没有结果，尝试简化查询
                logger.info(f"搜索 '{current_query}' 无结果，尝试重新构造查询")
                current_query = self._reformulate_query(current_query, attempt)
                
            except Exception as e:
                logger.warning(f"搜索尝试 {attempt + 1} 失败: {e}")
                if attempt == max_retries - 1:
                    raise
        
        return results
    
    def _reformulate_query(self, query: str, attempt: int) -> str:
        """重新构造搜索查询
        
        Args:
            query: 原始查询
            attempt: 当前尝试次数
            
        Returns:
            str: 重新构造的查询
        """
        # 简单的查询重构策略
        words = query.split()
        
        if attempt == 0 and len(words) > 5:
            # 第一次重试：取前5个词
            return " ".join(words[:5])
        elif attempt == 1 and len(words) > 3:
            # 第二次重试：取前3个词
            return " ".join(words[:3])
        else:
            # 保持原样
            return query
    
    def fetch_content(self, url: str) -> Optional[str]:
        """提取网页内容
        
        Args:
            url: 网页 URL
            
        Returns:
            Optional[str]: 提取的内容，失败时返回 None
        """
        return self.web_fetch_tool.fetch(url)
    
    def fetch_contents_for_results(
        self,
        state: ResearchState,
        max_fetch: int = 5,
    ) -> ResearchState:
        """为搜索结果提取网页内容
        
        Args:
            state: 当前研究状态
            max_fetch: 最大提取数量
            
        Returns:
            ResearchState: 更新后的研究状态
        """
        search_results = state.get("search_results", [])
        
        # 筛选需要提取内容的结果（按相关性排序，取前 max_fetch 个）
        results_to_fetch = [
            r for r in search_results
            if r.get("content") is None
        ]
        results_to_fetch.sort(key=lambda x: x["relevance_score"], reverse=True)
        results_to_fetch = results_to_fetch[:max_fetch]
        
        if not results_to_fetch:
            logger.info("没有需要提取内容的搜索结果")
            return state
        
        logger.info(f"开始提取 {len(results_to_fetch)} 个网页的内容")
        
        # 并行提取内容
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_result = {
                executor.submit(self.fetch_content, r["url"]): r
                for r in results_to_fetch
            }
            
            for future in as_completed(future_to_result):
                result = future_to_result[future]
                try:
                    content = future.result()
                    if content:
                        # 更新搜索结果中的内容
                        for sr in search_results:
                            if sr["url"] == result["url"]:
                                sr["content"] = content
                                break
                        logger.info(f"成功提取内容: {result['url'][:50]}...")
                except Exception as e:
                    logger.error(f"提取内容失败 {result['url']}: {e}")
        
        state["messages"] = [
            *state.get("messages", []),
            f"已提取 {len(results_to_fetch)} 个网页的内容"
        ]
        
        return state
    
    def search_single_query(self, query: str) -> List[SearchResult]:
        """执行单个搜索查询
        
        Args:
            query: 搜索查询
            
        Returns:
            List[SearchResult]: 搜索结果列表
        """
        return self._search_with_retry(query)


def create_search_agent(
    config: Optional[Config] = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> SearchAgent:
    """创建 Search Agent 实例
    
    Args:
        config: 配置对象，如果为 None 则自动加载
        max_workers: 最大并行工作线程数
        
    Returns:
        SearchAgent: Search Agent 实例
    """
    if config is None:
        config = get_config(validate=True)
    
    search_tool = create_search_tool(
        api_key=config.tavily_api_key,
        max_results=config.max_search_results,
    )
    
    web_fetch_tool = create_web_fetch_tool()
    
    return SearchAgent(
        search_tool=search_tool,
        web_fetch_tool=web_fetch_tool,
        max_workers=max_workers,
    )
