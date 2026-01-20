"""Tavily 搜索工具模块 - 封装 Tavily API 调用

提供网络搜索功能，支持结果过滤和格式化。
"""

import logging
from typing import List, Optional

from tavily import TavilyClient

from deep_research_agent.state import SearchResult, create_search_result

logger = logging.getLogger(__name__)


class TavilySearchTool:
    """Tavily 搜索工具
    
    封装 Tavily API，提供网络搜索功能，支持结果过滤和格式化。
    
    Attributes:
        client: Tavily API 客户端
        max_results: 每次搜索返回的最大结果数
    """
    
    def __init__(
        self,
        api_key: str,
        max_results: int = 10,
    ):
        """初始化搜索工具
        
        Args:
            api_key: Tavily API 密钥
            max_results: 每次搜索返回的最大结果数，范围 1-10
        """
        self.client = TavilyClient(api_key=api_key)
        self.max_results = min(max(1, max_results), 10)
    
    def search(
        self,
        query: str,
        include_raw_content: bool = False,
        search_depth: str = "basic",
    ) -> List[SearchResult]:
        """执行搜索查询
        
        Args:
            query: 搜索查询字符串
            include_raw_content: 是否包含原始网页内容
            search_depth: 搜索深度，"basic" 或 "advanced"
            
        Returns:
            List[SearchResult]: 格式化的搜索结果列表
        """
        if not query or not query.strip():
            logger.warning("搜索查询为空")
            return []
        
        try:
            response = self.client.search(
                query=query.strip(),
                max_results=self.max_results,
                include_raw_content=include_raw_content,
                search_depth=search_depth,
            )
            
            results = self._format_results(query, response)
            filtered_results = self._filter_results(results)
            
            logger.info(f"搜索 '{query}' 返回 {len(filtered_results)} 条结果")
            return filtered_results
            
        except Exception as e:
            logger.error(f"搜索失败: {e}")
            raise
    
    def _format_results(
        self,
        query: str,
        response: dict,
    ) -> List[SearchResult]:
        """格式化 Tavily API 响应为 SearchResult 列表
        
        Args:
            query: 原始搜索查询
            response: Tavily API 响应
            
        Returns:
            List[SearchResult]: 格式化的搜索结果列表
        """
        results = []
        raw_results = response.get("results", [])
        
        for item in raw_results:
            title = item.get("title", "")
            url = item.get("url", "")
            snippet = item.get("content", "")
            raw_content = item.get("raw_content")
            score = item.get("score", 0.5)
            
            # 确保分数在有效范围内
            relevance_score = max(0.0, min(1.0, float(score)))
            
            result = create_search_result(
                query=query,
                title=title,
                url=url,
                snippet=snippet,
                relevance_score=relevance_score,
                content=raw_content,
            )
            results.append(result)
        
        return results
    
    def _filter_results(
        self,
        results: List[SearchResult],
        min_relevance: float = 0.3,
    ) -> List[SearchResult]:
        """过滤低质量搜索结果
        
        Args:
            results: 原始搜索结果列表
            min_relevance: 最低相关性分数阈值
            
        Returns:
            List[SearchResult]: 过滤后的搜索结果列表
        """
        filtered = []
        
        for result in results:
            # 过滤掉缺少必要字段的结果
            if not result["title"] or not result["url"]:
                logger.debug(f"过滤掉缺少标题或URL的结果")
                continue
            
            # 过滤掉相关性过低的结果
            if result["relevance_score"] < min_relevance:
                logger.debug(
                    f"过滤掉低相关性结果: {result['title']} "
                    f"(score={result['relevance_score']})"
                )
                continue
            
            filtered.append(result)
        
        return filtered


def create_search_tool(
    api_key: str,
    max_results: int = 10,
) -> TavilySearchTool:
    """创建搜索工具实例
    
    Args:
        api_key: Tavily API 密钥
        max_results: 每次搜索返回的最大结果数
        
    Returns:
        TavilySearchTool: 搜索工具实例
    """
    return TavilySearchTool(api_key=api_key, max_results=max_results)
