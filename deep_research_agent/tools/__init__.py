"""工具模块 - 包含搜索、网页提取、文件读取等工具

提供 DeepResearch Agent 所需的各种工具：
- TavilySearchTool: Tavily API 搜索工具
- WebFetchTool: 网页内容提取工具
- FileReaderTool: 文件读取工具
"""

from deep_research_agent.tools.search import (
    TavilySearchTool,
    create_search_tool,
)
from deep_research_agent.tools.web_fetch import (
    WebFetchTool,
    create_web_fetch_tool,
    CONTENT_LENGTH_THRESHOLD,
    MIN_KEY_POINTS,
)
from deep_research_agent.tools.file_reader import (
    FileReaderTool,
    create_file_reader_tool,
    SUPPORTED_EXTENSIONS,
)

__all__ = [
    # Search tool
    "TavilySearchTool",
    "create_search_tool",
    # Web fetch tool
    "WebFetchTool",
    "create_web_fetch_tool",
    "CONTENT_LENGTH_THRESHOLD",
    "MIN_KEY_POINTS",
    # File reader tool
    "FileReaderTool",
    "create_file_reader_tool",
    "SUPPORTED_EXTENSIONS",
]
