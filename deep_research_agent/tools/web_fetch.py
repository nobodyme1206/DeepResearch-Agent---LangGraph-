"""网页内容提取工具模块 - 提取网页正文内容

使用 BeautifulSoup 提取网页正文，支持内容摘要功能。
"""

import logging
import re
from typing import Optional, List
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# 默认请求超时时间（秒）
DEFAULT_TIMEOUT = 30

# 内容长度阈值（字符数）
CONTENT_LENGTH_THRESHOLD = 5000

# 摘要时保留的最小关键点数
MIN_KEY_POINTS = 3

# 需要移除的标签
TAGS_TO_REMOVE = [
    "script", "style", "nav", "header", "footer", "aside",
    "form", "button", "input", "select", "textarea",
    "iframe", "noscript", "svg", "canvas", "video", "audio",
    "advertisement", "ad", "ads", "sidebar", "menu", "navigation",
]

# 广告相关的 class/id 模式
AD_PATTERNS = [
    r"ad[-_]?", r"ads[-_]?", r"advert", r"banner", r"sponsor",
    r"promo", r"sidebar", r"widget", r"social", r"share",
    r"comment", r"footer", r"header", r"nav", r"menu",
]


class WebFetchTool:
    """网页内容提取工具
    
    从 URL 获取网页内容，提取正文并移除非必要元素。
    
    Attributes:
        timeout: 请求超时时间
        headers: HTTP 请求头
    """
    
    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT,
        user_agent: Optional[str] = None,
    ):
        """初始化网页提取工具
        
        Args:
            timeout: 请求超时时间（秒）
            user_agent: 自定义 User-Agent
        """
        self.timeout = timeout
        self.headers = {
            "User-Agent": user_agent or (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
    
    def fetch(self, url: str) -> Optional[str]:
        """获取并提取网页内容
        
        Args:
            url: 网页 URL
            
        Returns:
            Optional[str]: 提取的正文内容，失败时返回 None
        """
        if not self._is_valid_url(url):
            logger.warning(f"无效的 URL: {url}")
            return None
        
        try:
            response = requests.get(
                url,
                headers=self.headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            response.encoding = response.apparent_encoding or "utf-8"
            
            content = self._extract_content(response.text)
            
            if content and len(content) > CONTENT_LENGTH_THRESHOLD:
                content = self.summarize(content)
            
            logger.info(f"成功提取内容: {url} ({len(content) if content else 0} 字符)")
            return content
            
        except requests.RequestException as e:
            logger.error(f"获取网页失败 {url}: {e}")
            return None
        except Exception as e:
            logger.error(f"提取内容失败 {url}: {e}")
            return None
    
    def _is_valid_url(self, url: str) -> bool:
        """验证 URL 是否有效
        
        Args:
            url: 要验证的 URL
            
        Returns:
            bool: URL 有效返回 True
        """
        try:
            result = urlparse(url)
            return all([result.scheme in ("http", "https"), result.netloc])
        except Exception:
            return False
    
    def _extract_content(self, html: str) -> str:
        """从 HTML 中提取正文内容
        
        Args:
            html: 原始 HTML 内容
            
        Returns:
            str: 提取的正文文本
        """
        soup = BeautifulSoup(html, "html.parser")
        
        # 移除不需要的标签
        for tag in TAGS_TO_REMOVE:
            for element in soup.find_all(tag):
                element.decompose()
        
        # 移除广告相关元素
        self._remove_ad_elements(soup)
        
        # 尝试找到主要内容区域
        main_content = self._find_main_content(soup)
        
        if main_content:
            text = main_content.get_text(separator="\n", strip=True)
        else:
            # 回退到 body 内容
            body = soup.find("body")
            text = body.get_text(separator="\n", strip=True) if body else ""
        
        # 清理文本
        text = self._clean_text(text)
        
        return text
    
    def _remove_ad_elements(self, soup: BeautifulSoup) -> None:
        """移除广告相关元素
        
        Args:
            soup: BeautifulSoup 对象
        """
        for pattern in AD_PATTERNS:
            regex = re.compile(pattern, re.IGNORECASE)
            
            # 移除匹配 class 的元素
            for element in soup.find_all(class_=regex):
                element.decompose()
            
            # 移除匹配 id 的元素
            for element in soup.find_all(id=regex):
                element.decompose()
    
    def _find_main_content(self, soup: BeautifulSoup) -> Optional[BeautifulSoup]:
        """查找主要内容区域
        
        Args:
            soup: BeautifulSoup 对象
            
        Returns:
            Optional[BeautifulSoup]: 主要内容元素
        """
        # 常见的主内容标签和属性
        main_selectors = [
            ("article", {}),
            ("main", {}),
            ("div", {"class": re.compile(r"content|article|post|entry", re.I)}),
            ("div", {"id": re.compile(r"content|article|post|entry|main", re.I)}),
            ("div", {"role": "main"}),
        ]
        
        for tag, attrs in main_selectors:
            element = soup.find(tag, attrs)
            if element and len(element.get_text(strip=True)) > 100:
                return element
        
        return None
    
    def _clean_text(self, text: str) -> str:
        """清理提取的文本
        
        Args:
            text: 原始文本
            
        Returns:
            str: 清理后的文本
        """
        # 移除多余空白行
        lines = text.split("\n")
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                cleaned_lines.append(line)
        
        # 合并连续空行
        text = "\n".join(cleaned_lines)
        
        # 移除多余空格
        text = re.sub(r" +", " ", text)
        
        return text
    
    def summarize(
        self,
        content: str,
        max_length: int = CONTENT_LENGTH_THRESHOLD,
        min_key_points: int = MIN_KEY_POINTS,
    ) -> str:
        """摘要长内容
        
        当内容超过阈值时，提取关键段落生成摘要。
        
        Args:
            content: 原始内容
            max_length: 最大长度
            min_key_points: 最少保留的关键点数
            
        Returns:
            str: 摘要后的内容
        """
        if len(content) <= max_length:
            return content
        
        # 按段落分割
        paragraphs = content.split("\n")
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        if not paragraphs:
            return content[:max_length]
        
        # 计算每个段落的重要性分数
        scored_paragraphs = []
        for i, para in enumerate(paragraphs):
            score = self._calculate_paragraph_score(para, i, len(paragraphs))
            scored_paragraphs.append((score, para))
        
        # 按分数排序，选择最重要的段落
        scored_paragraphs.sort(reverse=True, key=lambda x: x[0])
        
        # 选择段落直到达到长度限制，但至少保留 min_key_points 个
        selected = []
        current_length = 0
        
        for score, para in scored_paragraphs:
            if current_length + len(para) > max_length and len(selected) >= min_key_points:
                break
            selected.append((paragraphs.index(para), para))
            current_length += len(para) + 1
        
        # 按原始顺序排列
        selected.sort(key=lambda x: x[0])
        
        return "\n".join(para for _, para in selected)
    
    def _calculate_paragraph_score(
        self,
        paragraph: str,
        position: int,
        total: int,
    ) -> float:
        """计算段落重要性分数
        
        Args:
            paragraph: 段落文本
            position: 段落位置
            total: 总段落数
            
        Returns:
            float: 重要性分数
        """
        score = 0.0
        
        # 长度分数（适中长度更好）
        length = len(paragraph)
        if 50 <= length <= 500:
            score += 1.0
        elif length > 500:
            score += 0.5
        
        # 位置分数（开头和结尾更重要）
        if position < total * 0.2:  # 前 20%
            score += 1.0
        elif position > total * 0.8:  # 后 20%
            score += 0.5
        
        # 关键词分数
        keywords = ["重要", "关键", "总结", "结论", "发现", "研究", "结果", "分析"]
        for keyword in keywords:
            if keyword in paragraph:
                score += 0.5
        
        return score


def create_web_fetch_tool(
    timeout: int = DEFAULT_TIMEOUT,
    user_agent: Optional[str] = None,
) -> WebFetchTool:
    """创建网页提取工具实例
    
    Args:
        timeout: 请求超时时间
        user_agent: 自定义 User-Agent
        
    Returns:
        WebFetchTool: 网页提取工具实例
    """
    return WebFetchTool(timeout=timeout, user_agent=user_agent)
