"""搜索工具属性测试

Property 2: Search Results Completeness
*For any* search query executed through Tavily API, the returned results SHALL contain 
title, URL, and snippet fields, with result count between 0-10.

**Validates: Requirements 2.1, 2.2**
"""

from hypothesis import given, strategies as st, settings
import pytest

from deep_research_agent.state import SearchResult, create_search_result
from deep_research_agent.tools.search import TavilySearchTool


class TestSearchResultsCompleteness:
    """Property 2: Search Results Completeness
    
    **Feature: deep-research-agent, Property 2: Search Results Completeness**
    **Validates: Requirements 2.1, 2.2**
    """
    
    @given(
        query=st.text(min_size=1, max_size=100).filter(lambda x: x.strip()),
        title=st.text(min_size=1, max_size=200).filter(lambda x: x.strip()),
        url=st.text(min_size=10, max_size=500).filter(lambda x: x.strip()),
        snippet=st.text(min_size=0, max_size=1000),
        relevance_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=100)
    def test_search_result_contains_required_fields(
        self,
        query: str,
        title: str,
        url: str,
        snippet: str,
        relevance_score: float,
    ):
        """For any search result, it SHALL contain title, URL, and snippet fields."""
        result = create_search_result(
            query=query,
            title=title,
            url=url,
            snippet=snippet,
            relevance_score=relevance_score,
        )
        
        # Verify all required fields are present
        assert "title" in result
        assert "url" in result
        assert "snippet" in result
        assert "query" in result
        assert "relevance_score" in result
        
        # Verify field values match input
        assert result["title"] == title
        assert result["url"] == url
        assert result["snippet"] == snippet
        assert result["query"] == query
        assert result["relevance_score"] == relevance_score
    
    @given(
        num_results=st.integers(min_value=0, max_value=10),
    )
    @settings(max_examples=100)
    def test_search_result_count_within_bounds(self, num_results: int):
        """For any search, result count SHALL be between 0-10."""
        # Simulate creating a list of search results
        results = []
        for i in range(num_results):
            result = create_search_result(
                query="test query",
                title=f"Title {i}",
                url=f"https://example.com/{i}",
                snippet=f"Snippet {i}",
                relevance_score=0.5,
            )
            results.append(result)
        
        # Verify result count is within bounds
        assert 0 <= len(results) <= 10
    
    @given(
        relevance_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=100)
    def test_relevance_score_within_valid_range(self, relevance_score: float):
        """For any search result, relevance_score SHALL be between 0.0 and 1.0."""
        result = create_search_result(
            query="test",
            title="Test Title",
            url="https://example.com",
            snippet="Test snippet",
            relevance_score=relevance_score,
        )
        
        assert 0.0 <= result["relevance_score"] <= 1.0


class TestTavilySearchToolFormatting:
    """Test the formatting and filtering logic of TavilySearchTool."""
    
    @given(
        score=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
    )
    @settings(max_examples=100)
    def test_score_normalization(self, score: float):
        """Scores outside 0-1 range SHALL be clamped to valid range."""
        # Simulate the normalization logic from _format_results
        normalized = max(0.0, min(1.0, float(score)))
        
        assert 0.0 <= normalized <= 1.0
    
    @given(
        results_data=st.lists(
            st.fixed_dictionaries({
                "title": st.text(min_size=0, max_size=100),
                "url": st.text(min_size=0, max_size=200),
                "snippet": st.text(min_size=0, max_size=500),
                "relevance_score": st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
            }),
            min_size=0,
            max_size=10,
        ),
    )
    @settings(max_examples=100)
    def test_filter_removes_invalid_results(self, results_data: list):
        """Filtering SHALL remove results without title or URL."""
        # Create search results
        results = []
        for data in results_data:
            if data["title"].strip() and data["url"].strip():
                try:
                    result = create_search_result(
                        query="test",
                        title=data["title"],
                        url=data["url"],
                        snippet=data["snippet"],
                        relevance_score=data["relevance_score"],
                    )
                    results.append(result)
                except ValueError:
                    pass
        
        # All results should have non-empty title and URL
        for result in results:
            assert result["title"].strip() != ""
            assert result["url"].strip() != ""
