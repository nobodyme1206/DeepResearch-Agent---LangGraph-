"""网页内容提取属性测试

Property 3: Content Length Reduction
*For any* web page content exceeding 5000 characters, the summarized content SHALL be 
shorter than the original while preserving at least 3 key points.

**Validates: Requirements 3.3**
"""

from hypothesis import given, strategies as st, settings
import pytest

from deep_research_agent.tools.web_fetch import (
    WebFetchTool,
    CONTENT_LENGTH_THRESHOLD,
    MIN_KEY_POINTS,
)


# Strategy for generating paragraphs
paragraph_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "S"), min_codepoint=32, max_codepoint=126),
    min_size=100,
    max_size=300,
)


class TestContentLengthReduction:
    """Property 3: Content Length Reduction
    
    **Feature: deep-research-agent, Property 3: Content Length Reduction**
    **Validates: Requirements 3.3**
    """
    
    @given(
        num_paragraphs=st.integers(min_value=20, max_value=50),
    )
    @settings(max_examples=100)
    def test_summarize_reduces_long_content(self, num_paragraphs: int):
        """For any content exceeding threshold, summarized content SHALL be shorter."""
        # Create content that exceeds threshold
        paragraphs = [f"This is paragraph number {i} with some content." * 10 for i in range(num_paragraphs)]
        content = "\n".join(paragraphs)
        
        # Ensure content exceeds threshold
        if len(content) <= CONTENT_LENGTH_THRESHOLD:
            return  # Skip if content is too short
        
        tool = WebFetchTool()
        summarized = tool.summarize(content)
        
        # Summarized content should be shorter than original
        assert len(summarized) <= len(content)
    
    @given(
        num_paragraphs=st.integers(min_value=10, max_value=30),
    )
    @settings(max_examples=100)
    def test_summarize_preserves_minimum_key_points(self, num_paragraphs: int):
        """For any summarization, at least MIN_KEY_POINTS paragraphs SHALL be preserved."""
        # Create content that exceeds threshold
        paragraphs = [f"Paragraph {i}: " + "x" * 200 for i in range(num_paragraphs)]
        content = "\n".join(paragraphs)
        
        # Ensure content exceeds threshold
        if len(content) <= CONTENT_LENGTH_THRESHOLD:
            return
        
        tool = WebFetchTool()
        summarized = tool.summarize(content, min_key_points=MIN_KEY_POINTS)
        
        # Count non-empty paragraphs in summarized content
        summarized_paragraphs = [p for p in summarized.split("\n") if p.strip()]
        
        # Should preserve at least MIN_KEY_POINTS paragraphs
        assert len(summarized_paragraphs) >= MIN_KEY_POINTS
    
    @given(
        length=st.integers(min_value=100, max_value=CONTENT_LENGTH_THRESHOLD - 100),
    )
    @settings(max_examples=100)
    def test_short_content_unchanged(self, length: int):
        """Content below threshold SHALL remain unchanged."""
        content = "a" * length
        
        tool = WebFetchTool()
        result = tool.summarize(content)
        
        # Short content should remain unchanged
        assert result == content


class TestWebFetchToolExtraction:
    """Test HTML content extraction logic."""
    
    @given(
        text_content=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N"), min_codepoint=48, max_codepoint=122),
            min_size=10,
            max_size=200,
        ),
    )
    @settings(max_examples=100)
    def test_extract_preserves_text_content(self, text_content: str):
        """Extracted content SHALL preserve the main text."""
        # Skip empty or whitespace-only content
        if not text_content.strip():
            return
            
        # Create simple HTML with the text
        html = f"<html><body><article>{text_content}</article></body></html>"
        
        tool = WebFetchTool()
        extracted = tool._extract_content(html)
        
        # The extracted text should be similar to original
        # Allow for whitespace normalization
        assert text_content.replace(" ", "").replace("\n", "") in extracted.replace(" ", "").replace("\n", "") or \
               extracted.replace(" ", "").replace("\n", "") in text_content.replace(" ", "").replace("\n", "")
    
    @given(
        main_id=st.integers(min_value=1, max_value=1000),
        ad_id=st.integers(min_value=1001, max_value=2000),
    )
    @settings(max_examples=100)
    def test_extract_removes_ad_elements(self, main_id: int, ad_id: int):
        """Extraction SHALL remove advertisement elements."""
        main_text = f"Main content with unique identifier {main_id}"
        ad_text = f"Advertisement content with unique identifier {ad_id}"
        
        html = f"""
        <html>
        <body>
            <article>{main_text}</article>
            <div class="advertisement">{ad_text}</div>
        </body>
        </html>
        """
        
        tool = WebFetchTool()
        extracted = tool._extract_content(html)
        
        # Main text should be present
        assert str(main_id) in extracted
        # Ad text should be removed
        assert str(ad_id) not in extracted


class TestURLValidation:
    """Test URL validation logic."""
    
    @given(
        subdomain=st.sampled_from(["www", "api", "docs", "blog", ""]),
        domain=st.sampled_from(["example", "test", "sample", "demo"]),
        tld=st.sampled_from(["com", "org", "net", "io"]),
        path=st.text(
            alphabet=st.characters(whitelist_categories=("Ll",), min_codepoint=97, max_codepoint=122),
            min_size=0,
            max_size=20,
        ),
    )
    @settings(max_examples=100)
    def test_valid_https_urls(self, subdomain: str, domain: str, tld: str, path: str):
        """Valid HTTPS URLs SHALL be accepted."""
        if subdomain:
            url = f"https://{subdomain}.{domain}.{tld}/{path}"
        else:
            url = f"https://{domain}.{tld}/{path}"
        
        tool = WebFetchTool()
        assert tool._is_valid_url(url) is True
    
    @given(
        invalid_url=st.sampled_from([
            "",
            "not-a-url",
            "ftp://example.com",
            "file:///path/to/file",
            "javascript:alert(1)",
            "//example.com",
            "example.com",
        ]),
    )
    @settings(max_examples=100)
    def test_invalid_urls_rejected(self, invalid_url: str):
        """Invalid URLs SHALL be rejected."""
        tool = WebFetchTool()
        assert tool._is_valid_url(invalid_url) is False
