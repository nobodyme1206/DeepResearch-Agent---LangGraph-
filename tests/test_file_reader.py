"""文件读取工具属性测试

Property 6: File Format Support
*For any* file with extension in {.pdf, .txt, .md, .docx}, the file reader SHALL 
successfully extract text content without raising format errors.

**Validates: Requirements 6.1, 6.2**
"""

import tempfile
from pathlib import Path

from hypothesis import given, strategies as st, settings
import pytest

from deep_research_agent.tools.file_reader import (
    FileReaderTool,
    SUPPORTED_EXTENSIONS,
)


class TestFileFormatSupport:
    """Property 6: File Format Support
    
    **Feature: deep-research-agent, Property 6: File Format Support**
    **Validates: Requirements 6.1, 6.2**
    """
    
    @given(
        extension=st.sampled_from([".txt", ".md"]),
        content=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "P", "S"), min_codepoint=32, max_codepoint=126),
            min_size=10,
            max_size=1000,
        ),
    )
    @settings(max_examples=100)
    def test_text_files_read_successfully(self, extension: str, content: str):
        """For any .txt or .md file, the reader SHALL extract text without errors."""
        if not content.strip():
            return
            
        tool = FileReaderTool()
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=extension,
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            # Read the file
            result = tool.read(temp_path)
            
            # Should successfully read content
            assert result is not None
            assert content in result or result in content
        finally:
            # Cleanup
            Path(temp_path).unlink(missing_ok=True)
    
    @given(
        extension=st.sampled_from(list(SUPPORTED_EXTENSIONS)),
    )
    @settings(max_examples=100)
    def test_supported_extensions_recognized(self, extension: str):
        """All supported extensions SHALL be recognized by is_supported."""
        tool = FileReaderTool()
        
        # Create a fake path with the extension
        fake_path = f"/some/path/file{extension}"
        
        # Should recognize as supported
        assert tool.is_supported(fake_path) is True
    
    @given(
        extension=st.sampled_from([".exe", ".bin", ".jpg", ".png", ".mp3", ".zip", ".rar"]),
    )
    @settings(max_examples=100)
    def test_unsupported_extensions_rejected(self, extension: str):
        """Unsupported extensions SHALL be rejected by is_supported."""
        tool = FileReaderTool()
        
        fake_path = f"/some/path/file{extension}"
        
        # Should not recognize as supported
        assert tool.is_supported(fake_path) is False
    
    @given(
        content=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N"), min_codepoint=48, max_codepoint=122),
            min_size=10,
            max_size=500,
        ),
    )
    @settings(max_examples=100)
    def test_text_content_preserved(self, content: str):
        """Text content SHALL be preserved when reading .txt files."""
        if not content.strip():
            return
            
        tool = FileReaderTool()
        
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            result = tool.read(temp_path)
            
            # Content should be preserved
            assert result == content
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestFileReaderEdgeCases:
    """Test edge cases for file reader."""
    
    def test_nonexistent_file_returns_none(self):
        """Reading nonexistent file SHALL return None."""
        tool = FileReaderTool()
        result = tool.read("/nonexistent/path/file.txt")
        assert result is None
    
    def test_unsupported_format_returns_none(self):
        """Reading unsupported format SHALL return None."""
        tool = FileReaderTool()
        
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".xyz",
            delete=False,
        ) as f:
            f.write("test content")
            temp_path = f.name
        
        try:
            result = tool.read(temp_path)
            assert result is None
        finally:
            Path(temp_path).unlink(missing_ok=True)
    
    def test_get_supported_extensions(self):
        """get_supported_extensions SHALL return all supported formats."""
        tool = FileReaderTool()
        extensions = tool.get_supported_extensions()
        
        assert ".pdf" in extensions
        assert ".txt" in extensions
        assert ".md" in extensions
        assert ".docx" in extensions
        assert len(extensions) == 4


class TestFileReaderMultipleEncodings:
    """Test file reader with different encodings."""
    
    @given(
        content=st.text(
            alphabet=st.characters(whitelist_categories=("L",), min_codepoint=0x4E00, max_codepoint=0x9FFF),
            min_size=10,
            max_size=200,
        ),
    )
    @settings(max_examples=50)
    def test_chinese_content_read_successfully(self, content: str):
        """Chinese content SHALL be read successfully."""
        if not content.strip():
            return
            
        tool = FileReaderTool()
        
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            result = tool.read(temp_path)
            assert result is not None
            assert content in result
        finally:
            Path(temp_path).unlink(missing_ok=True)
