"""文件读取工具模块 - 支持多种文件格式的内容提取

支持 PDF, TXT, MD, DOCX 格式的文件读取。
"""

import logging
from pathlib import Path
from typing import Optional, Set

logger = logging.getLogger(__name__)

# 支持的文件扩展名
SUPPORTED_EXTENSIONS: Set[str] = {".pdf", ".txt", ".md", ".docx"}


class FileReaderTool:
    """文件读取工具
    
    支持读取多种格式的文件并提取文本内容。
    
    Supported formats:
        - PDF (.pdf)
        - Plain text (.txt)
        - Markdown (.md)
        - Word documents (.docx)
    """
    
    def __init__(self):
        """初始化文件读取工具"""
        self._check_dependencies()
    
    def _check_dependencies(self) -> None:
        """检查可选依赖是否可用"""
        self._pypdf_available = False
        self._docx_available = False
        
        try:
            import pypdf
            self._pypdf_available = True
        except ImportError:
            logger.warning("pypdf 未安装，PDF 文件读取功能不可用")
        
        try:
            import docx
            self._docx_available = True
        except ImportError:
            logger.warning("python-docx 未安装，DOCX 文件读取功能不可用")
    
    def read(self, file_path: str) -> Optional[str]:
        """读取文件内容
        
        Args:
            file_path: 文件路径
            
        Returns:
            Optional[str]: 文件文本内容，失败时返回 None
        """
        path = Path(file_path)
        
        if not path.exists():
            logger.error(f"文件不存在: {file_path}")
            return None
        
        if not path.is_file():
            logger.error(f"路径不是文件: {file_path}")
            return None
        
        ext = path.suffix.lower()
        
        if ext not in SUPPORTED_EXTENSIONS:
            logger.error(f"不支持的文件格式: {ext}")
            return None
        
        try:
            if ext == ".pdf":
                return self._read_pdf(path)
            elif ext in (".txt", ".md"):
                return self._read_text(path)
            elif ext == ".docx":
                return self._read_docx(path)
            else:
                logger.error(f"未知的文件格式: {ext}")
                return None
        except Exception as e:
            logger.error(f"读取文件失败 {file_path}: {e}")
            return None
    
    def _read_text(self, path: Path) -> str:
        """读取纯文本文件
        
        Args:
            path: 文件路径
            
        Returns:
            str: 文件内容
        """
        # 尝试多种编码
        encodings = ["utf-8", "gbk", "gb2312", "latin-1"]
        
        for encoding in encodings:
            try:
                with open(path, "r", encoding=encoding) as f:
                    content = f.read()
                logger.info(f"成功读取文本文件: {path} (编码: {encoding})")
                return content
            except UnicodeDecodeError:
                continue
        
        # 最后尝试二进制读取
        with open(path, "rb") as f:
            content = f.read().decode("utf-8", errors="ignore")
        
        logger.info(f"成功读取文本文件: {path} (二进制模式)")
        return content
    
    def _read_pdf(self, path: Path) -> Optional[str]:
        """读取 PDF 文件
        
        Args:
            path: 文件路径
            
        Returns:
            Optional[str]: PDF 文本内容
        """
        if not self._pypdf_available:
            logger.error("pypdf 未安装，无法读取 PDF 文件")
            return None
        
        import pypdf
        
        text_parts = []
        
        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            
            for page_num, page in enumerate(reader.pages):
                try:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)
                except Exception as e:
                    logger.warning(f"提取 PDF 第 {page_num + 1} 页失败: {e}")
        
        content = "\n".join(text_parts)
        logger.info(f"成功读取 PDF 文件: {path} ({len(reader.pages)} 页)")
        return content
    
    def _read_docx(self, path: Path) -> Optional[str]:
        """读取 DOCX 文件
        
        Args:
            path: 文件路径
            
        Returns:
            Optional[str]: DOCX 文本内容
        """
        if not self._docx_available:
            logger.error("python-docx 未安装，无法读取 DOCX 文件")
            return None
        
        import docx
        
        doc = docx.Document(path)
        text_parts = []
        
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        
        content = "\n".join(text_parts)
        logger.info(f"成功读取 DOCX 文件: {path} ({len(doc.paragraphs)} 段落)")
        return content
    
    def is_supported(self, file_path: str) -> bool:
        """检查文件格式是否支持
        
        Args:
            file_path: 文件路径
            
        Returns:
            bool: 支持返回 True
        """
        ext = Path(file_path).suffix.lower()
        return ext in SUPPORTED_EXTENSIONS
    
    def get_supported_extensions(self) -> Set[str]:
        """获取支持的文件扩展名
        
        Returns:
            Set[str]: 支持的扩展名集合
        """
        return SUPPORTED_EXTENSIONS.copy()


def create_file_reader_tool() -> FileReaderTool:
    """创建文件读取工具实例
    
    Returns:
        FileReaderTool: 文件读取工具实例
    """
    return FileReaderTool()
