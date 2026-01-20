"""配置管理模块 - 加载和管理环境变量配置

支持从 .env 文件或环境变量加载配置，包括 LLM API 和 Tavily API 配置。
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """DeepResearch Agent 配置类
    
    从环境变量或 .env 文件加载配置。
    必需配置项缺失时会抛出明确的错误信息。
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # LLM 配置
    llm_api_base: str = Field(
        default="https://llmapi.paratera.com/v1",
        description="LLM API 基础 URL"
    )
    llm_api_key: str = Field(
        default="",
        description="LLM API 密钥"
    )
    llm_model: str = Field(
        default="Qwen3-235B-A22B-Instruct-2507",
        description="LLM 模型名称"
    )
    
    # Tavily 配置
    tavily_api_key: str = Field(
        default="",
        description="Tavily 搜索 API 密钥"
    )
    
    # 研究配置
    max_iterations: int = Field(
        default=5,
        ge=1,
        le=10,
        description="最大研究迭代次数"
    )
    max_search_results: int = Field(
        default=10,
        ge=1,
        le=20,
        description="每次搜索返回的最大结果数"
    )
    min_sub_questions: int = Field(
        default=3,
        ge=1,
        description="研究计划最少子问题数"
    )
    max_sub_questions: int = Field(
        default=7,
        ge=1,
        description="研究计划最多子问题数"
    )
    
    # 输出配置
    output_dir: str = Field(
        default="./reports",
        description="报告输出目录"
    )
    output_language: str = Field(
        default="zh-CN",
        description="输出语言"
    )
    
    @field_validator("max_sub_questions")
    @classmethod
    def validate_max_sub_questions(cls, v: int, info) -> int:
        """确保 max_sub_questions >= min_sub_questions"""
        min_q = info.data.get("min_sub_questions", 3)
        if v < min_q:
            raise ValueError(
                f"max_sub_questions ({v}) 必须大于等于 min_sub_questions ({min_q})"
            )
        return v
    
    def validate_required_keys(self) -> None:
        """验证必需的 API 密钥是否已配置
        
        Raises:
            ValueError: 当必需的 API 密钥缺失时
        """
        missing_keys = []
        
        if not self.llm_api_key:
            missing_keys.append("LLM_API_KEY")
        
        if not self.tavily_api_key:
            missing_keys.append("TAVILY_API_KEY")
        
        if missing_keys:
            raise ValueError(
                f"缺少必需的配置项: {', '.join(missing_keys)}。"
                f"请在 .env 文件或环境变量中设置这些值。"
            )
    
    def is_configured(self) -> bool:
        """检查是否已配置所有必需的 API 密钥
        
        Returns:
            bool: 如果所有必需配置都已设置则返回 True
        """
        return bool(self.llm_api_key and self.tavily_api_key)


def load_config(env_file: Optional[str] = None) -> Config:
    """加载配置
    
    Args:
        env_file: 可选的 .env 文件路径，默认为当前目录的 .env
        
    Returns:
        Config: 配置对象
        
    Raises:
        ValueError: 当必需的配置项缺失时
    """
    if env_file:
        load_dotenv(env_file, override=True)
    else:
        load_dotenv(override=True)
    
    config = Config()
    config.validate_required_keys()
    return config


def get_config(validate: bool = True) -> Config:
    """获取配置对象
    
    Args:
        validate: 是否验证必需的 API 密钥，默认为 True
        
    Returns:
        Config: 配置对象
        
    Raises:
        ValueError: 当 validate=True 且必需的配置项缺失时
    """
    load_dotenv(override=True)
    config = Config()
    
    if validate:
        config.validate_required_keys()
    
    return config
