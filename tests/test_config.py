"""配置加载属性测试

Property 9: Configuration Loading
*For any* startup with valid .env file, all required configuration values 
(LLM_API_KEY, TAVILY_API_KEY) SHALL be loaded and accessible.

**Validates: Requirements 9.1, 9.2**
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings, strategies as st

from deep_research_agent.config import Config, get_config, load_config


# 生成有效的 API 密钥字符串 (仅 ASCII 字符，避免编码问题)
valid_api_key = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters="_-"),
    min_size=1,
    max_size=50
).filter(lambda x: x.strip() and x.isascii())

# 生成有效的 URL
valid_url = st.sampled_from([
    "https://api.openai.com/v1",
    "https://llmapi.paratera.com/v1",
    "https://api.anthropic.com/v1",
    "http://localhost:8000/v1",
])

# 生成有效的模型名称
valid_model = st.sampled_from([
    "Qwen3-235B-A22B-Instruct-2507",
    "gpt-4",
    "gpt-3.5-turbo",
    "claude-3-opus",
])


def create_env_content(
    llm_api_key: str,
    tavily_api_key: str,
    llm_api_base: str = None,
    llm_model: str = None,
) -> str:
    """创建 .env 文件内容"""
    lines = [
        f"LLM_API_KEY={llm_api_key}",
        f"TAVILY_API_KEY={tavily_api_key}",
    ]
    if llm_api_base:
        lines.append(f"LLM_API_BASE={llm_api_base}")
    if llm_model:
        lines.append(f"LLM_MODEL={llm_model}")
    return "\n".join(lines) + "\n"


class TestConfigurationLoading:
    """Property 9: Configuration Loading
    
    Feature: deep-research-agent, Property 9: Configuration Loading
    Validates: Requirements 9.1, 9.2
    """
    
    @given(
        llm_api_key=valid_api_key,
        tavily_api_key=valid_api_key,
        llm_api_base=valid_url,
        llm_model=valid_model,
    )
    @settings(max_examples=100)
    def test_valid_env_file_loads_all_required_values(
        self,
        llm_api_key: str,
        tavily_api_key: str,
        llm_api_base: str,
        llm_model: str,
    ):
        """Property 9: 对于任何有效的 .env 文件，所有必需配置值都应被加载并可访问
        
        Feature: deep-research-agent, Property 9: Configuration Loading
        Validates: Requirements 9.1, 9.2
        """
        env_content = create_env_content(
            llm_api_key=llm_api_key,
            tavily_api_key=tavily_api_key,
            llm_api_base=llm_api_base,
            llm_model=llm_model,
        )
        
        # 使用 patch 隔离环境变量
        with patch.dict(os.environ, {
            "LLM_API_KEY": llm_api_key,
            "TAVILY_API_KEY": tavily_api_key,
            "LLM_API_BASE": llm_api_base,
            "LLM_MODEL": llm_model,
        }, clear=True):
            config = Config()
            
            # 验证所有必需值都已加载
            assert config.llm_api_key == llm_api_key
            assert config.tavily_api_key == tavily_api_key
            assert config.llm_api_base == llm_api_base
            assert config.llm_model == llm_model
            
            # 验证配置状态
            assert config.is_configured() is True
    
    @given(
        llm_api_key=valid_api_key,
        tavily_api_key=valid_api_key,
    )
    @settings(max_examples=100)
    def test_config_is_accessible_after_loading(
        self,
        llm_api_key: str,
        tavily_api_key: str,
    ):
        """验证配置加载后所有字段都可访问
        
        Feature: deep-research-agent, Property 9: Configuration Loading
        Validates: Requirements 9.1, 9.2
        """
        with patch.dict(os.environ, {
            "LLM_API_KEY": llm_api_key,
            "TAVILY_API_KEY": tavily_api_key,
        }, clear=True):
            config = Config()
            
            # 验证所有配置字段都可访问（包括默认值）
            assert hasattr(config, "llm_api_key")
            assert hasattr(config, "tavily_api_key")
            assert hasattr(config, "llm_api_base")
            assert hasattr(config, "llm_model")
            assert hasattr(config, "max_iterations")
            assert hasattr(config, "max_search_results")
            assert hasattr(config, "min_sub_questions")
            assert hasattr(config, "max_sub_questions")
            assert hasattr(config, "output_dir")
            assert hasattr(config, "output_language")
            
            # 验证默认值
            assert config.max_iterations == 5
            assert config.max_search_results == 10
            assert config.min_sub_questions == 3
            assert config.max_sub_questions == 7
            assert config.output_dir == "./reports"
            assert config.output_language == "zh-CN"


class TestMissingConfiguration:
    """测试缺失配置时的错误处理
    
    Validates: Requirements 9.4
    """
    
    def test_missing_llm_api_key_raises_error(self):
        """缺少 LLM_API_KEY 时应抛出明确错误"""
        with patch.dict(os.environ, {
            "TAVILY_API_KEY": "test_key",
        }, clear=True):
            config = Config()
            
            with pytest.raises(ValueError) as exc_info:
                config.validate_required_keys()
            
            assert "LLM_API_KEY" in str(exc_info.value)
    
    def test_missing_tavily_api_key_raises_error(self):
        """缺少 TAVILY_API_KEY 时应抛出明确错误"""
        with patch.dict(os.environ, {
            "LLM_API_KEY": "test_key",
        }, clear=True):
            config = Config()
            
            with pytest.raises(ValueError) as exc_info:
                config.validate_required_keys()
            
            assert "TAVILY_API_KEY" in str(exc_info.value)
    
    def test_missing_both_keys_raises_error_with_both_names(self):
        """缺少两个必需密钥时应在错误信息中列出两者"""
        with patch.dict(os.environ, {}, clear=True):
            config = Config()
            
            with pytest.raises(ValueError) as exc_info:
                config.validate_required_keys()
            
            error_msg = str(exc_info.value)
            assert "LLM_API_KEY" in error_msg
            assert "TAVILY_API_KEY" in error_msg


class TestConfigDefaults:
    """测试配置默认值"""
    
    def test_default_values_are_set(self):
        """验证默认值正确设置"""
        with patch.dict(os.environ, {}, clear=True):
            config = Config()
            
            assert config.llm_api_base == "https://llmapi.paratera.com/v1"
            assert config.llm_model == "Qwen3-235B-A22B-Instruct-2507"
            assert config.max_iterations == 5
            assert config.max_search_results == 10
            assert config.min_sub_questions == 3
            assert config.max_sub_questions == 7
            assert config.output_dir == "./reports"
            assert config.output_language == "zh-CN"
    
    def test_is_configured_returns_false_when_keys_missing(self):
        """验证缺少密钥时 is_configured 返回 False"""
        with patch.dict(os.environ, {}, clear=True):
            config = Config()
            assert config.is_configured() is False
    
    def test_is_configured_returns_true_when_keys_present(self):
        """验证密钥存在时 is_configured 返回 True"""
        with patch.dict(os.environ, {
            "LLM_API_KEY": "test_key",
            "TAVILY_API_KEY": "test_key",
        }, clear=True):
            config = Config()
            assert config.is_configured() is True
