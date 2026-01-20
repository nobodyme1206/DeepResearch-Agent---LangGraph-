"""错误处理模块测试 - 测试 API 错误处理和指数退避重试"""

import asyncio
import time
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings, strategies as st

from deep_research_agent.utils.error_handler import (
    APIError,
    APIErrorHandler,
    NetworkError,
    RateLimitError,
    RetryableError,
    RetryConfig,
    TimeoutError,
    calculate_delay,
    create_api_error_from_response,
    default_error_handler,
    is_retryable_http_status,
    retry,
)


class TestCalculateDelay:
    """测试延迟计算函数"""
    
    def test_base_delay_at_attempt_zero(self):
        """第一次尝试应使用基础延迟"""
        delay = calculate_delay(attempt=0, base_delay=1.0, jitter=False)
        assert delay == 1.0
    
    def test_exponential_increase(self):
        """延迟应指数增长"""
        delay_0 = calculate_delay(attempt=0, base_delay=1.0, jitter=False)
        delay_1 = calculate_delay(attempt=1, base_delay=1.0, jitter=False)
        delay_2 = calculate_delay(attempt=2, base_delay=1.0, jitter=False)
        
        assert delay_1 == delay_0 * 2
        assert delay_2 == delay_0 * 4
    
    def test_max_delay_cap(self):
        """延迟不应超过最大值"""
        delay = calculate_delay(
            attempt=10,
            base_delay=1.0,
            max_delay=10.0,
            jitter=False,
        )
        assert delay == 10.0
    
    def test_jitter_adds_randomness(self):
        """抖动应添加随机性"""
        delays = [
            calculate_delay(attempt=1, base_delay=1.0, jitter=True)
            for _ in range(10)
        ]
        # 检查是否有不同的值（随机性）
        assert len(set(delays)) > 1
    
    @given(
        attempt=st.integers(min_value=0, max_value=20),
        base_delay=st.floats(min_value=0.1, max_value=10.0),
        max_delay=st.floats(min_value=10.0, max_value=120.0),
    )
    @settings(max_examples=100)
    def test_delay_never_exceeds_max(self, attempt, base_delay, max_delay):
        """Property: 延迟永远不超过最大值"""
        delay = calculate_delay(
            attempt=attempt,
            base_delay=base_delay,
            max_delay=max_delay,
            jitter=True,
        )
        # 考虑抖动，延迟可能略超过 max_delay（最多 1.5 倍）
        assert delay <= max_delay * 1.5
    
    @given(attempt=st.integers(min_value=0, max_value=10))
    @settings(max_examples=100)
    def test_delay_always_positive(self, attempt):
        """Property: 延迟始终为正数"""
        delay = calculate_delay(attempt=attempt, base_delay=1.0, jitter=True)
        assert delay > 0


class TestRetryConfig:
    """测试重试配置类"""
    
    def test_default_values(self):
        """默认配置值应正确"""
        config = RetryConfig()
        assert config.max_retries == 3
        assert config.base_delay == 1.0
        assert config.max_delay == 60.0
        assert config.exponential_base == 2.0
        assert config.jitter is True
    
    def test_custom_values(self):
        """自定义配置值应正确设置"""
        config = RetryConfig(
            max_retries=5,
            base_delay=2.0,
            max_delay=30.0,
            exponential_base=3.0,
            jitter=False,
        )
        assert config.max_retries == 5
        assert config.base_delay == 2.0
        assert config.max_delay == 30.0
        assert config.exponential_base == 3.0
        assert config.jitter is False
    
    def test_negative_values_clamped(self):
        """负值应被限制为最小值"""
        config = RetryConfig(
            max_retries=-1,
            base_delay=-1.0,
        )
        assert config.max_retries == 0
        assert config.base_delay == 0.0
    
    def test_get_delay(self):
        """get_delay 应返回正确的延迟"""
        config = RetryConfig(base_delay=1.0, jitter=False)
        assert config.get_delay(0) == 1.0
        assert config.get_delay(1) == 2.0
        assert config.get_delay(2) == 4.0


class TestAPIErrors:
    """测试 API 错误类"""
    
    def test_api_error_basic(self):
        """基本 API 错误"""
        error = APIError("测试错误")
        assert str(error) == "APIError: 测试错误"
        assert error.message == "测试错误"
        assert error.status_code is None
    
    def test_api_error_with_status_code(self):
        """带状态码的 API 错误"""
        error = APIError("测试错误", status_code=500)
        assert str(error) == "APIError(500): 测试错误"
        assert error.status_code == 500
    
    def test_rate_limit_error(self):
        """速率限制错误"""
        error = RateLimitError(retry_after=30.0)
        assert error.retry_after == 30.0
        assert isinstance(error, APIError)
    
    def test_network_error(self):
        """网络错误"""
        error = NetworkError("连接失败")
        assert isinstance(error, APIError)
    
    def test_timeout_error(self):
        """超时错误"""
        error = TimeoutError("请求超时")
        assert isinstance(error, APIError)


class TestAPIErrorHandler:
    """测试 API 错误处理器"""
    
    def test_successful_call(self):
        """成功调用不应重试"""
        handler = APIErrorHandler()
        
        call_count = 0
        def success_func():
            nonlocal call_count
            call_count += 1
            return "success"
        
        result = handler.call_with_retry(success_func)
        assert result == "success"
        assert call_count == 1
    
    def test_retry_on_retryable_error(self):
        """可重试错误应触发重试"""
        config = RetryConfig(max_retries=2, base_delay=0.01, jitter=False)
        handler = APIErrorHandler(config)
        
        call_count = 0
        def failing_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RateLimitError("速率限制")
            return "success"
        
        result = handler.call_with_retry(failing_func)
        assert result == "success"
        assert call_count == 3
    
    def test_max_retries_exceeded(self):
        """超过最大重试次数应抛出异常"""
        config = RetryConfig(max_retries=2, base_delay=0.01, jitter=False)
        handler = APIErrorHandler(config)
        
        call_count = 0
        def always_failing():
            nonlocal call_count
            call_count += 1
            raise RateLimitError("速率限制")
        
        with pytest.raises(RateLimitError):
            handler.call_with_retry(always_failing)
        
        assert call_count == 3  # 1 initial + 2 retries
    
    def test_non_retryable_error_not_retried(self):
        """不可重试错误不应重试"""
        config = RetryConfig(max_retries=3, base_delay=0.01)
        handler = APIErrorHandler(config)
        
        call_count = 0
        def non_retryable_error():
            nonlocal call_count
            call_count += 1
            raise ValueError("不可重试的错误")
        
        with pytest.raises(ValueError):
            handler.call_with_retry(non_retryable_error)
        
        assert call_count == 1
    
    def test_on_retry_callback(self):
        """重试回调应被调用"""
        config = RetryConfig(max_retries=2, base_delay=0.01, jitter=False)
        handler = APIErrorHandler(config)
        
        retry_attempts = []
        def on_retry(attempt, exception):
            retry_attempts.append(attempt)
        
        call_count = 0
        def failing_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RateLimitError("速率限制")
            return "success"
        
        handler.call_with_retry(failing_func, on_retry=on_retry)
        assert retry_attempts == [0, 1]
    
    def test_retry_after_respected(self):
        """应尊重 retry_after 提示"""
        config = RetryConfig(max_retries=1, base_delay=10.0, jitter=False)
        handler = APIErrorHandler(config)
        
        call_count = 0
        def failing_func():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RateLimitError("速率限制", retry_after=0.01)
            return "success"
        
        start = time.time()
        handler.call_with_retry(failing_func)
        elapsed = time.time() - start
        
        # 应该使用 retry_after (0.01s) 而不是 base_delay (10s)
        assert elapsed < 1.0


class TestAsyncAPIErrorHandler:
    """测试异步 API 错误处理器"""
    
    def test_async_successful_call(self):
        """异步成功调用不应重试"""
        handler = APIErrorHandler()
        
        call_count = 0
        async def success_func():
            nonlocal call_count
            call_count += 1
            return "success"
        
        result = asyncio.run(handler.async_call_with_retry(success_func))
        assert result == "success"
        assert call_count == 1
    
    def test_async_retry_on_error(self):
        """异步可重试错误应触发重试"""
        config = RetryConfig(max_retries=2, base_delay=0.01, jitter=False)
        handler = APIErrorHandler(config)
        
        call_count = 0
        async def failing_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RateLimitError("速率限制")
            return "success"
        
        result = asyncio.run(handler.async_call_with_retry(failing_func))
        assert result == "success"
        assert call_count == 3


class TestRetryDecorator:
    """测试重试装饰器"""
    
    def test_decorator_success(self):
        """装饰器应正常工作"""
        call_count = 0
        
        @retry(max_retries=2, base_delay=0.01, jitter=False)
        def success_func():
            nonlocal call_count
            call_count += 1
            return "success"
        
        result = success_func()
        assert result == "success"
        assert call_count == 1
    
    def test_decorator_retry(self):
        """装饰器应在失败时重试"""
        call_count = 0
        
        @retry(max_retries=2, base_delay=0.01, jitter=False)
        def failing_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RateLimitError("速率限制")
            return "success"
        
        result = failing_func()
        assert result == "success"
        assert call_count == 3
    
    def test_async_decorator(self):
        """异步装饰器应正常工作"""
        call_count = 0
        
        @retry(max_retries=2, base_delay=0.01, jitter=False)
        async def async_func():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise RateLimitError("速率限制")
            return "success"
        
        result = asyncio.run(async_func())
        assert result == "success"
        assert call_count == 2


class TestHelperFunctions:
    """测试辅助函数"""
    
    def test_is_retryable_http_status(self):
        """测试可重试状态码判断"""
        assert is_retryable_http_status(429) is True
        assert is_retryable_http_status(500) is True
        assert is_retryable_http_status(502) is True
        assert is_retryable_http_status(503) is True
        assert is_retryable_http_status(504) is True
        assert is_retryable_http_status(200) is False
        assert is_retryable_http_status(400) is False
        assert is_retryable_http_status(404) is False
    
    def test_create_api_error_from_response_rate_limit(self):
        """429 应创建 RateLimitError"""
        error = create_api_error_from_response(
            status_code=429,
            message="Too Many Requests",
            retry_after=30.0,
        )
        assert isinstance(error, RateLimitError)
        assert error.retry_after == 30.0
    
    def test_create_api_error_from_response_timeout(self):
        """504 应创建 TimeoutError"""
        error = create_api_error_from_response(
            status_code=504,
            message="Gateway Timeout",
        )
        assert isinstance(error, TimeoutError)
    
    def test_create_api_error_from_response_retryable(self):
        """500 应创建 RetryableError"""
        error = create_api_error_from_response(
            status_code=500,
            message="Internal Server Error",
        )
        assert isinstance(error, RetryableError)
    
    def test_create_api_error_from_response_non_retryable(self):
        """400 应创建普通 APIError"""
        error = create_api_error_from_response(
            status_code=400,
            message="Bad Request",
        )
        assert type(error) is APIError


class TestDefaultErrorHandler:
    """测试默认错误处理器"""
    
    def test_default_handler_exists(self):
        """默认处理器应存在"""
        assert default_error_handler is not None
        assert isinstance(default_error_handler, APIErrorHandler)


class TestPropertyBasedRetry:
    """属性测试 - 重试行为"""
    
    @given(
        max_retries=st.integers(min_value=0, max_value=5),
        fail_count=st.integers(min_value=0, max_value=10),
    )
    @settings(max_examples=100)
    def test_retry_count_property(self, max_retries, fail_count):
        """Property: 调用次数 = min(fail_count, max_retries + 1) 或成功时的调用次数"""
        config = RetryConfig(max_retries=max_retries, base_delay=0.001, jitter=False)
        handler = APIErrorHandler(config)
        
        call_count = 0
        def func():
            nonlocal call_count
            call_count += 1
            if call_count <= fail_count:
                raise RateLimitError("速率限制")
            return "success"
        
        try:
            handler.call_with_retry(func)
            # 成功：调用次数 = fail_count + 1
            assert call_count == fail_count + 1
        except RateLimitError:
            # 失败：调用次数 = max_retries + 1
            assert call_count == max_retries + 1
    
    @given(
        base_delay=st.floats(min_value=0.001, max_value=1.0),
        max_delay=st.floats(min_value=1.0, max_value=10.0),
    )
    @settings(max_examples=100)
    def test_delay_bounds_property(self, base_delay, max_delay):
        """Property: 延迟始终在合理范围内"""
        config = RetryConfig(
            base_delay=base_delay,
            max_delay=max_delay,
            jitter=False,
        )
        
        for attempt in range(10):
            delay = config.get_delay(attempt)
            assert delay >= base_delay
            assert delay <= max_delay
