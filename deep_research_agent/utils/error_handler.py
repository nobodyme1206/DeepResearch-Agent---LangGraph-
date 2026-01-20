"""错误处理模块 - 实现 API 错误处理和指数退避重试

提供统一的错误处理机制，支持指数退避重试策略。
"""

import asyncio
import functools
import logging
import random
import time
from typing import (
    Any,
    Callable,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
)

logger = logging.getLogger(__name__)

# 类型变量
T = TypeVar("T")

# 默认配置
DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY = 1.0  # 秒
DEFAULT_MAX_DELAY = 60.0  # 秒
DEFAULT_EXPONENTIAL_BASE = 2.0
DEFAULT_JITTER = True


class APIError(Exception):
    """API 调用错误基类"""
    
    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        response: Optional[Any] = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.response = response
    
    def __str__(self) -> str:
        if self.status_code:
            return f"APIError({self.status_code}): {self.message}"
        return f"APIError: {self.message}"


class RateLimitError(APIError):
    """API 速率限制错误"""
    
    def __init__(
        self,
        message: str = "API 速率限制",
        retry_after: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class NetworkError(APIError):
    """网络连接错误"""
    pass


class TimeoutError(APIError):
    """请求超时错误"""
    pass


class RetryableError(APIError):
    """可重试的错误"""
    pass


# 默认可重试的异常类型
DEFAULT_RETRYABLE_EXCEPTIONS: Tuple[Type[Exception], ...] = (
    RateLimitError,
    NetworkError,
    TimeoutError,
    RetryableError,
    ConnectionError,
    TimeoutError,
)


def calculate_delay(
    attempt: int,
    base_delay: float = DEFAULT_BASE_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
    exponential_base: float = DEFAULT_EXPONENTIAL_BASE,
    jitter: bool = DEFAULT_JITTER,
) -> float:
    """计算指数退避延迟时间
    
    Args:
        attempt: 当前尝试次数（从 0 开始）
        base_delay: 基础延迟时间（秒）
        max_delay: 最大延迟时间（秒）
        exponential_base: 指数基数
        jitter: 是否添加随机抖动
        
    Returns:
        float: 计算出的延迟时间（秒）
    """
    # 计算指数退避延迟
    delay = base_delay * (exponential_base ** attempt)
    
    # 限制最大延迟
    delay = min(delay, max_delay)
    
    # 添加随机抖动以避免惊群效应
    if jitter:
        delay = delay * (0.5 + random.random())
    
    return delay


class RetryConfig:
    """重试配置类"""
    
    def __init__(
        self,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_delay: float = DEFAULT_BASE_DELAY,
        max_delay: float = DEFAULT_MAX_DELAY,
        exponential_base: float = DEFAULT_EXPONENTIAL_BASE,
        jitter: bool = DEFAULT_JITTER,
        retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None,
    ):
        """初始化重试配置
        
        Args:
            max_retries: 最大重试次数
            base_delay: 基础延迟时间（秒）
            max_delay: 最大延迟时间（秒）
            exponential_base: 指数基数
            jitter: 是否添加随机抖动
            retryable_exceptions: 可重试的异常类型元组
        """
        self.max_retries = max(0, max_retries)
        self.base_delay = max(0.0, base_delay)
        self.max_delay = max(base_delay, max_delay)
        self.exponential_base = max(1.0, exponential_base)
        self.jitter = jitter
        self.retryable_exceptions = retryable_exceptions or DEFAULT_RETRYABLE_EXCEPTIONS
    
    def get_delay(self, attempt: int) -> float:
        """获取指定尝试次数的延迟时间"""
        return calculate_delay(
            attempt=attempt,
            base_delay=self.base_delay,
            max_delay=self.max_delay,
            exponential_base=self.exponential_base,
            jitter=self.jitter,
        )


class APIErrorHandler:
    """API 错误处理器
    
    提供统一的 API 错误处理和重试机制。
    
    Attributes:
        config: 重试配置
    """
    
    def __init__(self, config: Optional[RetryConfig] = None):
        """初始化错误处理器
        
        Args:
            config: 重试配置，如果为 None 则使用默认配置
        """
        self.config = config or RetryConfig()
    
    def call_with_retry(
        self,
        func: Callable[..., T],
        *args,
        on_retry: Optional[Callable[[int, Exception], None]] = None,
        **kwargs,
    ) -> T:
        """同步调用函数并在失败时重试
        
        Args:
            func: 要调用的函数
            *args: 函数参数
            on_retry: 重试时的回调函数，接收 (attempt, exception) 参数
            **kwargs: 函数关键字参数
            
        Returns:
            T: 函数返回值
            
        Raises:
            Exception: 当所有重试都失败时抛出最后一个异常
        """
        last_exception: Optional[Exception] = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                return func(*args, **kwargs)
            except self.config.retryable_exceptions as e:
                last_exception = e
                
                if attempt < self.config.max_retries:
                    # 检查是否有 retry_after 提示
                    delay = self._get_retry_delay(e, attempt)
                    
                    logger.warning(
                        f"调用失败 (尝试 {attempt + 1}/{self.config.max_retries + 1}): {e}. "
                        f"将在 {delay:.2f} 秒后重试..."
                    )
                    
                    if on_retry:
                        on_retry(attempt, e)
                    
                    time.sleep(delay)
                else:
                    logger.error(
                        f"调用失败，已达到最大重试次数 ({self.config.max_retries + 1}): {e}"
                    )
            except Exception as e:
                # 不可重试的异常直接抛出
                logger.error(f"调用失败（不可重试）: {e}")
                raise
        
        # 所有重试都失败
        if last_exception:
            raise last_exception
        
        # 理论上不会到达这里
        raise RuntimeError("重试逻辑错误")
    
    async def async_call_with_retry(
        self,
        func: Callable[..., T],
        *args,
        on_retry: Optional[Callable[[int, Exception], None]] = None,
        **kwargs,
    ) -> T:
        """异步调用函数并在失败时重试
        
        Args:
            func: 要调用的异步函数
            *args: 函数参数
            on_retry: 重试时的回调函数，接收 (attempt, exception) 参数
            **kwargs: 函数关键字参数
            
        Returns:
            T: 函数返回值
            
        Raises:
            Exception: 当所有重试都失败时抛出最后一个异常
        """
        last_exception: Optional[Exception] = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                else:
                    return func(*args, **kwargs)
            except self.config.retryable_exceptions as e:
                last_exception = e
                
                if attempt < self.config.max_retries:
                    delay = self._get_retry_delay(e, attempt)
                    
                    logger.warning(
                        f"异步调用失败 (尝试 {attempt + 1}/{self.config.max_retries + 1}): {e}. "
                        f"将在 {delay:.2f} 秒后重试..."
                    )
                    
                    if on_retry:
                        on_retry(attempt, e)
                    
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        f"异步调用失败，已达到最大重试次数 ({self.config.max_retries + 1}): {e}"
                    )
            except Exception as e:
                logger.error(f"异步调用失败（不可重试）: {e}")
                raise
        
        if last_exception:
            raise last_exception
        
        raise RuntimeError("重试逻辑错误")
    
    def _get_retry_delay(self, exception: Exception, attempt: int) -> float:
        """获取重试延迟时间
        
        如果异常包含 retry_after 信息，则使用该值；
        否则使用指数退避计算。
        
        Args:
            exception: 异常对象
            attempt: 当前尝试次数
            
        Returns:
            float: 延迟时间（秒）
        """
        # 检查是否有 retry_after 提示
        if isinstance(exception, RateLimitError) and exception.retry_after:
            return exception.retry_after
        
        return self.config.get_delay(attempt)


def retry(
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
    exponential_base: float = DEFAULT_EXPONENTIAL_BASE,
    jitter: bool = DEFAULT_JITTER,
    retryable_exceptions: Optional[Tuple[Type[Exception], ...]] = None,
    on_retry: Optional[Callable[[int, Exception], None]] = None,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """重试装饰器
    
    为函数添加自动重试功能。
    
    Args:
        max_retries: 最大重试次数
        base_delay: 基础延迟时间（秒）
        max_delay: 最大延迟时间（秒）
        exponential_base: 指数基数
        jitter: 是否添加随机抖动
        retryable_exceptions: 可重试的异常类型元组
        on_retry: 重试时的回调函数
        
    Returns:
        装饰器函数
        
    Example:
        @retry(max_retries=3, base_delay=1.0)
        def call_api():
            # API 调用代码
            pass
    """
    config = RetryConfig(
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        exponential_base=exponential_base,
        jitter=jitter,
        retryable_exceptions=retryable_exceptions,
    )
    handler = APIErrorHandler(config)
    
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            return handler.call_with_retry(func, *args, on_retry=on_retry, **kwargs)
        
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            return await handler.async_call_with_retry(
                func, *args, on_retry=on_retry, **kwargs
            )
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator


def is_retryable_http_status(status_code: int) -> bool:
    """判断 HTTP 状态码是否可重试
    
    Args:
        status_code: HTTP 状态码
        
    Returns:
        bool: 如果状态码表示可重试的错误则返回 True
    """
    # 429: Too Many Requests (速率限制)
    # 500: Internal Server Error
    # 502: Bad Gateway
    # 503: Service Unavailable
    # 504: Gateway Timeout
    return status_code in (429, 500, 502, 503, 504)


def create_api_error_from_response(
    status_code: int,
    message: str,
    response: Optional[Any] = None,
    retry_after: Optional[float] = None,
) -> APIError:
    """根据响应创建适当的 API 错误
    
    Args:
        status_code: HTTP 状态码
        message: 错误消息
        response: 原始响应对象
        retry_after: 重试等待时间（秒）
        
    Returns:
        APIError: 适当类型的 API 错误
    """
    if status_code == 429:
        return RateLimitError(
            message=message,
            status_code=status_code,
            response=response,
            retry_after=retry_after,
        )
    elif status_code in (408, 504):
        return TimeoutError(
            message=message,
            status_code=status_code,
            response=response,
        )
    elif is_retryable_http_status(status_code):
        return RetryableError(
            message=message,
            status_code=status_code,
            response=response,
        )
    else:
        return APIError(
            message=message,
            status_code=status_code,
            response=response,
        )


# 创建默认的错误处理器实例
default_error_handler = APIErrorHandler()
