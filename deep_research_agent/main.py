"""主入口文件 - 整合所有组件并提供程序入口

实现 Requirements 10.1 的 CLI 入口功能。
"""

import sys

from deep_research_agent.cli import main


def run() -> None:
    """程序入口点
    
    用于 pyproject.toml 中的 console_scripts 入口点配置。
    """
    sys.exit(main())


if __name__ == "__main__":
    run()
