"""命令行界面模块 - 提供 CLI 交互功能

支持交互模式和单次查询模式，实现中文进度显示。
实现 Requirements 10.1, 10.2, 10.3, 10.4, 11.3 的用户交互功能。
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, List

from deep_research_agent.config import Config, get_config
from deep_research_agent.workflow.graph import ResearchWorkflow, create_research_workflow
from deep_research_agent.state import ResearchState


# 中文进度消息
MESSAGES = {
    "welcome": "欢迎使用 DeepResearch Agent - 深度研究智能体",
    "version": "版本: {version}",
    "config_loaded": "✓ 配置加载成功",
    "config_error": "✗ 配置错误: {error}",
    "start_research": "开始研究主题: {topic}",
    "planning": "📋 正在生成研究计划...",
    "searching": "🔍 正在搜索相关信息...",
    "analyzing": "📊 正在分析搜索结果...",
    "evaluating": "🔄 正在评估研究完整性...",
    "writing": "✍️ 正在生成研究报告...",
    "complete": "✅ 研究完成！",
    "report_saved": "📄 报告已保存至: {path}",
    "iteration": "迭代 {current}/{max}",
    "findings_count": "已发现 {count} 条关键信息",
    "error": "❌ 错误: {error}",
    "interactive_prompt": "请输入研究主题 (输入 'quit' 或 'exit' 退出): ",
    "goodbye": "感谢使用，再见！",
    "no_topic": "请提供研究主题",
    "invalid_files": "警告: 以下文件不存在或无法访问: {files}",
}


class ProgressDisplay:
    """进度显示器
    
    用于在 CLI 中显示研究进度，支持中文消息。
    """
    
    def __init__(self, verbose: bool = True):
        """初始化进度显示器
        
        Args:
            verbose: 是否显示详细信息
        """
        self.verbose = verbose
        self._current_step = ""
    
    def show(self, message_key: str, **kwargs) -> None:
        """显示进度消息
        
        Args:
            message_key: 消息键名
            **kwargs: 消息格式化参数
        """
        if not self.verbose:
            return
        
        message = MESSAGES.get(message_key, message_key)
        if kwargs:
            message = message.format(**kwargs)
        
        print(message)
    
    def show_step(self, step: str) -> None:
        """显示当前步骤
        
        Args:
            step: 步骤名称 (planner, search, analyze, evaluate, write)
        """
        step_messages = {
            "planner": "planning",
            "search": "searching",
            "analyze": "analyzing",
            "evaluate": "evaluating",
            "write": "writing",
        }
        
        message_key = step_messages.get(step)
        if message_key and message_key != self._current_step:
            self._current_step = message_key
            self.show(message_key)
    
    def show_iteration(self, current: int, max_iter: int) -> None:
        """显示迭代进度
        
        Args:
            current: 当前迭代次数
            max_iter: 最大迭代次数
        """
        if self.verbose:
            self.show("iteration", current=current, max=max_iter)
    
    def show_findings(self, count: int) -> None:
        """显示发现数量
        
        Args:
            count: 发现数量
        """
        if self.verbose:
            self.show("findings_count", count=count)
    
    def show_error(self, error: str) -> None:
        """显示错误消息
        
        Args:
            error: 错误信息
        """
        self.show("error", error=error)
    
    def show_complete(self, report_path: Optional[str] = None) -> None:
        """显示完成消息
        
        Args:
            report_path: 报告保存路径
        """
        self.show("complete")
        if report_path:
            self.show("report_saved", path=report_path)


class DeepResearchCLI:
    """DeepResearch Agent 命令行界面
    
    提供交互模式和单次查询模式的 CLI 接口。
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        verbose: bool = True,
    ):
        """初始化 CLI
        
        Args:
            config: 配置对象，如果为 None 则自动加载
            verbose: 是否显示详细进度信息
        """
        self.config = config
        self.verbose = verbose
        self.progress = ProgressDisplay(verbose=verbose)
        self._workflow: Optional[ResearchWorkflow] = None
    
    @property
    def workflow(self) -> ResearchWorkflow:
        """获取工作流实例（延迟初始化）"""
        if self._workflow is None:
            self._workflow = create_research_workflow(
                config=self.config,
                use_llm_routing=False,
            )
        return self._workflow
    
    def validate_files(self, files: List[str]) -> List[str]:
        """验证文件路径
        
        Args:
            files: 文件路径列表
            
        Returns:
            有效的文件路径列表
        """
        valid_files = []
        invalid_files = []
        
        for file_path in files:
            path = Path(file_path)
            if path.exists() and path.is_file():
                valid_files.append(str(path.absolute()))
            else:
                invalid_files.append(file_path)
        
        if invalid_files:
            self.progress.show("invalid_files", files=", ".join(invalid_files))
        
        return valid_files
    
    def run_research(
        self,
        topic: str,
        files: Optional[List[str]] = None,
        max_iterations: int = 5,
    ) -> Optional[ResearchState]:
        """执行研究任务
        
        Args:
            topic: 研究主题
            files: 用户提供的文件列表
            max_iterations: 最大迭代次数
            
        Returns:
            最终研究状态，如果失败则返回 None
        """
        self.progress.show("start_research", topic=topic)
        
        # 验证文件
        valid_files = self.validate_files(files or [])
        
        try:
            # 使用流式执行以显示进度
            final_state = None
            
            for state_update in self.workflow.stream(
                topic=topic,
                user_files=valid_files,
                max_iterations=max_iterations,
            ):
                # 获取当前节点名称
                for node_name, state in state_update.items():
                    self.progress.show_step(node_name)
                    
                    # 显示迭代进度
                    if "iteration" in state:
                        self.progress.show_iteration(
                            state["iteration"],
                            state.get("max_iterations", max_iterations),
                        )
                    
                    # 显示发现数量
                    if "findings" in state:
                        self.progress.show_findings(len(state["findings"]))
                    
                    final_state = state
            
            # 显示完成信息
            if final_state:
                self.progress.show_complete(
                    report_path=final_state.get("report_path")
                )
            
            return final_state
            
        except Exception as e:
            self.progress.show_error(str(e))
            return None
    
    def run_interactive(self) -> None:
        """运行交互模式
        
        持续接受用户输入，直到用户输入 'quit' 或 'exit'。
        """
        self.progress.show("welcome")
        
        while True:
            try:
                # 获取用户输入
                topic = input(f"\n{MESSAGES['interactive_prompt']}").strip()
                
                # 检查退出命令
                if topic.lower() in ("quit", "exit", "q"):
                    self.progress.show("goodbye")
                    break
                
                # 检查空输入
                if not topic:
                    self.progress.show("no_topic")
                    continue
                
                # 执行研究
                self.run_research(topic)
                
            except KeyboardInterrupt:
                print()  # 换行
                self.progress.show("goodbye")
                break
            except EOFError:
                self.progress.show("goodbye")
                break
    
    def run_single(
        self,
        topic: str,
        files: Optional[List[str]] = None,
        max_iterations: int = 5,
    ) -> int:
        """运行单次查询模式
        
        Args:
            topic: 研究主题
            files: 用户提供的文件列表
            max_iterations: 最大迭代次数
            
        Returns:
            退出码，0 表示成功，1 表示失败
        """
        result = self.run_research(
            topic=topic,
            files=files,
            max_iterations=max_iterations,
        )
        
        return 0 if result and result.get("report") else 1


def create_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器
    
    Returns:
        配置好的 ArgumentParser 实例
    """
    parser = argparse.ArgumentParser(
        prog="deep-research",
        description="DeepResearch Agent - 基于 LangGraph 的自动化深度研究智能体",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单次查询模式
  deep-research "人工智能的发展趋势"
  
  # 带文件输入
  deep-research "市场分析" -f report.pdf data.txt
  
  # 交互模式
  deep-research -i
  
  # 指定最大迭代次数
  deep-research "量子计算" --max-iterations 3
""",
    )
    
    # 位置参数
    parser.add_argument(
        "topic",
        nargs="?",
        help="研究主题（交互模式下可省略）",
    )
    
    # 可选参数
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="启动交互模式",
    )
    
    parser.add_argument(
        "-f", "--files",
        nargs="+",
        default=[],
        help="附加的本地文件路径（支持 PDF, TXT, MD, DOCX）",
    )
    
    parser.add_argument(
        "-m", "--max-iterations",
        type=int,
        default=5,
        help="最大研究迭代次数（默认: 5）",
    )
    
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        help="报告输出目录（默认: ./reports）",
    )
    
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="静默模式，减少输出信息",
    )
    
    parser.add_argument(
        "-v", "--version",
        action="version",
        version="%(prog)s 0.1.0",
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="启用调试日志",
    )
    
    return parser


def setup_logging(debug: bool = False) -> None:
    """配置日志
    
    Args:
        debug: 是否启用调试级别日志
    """
    level = logging.DEBUG if debug else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def main(args: Optional[List[str]] = None) -> int:
    """CLI 主入口函数
    
    Args:
        args: 命令行参数列表，如果为 None 则使用 sys.argv
        
    Returns:
        退出码
    """
    parser = create_parser()
    parsed_args = parser.parse_args(args)
    
    # 配置日志
    setup_logging(debug=parsed_args.debug)
    
    # 加载配置
    try:
        config = get_config(validate=True)
    except ValueError as e:
        print(MESSAGES["config_error"].format(error=str(e)))
        return 1
    
    # 如果指定了输出目录，更新配置
    if parsed_args.output_dir:
        config.output_dir = parsed_args.output_dir
    
    # 创建 CLI 实例
    cli = DeepResearchCLI(
        config=config,
        verbose=not parsed_args.quiet,
    )
    
    # 显示配置加载成功
    if not parsed_args.quiet:
        print(MESSAGES["config_loaded"])
    
    # 运行模式选择
    if parsed_args.interactive:
        cli.run_interactive()
        return 0
    elif parsed_args.topic:
        return cli.run_single(
            topic=parsed_args.topic,
            files=parsed_args.files,
            max_iterations=parsed_args.max_iterations,
        )
    else:
        # 没有提供主题且不是交互模式，显示帮助
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
