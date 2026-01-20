"""DeepResearch Agent - 基于 LangGraph 的自动化深度研究智能体"""

__version__ = "0.1.0"

from deep_research_agent.cli import (
    DeepResearchCLI,
    ProgressDisplay,
    main,
    create_parser,
)
from deep_research_agent.config import Config, get_config, load_config
from deep_research_agent.state import (
    ResearchState,
    SubQuestion,
    SearchResult,
    Finding,
    create_initial_state,
)
from deep_research_agent.workflow import (
    ResearchWorkflow,
    create_research_workflow,
)

__all__ = [
    # Version
    "__version__",
    # CLI
    "DeepResearchCLI",
    "ProgressDisplay",
    "main",
    "create_parser",
    # Config
    "Config",
    "get_config",
    "load_config",
    # State
    "ResearchState",
    "SubQuestion",
    "SearchResult",
    "Finding",
    "create_initial_state",
    # Workflow
    "ResearchWorkflow",
    "create_research_workflow",
]
