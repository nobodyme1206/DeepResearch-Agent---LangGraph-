# DeepResearch Agent 🔍

基于 LangGraph 框架的自动化深度研究智能体，能够自动执行多步骤网络研究任务，生成结构化的中文研究报告。

## ✨ 功能特性

- **多 Agent 协作**：采用 Supervisor 模式协调 Planner、Search、Analyzer、Writer 四个专业化子 Agent
- **智能研究规划**：自动将研究主题分解为 3-7 个子问题，按优先级执行
- **网络搜索与内容提取**：集成 Tavily API 进行网络搜索，自动提取网页正文内容
- **多格式文件支持**：支持 PDF、TXT、MD、DOCX 格式的本地文件作为研究素材
- **迭代式研究**：自动识别知识空白，进行多轮迭代研究（最多 5 轮）
- **中文报告生成**：生成包含执行摘要、主要发现、详细分析、信息来源的 Markdown 格式报告

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Interface (CLI)                      │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                     DeepResearch Supervisor                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐              │
│  │   Planner   │  │  Evaluator  │  │   Router    │              │
│  └─────────────┘  └─────────────┘  └─────────────┘              │
└─────────────────────────────────────────────────────────────────┘
                                  │
                    ┌─────────────┼─────────────┐
                    ▼             ▼             ▼
            ┌───────────┐ ┌───────────┐ ┌───────────┐
            │  Search   │ │ Analyzer  │ │  Writer   │
            │   Agent   │ │   Agent   │ │   Agent   │
            └───────────┘ └───────────┘ └───────────┘
```

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置环境变量

复制 `.env.example` 为 `.env` 并填入 API 密钥：

```bash
cp .env.example .env
```

需要配置：
- `LLM_API_KEY`：LLM API 密钥
- `TAVILY_API_KEY`：Tavily 搜索 API 密钥（从 https://tavily.com 获取）

### 运行研究

```bash
# 单次查询模式
python -m deep_research_agent.main "人工智能发展趋势"

# 带文件输入
python -m deep_research_agent.main "市场分析" -f report.pdf data.txt

# 交互模式
python -m deep_research_agent.main -i

# 指定最大迭代次数
python -m deep_research_agent.main "量子计算" --max-iterations 3
```

## 📁 项目结构

```
deep_research_agent/
├── agents/                 # Agent 实现
│   ├── planner.py         # 研究计划生成
│   ├── search_agent.py    # 网络搜索
│   ├── analyzer.py        # 信息分析
│   └── writer.py          # 报告生成
├── tools/                  # 工具模块
│   ├── search.py          # Tavily 搜索封装
│   ├── web_fetch.py       # 网页内容提取
│   └── file_reader.py     # 文件读取
├── workflow/               # 工作流
│   ├── graph.py           # LangGraph 工作流图
│   ├── supervisor.py      # Supervisor 路由
│   └── evaluator.py       # 研究完整性评估
├── utils/                  # 工具函数
│   └── error_handler.py   # 错误处理与重试
├── config.py              # 配置管理
├── state.py               # 状态定义
├── cli.py                 # 命令行界面
└── main.py                # 主入口
```

## 🧪 运行测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行特定模块测试
pytest tests/test_planner.py -v
```

## 📊 示例报告

运行后会在 `reports/` 目录生成 Markdown 格式的研究报告，包含：
- 执行摘要
- 研究背景
- 主要发现
- 详细分析
- 信息来源

## 🛠️ 技术栈

- **框架**：LangGraph、LangChain
- **LLM**：Qwen3-235B-Instruct（可配置其他 OpenAI 兼容 API）
- **搜索**：Tavily API
- **网页解析**：BeautifulSoup4
- **文件处理**：PyPDF、python-docx
- **测试**：pytest、hypothesis

## 📝 License

MIT License
