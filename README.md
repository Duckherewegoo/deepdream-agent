# 🌙 DeepDream 梦境生成助手 — LangGraph 重构版

> 基于 **LangGraph + PyTorch** 的工程化重构版本，由千问大模型驱动的智能梦境生成助手。

**当前版本** `2.1.0` ｜ **Python** `>=3.10` ｜ **License** GPL-3.0-or-later

______________________________________________________________________

## 🎯 项目定位

娱乐性质的学习研究项目：上传一张图片、给一句梦境提示，生成梦境风格的图片，以 Gradio Web 应用提供。聊天、Tools（天气查询、科学计算器）、知识科普（梦境心理学与 DeepDream 原理）都是围绕图片生成的配套能力。

科普内容是填充进来的，**不是 RAG**；性能数字来自单卡开发环境的粗略观测，**不作为承诺值**；聊天与工具调用也不是独立的通用聊天机器人或问答系统。

DeepDream 不是文生图：预训练 CNN（本项目用 InceptionV3）保持冻结，通过梯度上升迭代更新输入图片，放大选定层特征，形成迷幻图案。5 种梦境类型是在这条链路之上做参数与滤镜分化。

______________________________________________________________________

## 🚀 快速开始

### 环境要求

| 项目 | 要求 |
| --- | --- |
| Python | `>=3.10` |
| 操作系统 | Linux / macOS / Windows |
| 硬件 | NVIDIA GPU（CUDA）+ 8GB 显存可流畅运行；无 GPU 时自动降级为 CPU |

### 1. 安装

```bash
git clone https://github.com/DakeGinger/deepdream-langgraph.git
cd deepdream-langgraph

# 方式 A：可编辑安装（推荐，含 CLI 入口）
pip install -e .

# 方式 B：仅安装运行依赖
pip install -r requirements.txt

# 开发依赖（测试、格式化、导入排序）
pip install -e ".[dev]"
```

### 2. 配置 API Key

在项目根目录创建 `.env`（参考 `.env.example`）：

```env
DASHSCOPE_API_KEY=your_api_key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

或在终端直接导出：

```bash
export DASHSCOPE_API_KEY="your-api-key-here"
```

### 3. 运行程序

```bash
# 方式 A：pip 安装后使用 CLI 入口
deepdream

# 方式 B：模块运行
python main.py
```

浏览器访问 `http://localhost:7860`。

______________________________________________________________________

## 💡 使用示例

**生成梦境**（主用途）：

1. 上传一张图片
1. 输入：`帮我生成一个美梦`
1. 等待生成，查看结果

其余交互均为配套能力：

| 场景 | 输入示例 |
| --- | --- |
| 查询天气 | `查询北京的天气` |
| 科学计算 | `计算 sin(pi/2) + sqrt(16) + log(e)` |
| 知识科普 | `给我讲讲 DeepDream 算法原理` |

______________________________________________________________________

## ✨ 功能特性与梦境类型

| 特性 | 说明 |
| --- | --- |
| **5 种梦境生成** | 正常梦、美梦、噩梦、迷雾梦、疯狂梦 |
| **智能对话** | 基于千问大模型（`dashscope` 官方 SDK）的自然语言交互 |
| **知识科普** | 梦境心理学 + DeepDream 算法原理 |
| **实用工具** | 天气查询、科学计算器 |
| **工程化架构** | LangGraph 状态图 + 分层设计 |

| 类型 | 中文名称 | 特点 |
| --- | --- | --- |
| `normal` | 正常梦 | 基础效果，平衡真实与梦幻 |
| `sweet` | 美梦 | 柔和梦幻，高斯模糊滤镜 |
| `nightmare` | 噩梦 | 恐怖锐利，锐化滤镜 |
| `mist` | 迷雾梦 | 朦胧模糊，层次感强 |
| `crazy` | 疯狂梦 | 极致迷幻，视觉冲击强烈 |

______________________________________________________________________

## 🔧 技术栈

| 组件 | 版本 / 说明 | 来源 |
| --- | --- | --- |
| LangGraph | `>=1.2.0`，状态图编排 | `pyproject.toml` |
| LangChain | `>=1.3.0` + `langchain-core>=0.3.0` | `pyproject.toml` |
| PyTorch | `>=2.0.0` + `torchvision>=0.15.0` | `pyproject.toml` |
| DeepDream backbone | InceptionV3（预训练，约 100MB） | 首次运行自动下载 |
| LLM | `dashscope>=1.20.0`（千问官方 SDK） | `pyproject.toml` |
| Web UI | `gradio>=4.0.0` | `pyproject.toml` |
| 图像处理 | `Pillow>=9.0.0`、`numpy>=1.24.0` | `pyproject.toml` |
| 工具与网络 | `typing-extensions>=4.5.0`、`requests>=2.28.0`、`PyJWT>=2.6.0` | `pyproject.toml` |

三个版本值按 `pyproject.toml` 原样抄录。LLM 调用走 `dashscope` 官方 SDK（`node/llm_node.py`），编排由 LangGraph 状态图完成；LangChain 系依赖在 `pyproject.toml` 中声明，不把全链路理解为 LangChain 调用链。

______________________________________________________________________

## 🏗️ 架构与目录树

LangGraph 状态图 + 分层设计：`main.py` 提供 Gradio 界面与 CLI 入口，`core/graph.py` 定义图，`node/` 下的 LLM、工具、输出三类节点承载流程，`agent/agent.py` 的 `DreamAgent` 串起 Agent 逻辑，`tools/` 与 `deepdream/generator.py` 提供工具与 `DeepDreamGenerator` 生成能力，配置由 `config/settings.py` 的 5 种梦境配置驱动，产物落在 `dream_outputs/`。

```text
deepdream_project/
├── pyproject.toml            # 项目元数据与依赖声明（PEP 621）
├── requirements.txt          # 依赖清单（pip 直装时使用）
├── main.py                   # 主程序入口（Gradio 界面 + CLI 入口）
├── uploads/                  # 上传图片目录
├── dream_outputs/            # 梦境输出目录
├── docs/adr/                 # ADR架构文档
└── deepdream/
    ├── __init__.py
    └── src/
        ├── __init__.py
        ├── core/             # 核心模块
        │   ├── __init__.py
        │   └── graph.py      # LangGraph 图定义
        ├── node/             # 节点实现
        │   ├── __init__.py
        │   ├── llm_node.py   # LLM 节点（千问官方 SDK）
        │   ├── tool_node.py  # 工具执行节点
        │   └── output_node.py # 输出节点
        ├── agent/            # Agent 逻辑
        │   ├── __init__.py
        │   └── agent.py      # DreamAgent 类
        ├── tools/            # 工具模块
        │   ├── __init__.py
        │   ├── weather.py    # 天气查询工具
        │   ├── calculator.py # 科学计算器工具
        │   └── dream_gen.py  # 梦境生成 + 知识科普工具
        ├── deepdream/        # DeepDream 算法（PyTorch）
        │   ├── __init__.py
        │   └── generator.py  # DeepDreamGenerator 类
        └── config/           # 配置模块
            ├── __init__.py
            └── settings.py   # 梦境配置（保留原有 5 种配置）
```

______________________________________________________________________

## ⚙️ 性能说明

RTX 3060 Mobile + R7 5800H 可流畅运行，自动检测 CUDA，无 GPU 时降级 CPU（速度较慢）；内存占用约 2–4GB，取决于图片大小与梦境类型。瓶颈在 GPU 迭代（单次约 120 秒量级），不在图片 I/O。

______________________________________________________________________

## 🧪 开发工作流

代码质量工具由 `pyproject.toml` 统一配置，提交前请保持全绿。

| 工具 | 配置来源 | 说明 |
| --- | --- | --- |
| `black` | `[tool.black]` | `line-length = 120`，`target-version = ['py310']` |
| `isort` | `[tool.isort]` | `profile = "black"`，`line_length = 120` |
| `ruff` | `[tool.ruff]` | `line-length = 120`，`target-version = "py310"` |
| `pytest` | `[tool.pytest.ini_options]` | `pytest>=7.0`，`testpaths = ["tests"]`，`asyncio_mode = "auto"` |

```bash
# 格式化
black .
isort .

# 静态检查
ruff check .

# 运行测试
pytest
```

______________________________________________________________________

## 🤝 贡献

欢迎 Issue 和 PR。提交前请确保：

- `pytest` 通过
- `black` / `isort` 无格式改动
- 新增功能附带测试

______________________________________________________________________

## 📄 License

本项目以 **GNU GPL v3.0 或更高版本（GPL-3.0-or-later）** 发布。

- 完整许可证文本见仓库根目录 `LICENSE` 文件
- 修改本项目代码时，须保留原作者署名并标注修改之处
- 本软件按「原样」提供，不附带任何明示或暗示的担保

______________________________________________________________________

Made with ❤️ by DakeGinger
