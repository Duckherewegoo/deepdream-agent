# 🌙 DeepDream 梦境生成助手 — LangGraph 重构版

> 基于 **LangGraph + PyTorch** 的工程化重构版本，由千问大模型驱动的智能梦境生成助手。

**当前版本** `2.1.0` ｜ **Python** `>=3.10` ｜ **License** GPL-3.0-or-later

______________________________________________________________________

## 🎯 项目定位

这是一个**娱乐性质的学习研究项目**，主要用途是**根据用户输入的梦境提示和上传的图片，生成梦境风格的图片**，以 Agent Web 应用的形式提供。围绕这一主用途，附带三类配套能力：

| 配套能力 | 在本项目中的角色 |
| --- | --- |
| 简单聊天功能 | 自然语言交互入口，承载梦境提示与日常对话 |
| Tools 实现 | 天气查询、科学计算器等工具，由 LangGraph 节点调度 |
| 知识库填充 | 梦境心理学与 DeepDream 算法原理的科普内容 |

**知识库填充不是 RAG**：科普内容是填充进来的，不走检索增强生成，不要按向量库 / 检索链路去理解本项目；同理，聊天与工具调用是围绕图片生成的辅助能力，不是独立的通用聊天机器人或问答系统。

### DeepDream 算法背景（概念科普，用于防止误解）

以下为**通用算法背景**，用于说明本项目属于哪一类图像生成，不作为本项目实现细节的清单：

DeepDream 源于 2015 年 Google 对卷积神经网络特征可视化的探索。它**不是文生图**：先要有一张输入图片，网络（常用 InceptionV3 这类预训练 CNN，与「技术栈」中的 backbone 一致）保持冻结，通过梯度上升迭代**更新输入图像本身**，去最大化选定层的激活值，把网络"看到"的抽象模式逐层叠加回原图，形成迷幻的超现实图案。选择浅层会得到边缘、纹理、几何图案，选择深层则浮现较完整的物体特征；实践中常配合多尺度 / 图像金字塔处理来丰富细节。

由此可以理解 README 中几处容易读错的地方：输出是**对上传图片的迭代变换**而非凭空生成的画作；「首次运行自动下载 InceptionV3 预训练模型」下载的是这个冻结的特征提取网络；「真正的瓶颈在 GPU 迭代」指的就是上述反复的梯度计算与图像更新；「5 种梦境配置」与高斯模糊、锐化等滤镜是在这条链路之上做风格分化。性能、配置与输出细节见后面各节。

______________________________________________________________________

## ✨ 功能特性与梦境类型

### 功能特性

| 特性 | 说明 |
| --- | --- |
| **5 种梦境生成** | 正常梦、美梦、噩梦、迷雾梦、疯狂梦 |
| **智能对话** | 基于千问大模型（`dashscope` 官方 SDK）的自然语言交互 |
| **知识科普** | 梦境心理学 + DeepDream 算法原理 |
| **实用工具** | 天气查询、科学计算器 |
| **工程化架构** | LangGraph 状态图 + 分层设计 |

### 梦境类型说明

| 类型 | 中文名称 | 特点 |
| --- | --- | --- |
| `normal` | 正常梦 | 基础效果，平衡真实与梦幻 |
| `sweet` | 美梦 | 柔和梦幻，高斯模糊滤镜 |
| `nightmare` | 噩梦 | 恐怖锐利，锐化滤镜 |
| `mist` | 迷雾梦 | 朦胧模糊，层次感强 |
| `crazy` | 疯狂梦 | 极致迷幻，视觉冲击强烈 |

______________________________________________________________________

## 🏗️ 架构与项目结构

工程化架构为 **LangGraph 状态图 + 分层设计**。按目录树的层次往下读，可以把它理解为一条从入口到输出的主线：`main.py` 提供 Gradio 界面与 CLI 入口 → `core/graph.py` 定义 LangGraph 图 → `node/` 下的 LLM、工具、输出三类节点承载流程 → `agent/agent.py` 的 `DreamAgent` 串起 Agent 逻辑 → `tools/` 与 `deepdream/generator.py` 提供工具与 `DeepDreamGenerator` 生成能力 → 配置由 `config/settings.py` 保留的 5 种梦境配置驱动，产物落在 `dream_outputs/`。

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

## 🚀 快速开始

### 环境要求

| 项目 | 要求 |
| --- | --- |
| Python | `>=3.10` |
| 操作系统 | Linux / macOS / Windows |
| 硬件 | NVIDIA GPU（CUDA）+ 8GB 显存可流畅运行；无 GPU 时自动降级为 CPU |
| 外部依赖 | `pytesseract` 需要系统安装 Tesseract OCR；`opencv-python` 需要系统图像库 |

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

**其余交互**均为配套能力，输入示例：

| 场景 | 输入示例 |
| --- | --- |
| 查询天气 | `查询北京的天气` |
| 科学计算 | `计算 sin(pi/2) + sqrt(16) + log(e)` |
| 知识科普 | `给我讲讲 DeepDream 算法原理` |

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

______________________________________________________________________

## ⚙️ 性能说明

- **推荐配置**：RTX 3060 Mobile + R7 5800H 可流畅运行
- **GPU 加速**：自动检测 CUDA，有 GPU 时自动使用；无 GPU 时自动降级为 CPU 运行（速度较慢）
- **内存占用**：约 2–4GB（取决于图片大小和梦境类型）
- **瓶颈提示**：单张 800×800 图片的保存耗时仅数毫秒，真正的瓶颈在 GPU 迭代（单次约 120 秒量级）。因此图片 I/O 不值得引入异步文件库，将其丢进 `asyncio.to_thread` 或 `concurrent.futures.ThreadPoolExecutor` 避免阻塞事件循环即可。

______________________________________________________________________

## 🧪 开发工作流

代码质量工具由 `pyproject.toml` 统一配置，提交前请保持全绿。

| 工具 | 配置来源 | 说明 |
| --- | --- | --- |
| `black` | `[tool.black]` | `line-length = 100`，`target-version = ['py310']` |
| `isort` | `[tool.isort]` | `profile = "black"`，`line_length = 100` |
| `pytest` | `[project.optional-dependencies.dev]` | `pytest>=7.0` |

```bash
# 格式化
black .
isort .

# 运行测试
pytest
```

______________________________________________________________________

## ⚠️ 注意事项与补充说明

本章集中收纳散落各处的警告、解释与注释性说明，往下直接翻正文即可，不必在段落之间来回对照。

### 运行与输出

- **端口**：Gradio 默认端口为 `7860`，本项目使用 Gradio 作为 Web 界面，浏览器访问 `http://localhost:7860`。
- **首次运行**会自动下载 InceptionV3 预训练模型（约 100MB），见「技术栈」的 backbone 条目。
- **疯狂梦**模式计算量较大，建议使用 GPU。
- **图片尺寸**会自动缩放到配置的最大尺寸，以保证性能；5 种梦境配置保存在 `config/settings.py`。
- **生成的图片**保存在 `dream_outputs/` 目录下，上传图片放在 `uploads/`。
- **外部依赖前置**：`pytesseract` 需要系统安装 Tesseract OCR，`opencv-python` 需要系统图像库，安装前请确认这两项就位。

### 配置与安装

- **API Key 两种方式**：在项目根目录创建 `.env`（参考 `.env.example`），或在终端 `export DASHSCOPE_API_KEY`；`.env` 中同时给出 `DASHSCOPE_BASE_URL`。密钥与接入地址按 README 原文并列保留，未对兼容性作额外约定。
- **安装方式**：`pip install -e .`（推荐，含 CLI 入口）与 `pip install -r requirements.txt`（仅运行依赖）二选一；开发依赖用 `pip install -e ".[dev]"`，含测试、格式化、导入排序工具。
- **CLI 入口**：`deepdream` 来自可编辑安装，等价的模块运行方式是 `python main.py`。

### 性能数字的读法

- 以上性能数字来自单卡开发环境的粗略观测，受图片尺寸、迭代次数与梦境类型影响，**不可作为承诺值引用**。
- 「8GB 显存」（环境要求）与「内存占用约 2–4GB」（性能说明）是两个不同口径，分别对应显存与内存，不要混为一谈。
- GPU 迭代（单次约 120 秒量级）与图片保存（数毫秒）量级差异极大，性能优化应优先看前者；算法背景见「项目定位」。

### 阅读提示

- 「项目定位」中的算法背景是通用概念科普，用于说明本项目属于"基于输入图片的迭代式特征放大"，**不是**本项目实现细节的清单；具体实现以项目结构树与 `deepdream/generator.py` 的 `DeepDreamGenerator` 为准。
- 「使用示例」里只有"生成梦境"是主用途，天气、计算、科普为配套能力；科普内容为知识库填充，不是 RAG。
- 「开发工作流」的 `black` / `isort` / `pytest` 配置均来自 `pyproject.toml`，贡献前请保持全绿。

______________________________________________________________________

## 🗄️ 已废弃

本章集中 README 明确否定的方案与不再适用的理解口径，仅作澄清留痕，不代表当前状态。

- **为图片 I/O 引入异步文件库**：性能说明明确指出图片 I/O 不值得引入异步文件库，当前做法是丢进 `asyncio.to_thread` 或 `concurrent.futures.ThreadPoolExecutor` 避免阻塞事件循环。
- **把性能数字当作承诺值引用**：性能说明明确写明"不可作为承诺值引用"，这些数字仅来自单卡开发环境的粗略观测。
- **将知识科普理解为 RAG / 检索增强生成**：项目定位已澄清，科普来自知识库填充，不走检索链路。
- **把本项目理解为文生图应用或通用聊天机器人**：项目定位已澄清，主用途是根据梦境提示与上传图片做图片生成，聊天、Tools 与知识科普均为配套能力。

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
