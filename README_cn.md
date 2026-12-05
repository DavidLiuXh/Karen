# Karen

[English](README.md) | 简体中文

一个记得你的背景、帮你把想法变成结果的个人 Agent。

告诉 Karen 你想做什么。它会查找相关记忆，必要时追问缺失信息，再使用工具完成研究、整理和交付。你可以在终端中与它交流。

## 为什么构建 Karen？

使用 Agent 时，用户常常需要反复交代背景，把模糊想法整理成精确提示词，还要亲自衔接工作的各个步骤。Karen 希望在持续使用中减少这些负担。

它的设计重点，是让**个人背景、真实意图与任务交付**衔接起来：

- **跨任务的个人记忆。** 按需找回相关偏好与历史事件，同时保持无关任务的对话隔离。
- **执行前的必要澄清。** 保留原始请求和你的回答，围绕目标能否执行来补充必要信息。
- **随目标组织的执行。** DynamicAgentGraph 为已确认的目标动态生成任务图，用明确的数据依赖组织模型与工具调用，让新目标可以组合已有能力，无需逐个手写工作流。
- **能够复用的工作经验。** 将已完成的工作提炼为经核验的流程，让适用的新请求使用本轮参数与权限复用。

这些选择让 Karen 围绕与用户的长期协作来组织能力。主动发现问题并推进工作，是后续的发展方向。

## 你可以用它做什么

- **记住背景：** 保存个人偏好，回顾过去的交流。
- **完成工作：** 研究主题，将结果整理为文字或 HTML 文件。
- **管理任务：** 同时推进独立任务，安排周期性请求。
- **复用流程：** 适用的请求可以复用已核验的工作流程。
- **查看过程：** 在本地页面检查决策、工具调用和执行结果。

```text
我喜欢历史、考古和骑行。
我有哪些爱好？
整理今天的 GitHub Trending 项目，保存到 /tmp/trending.html。
/schedule 每天中午12点整理最新科技新闻。
```

Karen 仍在持续开发中。任务效果取决于可用工具和模型判断，终端可选用已有记忆主动查找并通知你相关的公开信息。

## 架构

Karen 负责上下文、澄清与任务管理。**[DynamicAgentGraph](https://github.com/DavidLiuXh/DynamicAgentGraph) 是将这些判断转化为实际工作的执行基础。** 它的核心设计，是把目标驱动的图生成与程序化校验、执行连接起来：

- **根据目标生成结构。** 规划器选择已注册能力，以结构化任务图定义步骤、依赖和状态，在适用时安排并行工作。
- **行动前校验。** 代码检查工具版本、输入输出契约、依赖、权限与资源限制，通过后编译为 LangGraph 执行；无效候选图会收到有次数限制的修复反馈。
- **让经验具有可执行的形式。** 已记录的任务图为 Karen 提炼可复用流程提供结构基础；复用图仍经过相同的授权与校验边界。

Karen 依靠这一层完成从理解请求到协同执行、从单次任务到流程复用的衔接。

```mermaid
flowchart TB
    subgraph ENTRY["交互入口"]
        direction LR
        U(["用户请求"])
        S(["定时触发"])
    end

    subgraph KAREN["Karen · 上下文与任务协调"]
        direction LR
        T["任务管理<br/>排队 · 独立会话 · 取消"] --> I["理解与澄清<br/>路由 · 召回 · 补齐必要信息"]
        I -->|GoalSpec| W{"已核验流程<br/>匹配与参数绑定"}
    end

    subgraph DAG["DynamicAgentGraph · 执行基础"]
        direction LR
        P["规划任务图"] --> V["校验执行图<br/>契约 · 权限 · 预算"]
        V --> E["通过 LangGraph 执行<br/>模型 · 工具 · 并行步骤"]
    end

    U --> T
    S --> T
    M[("个人记忆<br/>m1 · m2 · m3")] -->|相关背景| I
    I -->|直接回答| R(["结果交付"])
    W -->|重新规划| P
    W -->|复用执行图| V
    E --> R
    R -. 后台更新 .-> M
    E -. 执行记录 .-> O["运行观测<br/>决策 · 调用 · 产物"]

    classDef input fill:#F1F5F9,stroke:#94A3B8,color:#0F172A
    classDef core fill:#EFF6FF,stroke:#3B82F6,color:#1E3A8A
    classDef engine fill:#F5F3FF,stroke:#8B5CF6,color:#4C1D95
    classDef memory fill:#ECFDF5,stroke:#10B981,color:#065F46
    classDef result fill:#0F766E,stroke:#0F766E,color:#FFFFFF
    classDef observe fill:#FFFBEB,stroke:#D97706,color:#78350F
    class U input
    class T,I,W core
    class P,V,E engine
    class M memory
    class R result
    class O observe
    style ENTRY fill:#F8FAFC,stroke:#CBD5E1,color:#334155
    style KAREN fill:#F8FBFF,stroke:#93C5FD,color:#1E40AF
    style DAG fill:#FAF8FF,stroke:#A78BFA,stroke-width:2px,color:#5B21B6
    class S input
```

实线表示请求与执行流程，虚线表示后台更新与诊断记录。复用执行图与新规划的图经过相同的校验和执行边界。

## 快速开始

需要 Python 3.11 或 3.12、[uv](https://docs.astral.sh/uv/getting-started/installation/)、[Ollama](https://ollama.com/download) 和 DeepSeek API 密钥。

**1. 从源码安装。** 两个仓库需放在相邻目录：

```bash
git clone https://github.com/DavidLiuXh/DynamicAgentGraph.git
git clone https://github.com/DavidLiuXh/Karen.git
cd Karen
uv sync --python 3.12
```

**2. 准备记忆向量模型。** 启动 Ollama 后下载模型：

```bash
ollama pull bge-m3:latest
```

**3. 配置密钥。** 在 Karen 目录创建 `.env`：

```dotenv
DEEPSEEK_API_KEY=your_deepseek_api_key
TAVILY_API_KEY=your_tavily_api_key
KAREN_WEB_SEARCH_PROVIDER=deepseek
```

终端与微信共用 `DEEPSEEK_API_KEY` 启用独立的 DeepSeek 网页搜索（`deepseek.search`）和 Markdown 抓取（`deepseek.fetch`）。设置 `KAREN_WEB_SEARCH_PROVIDER=deepseek`（默认）或 `tavily` 可选择优先搜索供应商。首选供应商不可用时，规划器可选择另一个已注册的供应商。Tavily 需要 `TAVILY_API_KEY`。只要 `deepseek.fetch` 可用，网页正文默认由它读取，抓取优先级独立于搜索偏好。需要重定向后的最终地址或提取元数据时可用 `web.read_page`，需要原始标记时使用获授权的原始抓取工具。DeepSeek 对返回结果的独立 API 调用计费。[DeepSeek API 使用指南](https://api-docs.deepseek.com/zh-cn/guides/search/)

`.env` 已被 Git 忽略。更新配置后请重启 Karen。

**4. 启动 Karen：**

```bash
uv run --env-file .env karen --observe
```

打开终端打印的观测地址，通常为 `http://127.0.0.1:8765/`。只使用终端时可省略 `--observe`；使用 `--timezone Asia/Shanghai` 可显式指定时区。

## 日常使用

终端采用统一阅读宽度、任务标题、独立文件交付区和输入状态栏，后台回复会保留正在编辑的内容。可用 `/task ID` 回看已保存的轮次与文件，`NO_COLOR` 可禁用颜色。

| 命令 | 用途 |
| --- | --- |
| `/new 内容` | 发起独立任务 |
| `/tasks` | 查看任务及编号 |
| `/reply ID 回答` | 继续指定任务：澄清、追问或修改交付物 |
| `/use ID` | 为下一次输入选择任务 |
| `/cancel ID` | 取消当前轮次 |
| `/finish ID` | 显式结束任务 |
| `/schedule 内容` | 用自然语言创建或修改定时规则 |
| `/schedule list` | 查看定时规则 |
| `/exit` | 退出 Karen |

后续追问保留任务编号与上下文，独立话题创建隔离任务；可用 `/new` 强制新建。任务与轮次历史目前保存在内存中，重启不会恢复全部任务。

定时规则会跨重启保存，但**仅在 Karen 运行期间触发**，错过的周期不会补跑。

通过 `uv run --env-file .env karen --proactive-todos` 启动后，Karen 会从新的终端对话中发现明确承诺。每天当地时间 09:00 后展示最多五条建议，当日 09:00 后首次启动时也会检查。用 `/todo` 查看待办，`/todo accept ID` 提交任务，`/todo done ID` 标记完成，或用 `/todo dismiss ID` 停止提醒。

使用 `uv run --env-file .env karen --proactive-discovery` 开启主动发现。Karen 根据当前有效、有用户依据的长期记忆发现跟进机会，再核查公开来源。每个当地日期规划一次，最多选择三个不同兴趣方向的机会。未过期的机会可以复查，未完成的工作下次运行时可以恢复。通知通过终端和 macOS 通知中心投递，每个当地日期最多推送三条新发现。此功能使用 DeepSeek 模型、搜索及抓取。

用 `/discover status` 查看近期记录，`/discover pause` 和 `/discover resume` 暂停或恢复，`/discover mute 主题` 和 `unmute 主题` 管理主题静音，`/discover hours 09:00-20:00` 或 `hours all` 设置通知时段。`/discover profile` 列出可用于判断的记忆，`/discover exclude ID` 或 `include ID` 控制哪些记忆可提供给模型。搜索服务收到公开检索词。通知中的 `/discover why ID` 可查看推送依据。

可[单独配置 OAuth](docs/GMAIL.md) 启用 Gmail 只读访问；持续新邮件监测尚未实现。

## 看见执行过程

![Karen 观测页面：执行图与任务时间线](docs/images/observability-execution.jpg)

记忆与运行记录保存在 `~/.Karne/`。所需输入会发送到配置的模型和搜索服务，可能产生 API 费用。

## 进一步了解

- [详细指南](docs/GUIDE_cn.md)：架构、配置、可复用流程、记忆与开发说明。
- [任务管理](docs/TASK_MANAGER.md) · [运行观测](docs/OBSERVABILITY.md)
- [评测报告](docs/GUIDE_cn.md#评测表现)：历史结果、适用范围与已知局限。

任务规划与执行由 [DynamicAgentGraph](https://github.com/DavidLiuXh/DynamicAgentGraph) 提供。
