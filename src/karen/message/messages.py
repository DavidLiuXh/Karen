"""User-facing copy shared by terminal, Weixin and observation entry points.

Model instructions and schema descriptions belong to their domain prompts modules.
Templates use named format fields; callers supply data without changing the wording.
"""

# Terminal and CLI
KAREN_PREFIX = "Karen："

INPUT_PROMPT = "你："
CLI_TITLE = "Karen · Personal Agent"
CLI_INPUT_PROMPT = "❯ "

INVALID_TIMEZONE = (
    "Karen：无法确定有效的用户时区，请使用 --timezone 指定 IANA 时区，如 Asia/Shanghai。"
)

OBSERVATION_STORAGE_UNAVAILABLE = "Karen：观测记录目录无法打开，本次未启动对话。"

OBSERVATION_PORT_UNAVAILABLE = (
    "Karen：无法启动观测页面，端口 {port} 可能已被占用；请使用 --observe 指定其他端口。"
)

OBSERVATION_STARTED = "Karen 观测页面：http://127.0.0.1:{port}/"

TAVILY_UNAVAILABLE = "Karen：未配置 TAVILY_API_KEY，Tavily 网络搜索暂不可用。"

MEMORY_STORAGE_UNAVAILABLE = (
    "Karen：记忆目录无法安全打开，可能已有进程使用或文件损坏。本次未启动对话。"
)

WEIXIN_STARTED = "Karen：个人微信渠道已启动，仅处理扫码绑定者的私聊。Ctrl+C 退出。"

CLI_TURN_FAILED = "Karen：本轮未完成（{code}），请重新输入。"

MEMORY_WRITE_FAILED = "Karen：记忆写入未完成（{warning}）。"

EXIT_PERSISTENCE_FAILED = "Karen：部分对话未能持久化，退出失败。"

WEIXIN_VERIFICATION_PROMPT = "请在下面输入微信要求的验证码："

WEIXIN_LOGIN_SUCCESS = "Karen：微信绑定成功。凭据已保存在 ~/.Karne/weixin（仅当前用户可读）。"

CLI_DESCRIPTION = "Karen 任务与意图澄清"

TERMINAL_SECTION_LABELS = {
    "结论": "conclusion",
    "方向判断": "conclusion",
    "依据": "evidence",
    "风险": "caution",
    "风险提示": "caution",
    "限制": "caution",
    "数据限制": "caution",
}
CLI_NO_GLOW_HELP = "使用内置 Rich 渲染终端回答（默认行为）。"
CLI_JSON_HELP = "展示完整执行结果 JSON"

CLI_TIMEZONE_HELP = "用户的 IANA 时区，默认读取本机时区"

CLI_TERMINAL_HELP = "启用终端对话，可与 --wechat 同时使用"

CLI_WECHAT_HELP = "通过个人微信对话，首次启动扫码绑定"

CLI_WECHAT_LOGIN_HELP = "仅扫码绑定或刷新微信凭据，不启动模型"
CLI_WEIXIN_SHARED_TASKS_HELP = "显式允许已绑定的个人微信与终端共用任务历史"
CLI_WEIXIN_SHARED_TASKS_FLAGS = "--share-tasks-with-weixin 必须与 --cli 和 --wechat 一起使用。"

CLI_OBSERVE_HELP = "同时启动本地观测页面，默认端口 {port}，可指定其他端口"

CLI_INVALID_OBSERVE_PORT = "--observe 端口必须在 1–65535 之间"

CLI_INVALID_LOGIN_FLAGS = "--wechat-login 单独使用；绑定后用 --wechat 启动"

CLI_INVALID_JSON_CHANNEL = "--json 仅适用于命令行对话"

WEIXIN_CHANNEL_FAILED = "Karen：微信渠道未能继续运行（{code}）。"

WEIXIN_LOGIN_REQUIRED = "请执行 karen --wechat-login 重新扫码，再启动 --wechat。"

# Weixin delivery
WEIXIN_QR_LOGIN = "请使用本人微信扫描二维码，并在手机上确认绑定 Karen："

WEIXIN_PROGRESS = "已收到，任务仍在处理中，完成后我会回复。"

WEIXIN_INTERRUPTED = "上次处理因进程中断而停止，无法确认任务是否完成。为避免重复操作，我没有自动重做；请先核对结果，再决定是否重新发起任务。"

WEIXIN_REQUEUED = "已重新排队 {count} 条未送达消息。"

WEIXIN_QUEUE_STATUS = "待处理任务：{pending_tasks}；待发送消息：{pending_messages}；发送失败：{failed_messages}。发送失败可用 /retry 重试，不会重做任务。"
WEIXIN_FILES_USAGE = "用法：/files 任务ID，用于再次发送已保存的文件。"
WEIXIN_FILES_NONE = "[{task_id}] 没有可发送的已保存文件；未重新执行任务。"
WEIXIN_FILES_QUEUED = "[{task_id}] 已将 {count} 个已保存文件加入发送队列；未重新执行任务。"

WEIXIN_MODEL_FAILED = "本轮未完成（{code}）。"

WEIXIN_TURN_FAILED = "本轮未完成（{code}），请重新发送请求。"

# Execution results
PLANNER_MODEL_TIMEOUT = "等待模型生成执行计划超时；本轮没有开始执行工具。可在运行 Karen 的电脑保持唤醒、网络可用时再试。"
MODEL_INPUT_TOO_LARGE = "资料超出模型输入上限。请缩小范围，或分段读取和处理后再汇总。"
TOOL_TRANSPORT_FAILED = "工具服务连接或传输失败，请检查网络后重试。"

TOOL_RESPONSE_INVALID = "工具服务返回了无法解析的数据。"

TOOL_UNAUTHORIZED = "工具服务拒绝授权（HTTP {status}），请检查对应服务的凭据或权限。"

TOOL_RATE_LIMITED = "工具服务触发限流（HTTP 429），请稍后重试。"

TOOL_UNAVAILABLE = "工具服务暂时不可用（HTTP {status}），请稍后重试。"

TOOL_HTTP_FAILED = "工具服务返回 HTTP {status}，本次调用未完成。"

TASK_FAILED = "任务执行失败。"
TASK_PARTIAL_FAILURE = "本轮部分完成，后续步骤失败。"
PARTIAL_FILE_WRITTEN = "已保存文件：{path}"
PARTIAL_BROWSER_REQUESTED = "已向浏览器发出打开请求：{path}"

TASK_CANCELLED = "任务已取消。"

TASK_INCOMPLETE = "执行已结束，但结果不完整。"

BROWSER_LAUNCH_FAILED = "打开请求失败：{url}"
BROWSER_LAUNCH_UNCONFIRMED = "打开请求结果不确定：{url}"
BROWSER_LAUNCH_NOT_REQUESTED = "尚未发出打开请求：{url}"
BROWSER_LAUNCH_LIMITATION = "打开请求成功不代表网页已加载或显示。"
BROWSER_LAUNCH_RECEIPT_UNVERIFIED = "部分或全部打开结果缺少可核对的实际工具回执，不能确认已发出请求。"
PARTIAL_ANSWER = "已产生的部分回答："

SOURCES_LABEL = "来源："

LIMITATIONS_LABEL = "限制说明："

EMPTY_RESULT = "执行已结束，没有返回内容。"

WARNING_LABEL = "提示"

DIAGNOSTIC_LABEL = "诊断"

SOURCE_REFERENCE_ITEM = "- {references} {source}"

SOURCE_ITEM = "- {source}：{text}"

LIMITATION_ITEM = "- {description}"

NAMED_OUTPUT = "{name}：\n{text}"

DIAGNOSTIC_ITEM = "{label}（{code}）：{message}"

# Observation entry points and checks
OBSERVATION_CLI_DESCRIPTION = "Karen 本地运行观测页面"

OBSERVATION_OPEN_HELP = "用本机浏览器打开页面"

OBSERVATION_URL = "Karen 观测页面：{url}"

CHECK_CLARIFICATION_EXECUTION = "澄清轮未启动执行"

CHECK_HISTORY_SELECTION = "历史仅在关联确认后注入"

CHECK_RERANK_FALLBACK = "精排失败未冒充精排成功"

CHECK_DIRECT_EXECUTION = "直接回应与取消未启动执行"

# Clarification and memory feedback
AMBIGUOUS_REFERENCE = "‘{expression}’指的是哪一个：{candidates}？"

SELECTION_CRITERIA_QUESTION = "请说明选择时最看重的因素或相关偏好。"

CANCELLED_PENDING_TASK = "好的，已取消当前待澄清的轮次。"

MEMORY_READ_INCOMPLETE = "本轮记忆读取未能完成。"

HISTORY_LINK_UNVERIFIED = "关联核验未完成，不能确定所指任务。"

# Concurrent task interaction
CONVERSATION_ANSWER_FAILED = "这次没能回答，请稍后再试。没有创建任务。"
TASK_ROUTING_FAILED = "暂时无法判断这条消息属于哪个任务，已保留原文。用 /use ID 选中任务，或用 /new 建立新任务。"
TASK_FINISHED = "[{task_id}] 任务已结束。"
TASK_CLOSED_LABEL = "已结束"
TASK_HELP = "/finish ID：结束任务；/new 内容：新任务；/tasks：列表；/waiting：等待回复；/use ID：选中任务；/reply ID [内容]：回复或处理已中断的轮次；/cancel ID：取消；/schedule：定时任务；/workflow extract ID：从已完成任务提取流程；/exit：退出。未指定任务且有待回答问题时，请先选择任务。"
TASK_APPROVAL_HELP = "用 /approve 审批编号 批准一次调用，用 /deny 审批编号 拒绝并结束当前轮次。"
TASK_APPROVAL_USAGE = "请输入 {command} 审批编号。"
TASK_APPROVAL_MISSING = "找不到可由当前渠道处理的待审批请求。可用 /tasks 查看任务。"
TASK_APPROVAL_ACCEPTED = "已批准 [{approval_id}]，原任务将继续执行。"
TASK_APPROVAL_DENIED = "已拒绝 [{approval_id}]，当前轮次已结束。"
TASK_APPROVAL_WAITING = "该任务正在等待审批。用 /task {task_id} 查看操作和审批编号。"
TASK_APPROVAL_REQUEST = (
    "[{task_id}] 需要批准一次 {tool} 调用\n"
    "\n{summary}\n\n"
    "批准请发送 /approve {approval_id}\n"
    "拒绝请发送 /deny {approval_id}"
)
WORKFLOW_MATCH_HELP = "启用可复用流程自动匹配（默认关闭）。"
WORKFLOW_EXTRACT_USAGE = "用法：/workflow extract 任务ID"
WORKFLOW_EXTRACT_NO_RUN = "该任务没有可用于抽取的已完成执行。"
WORKFLOW_EXTRACT_RESTORED = "该结果来自重启前的运行，暂不支持提取流程。"
WORKFLOW_EXTRACT_UNAVAILABLE = "当前流程服务不可用。"
WORKFLOW_EXTRACT_REJECTED = "无法安排流程抽取（{reason}）。"
WORKFLOW_EXTRACT_QUEUED = "已安排流程抽取，作业编号 {job_id}。可在观测页查看验证结果。"

TASK_PROGRESS = "[{task_id} · 处理中] {stage}"
TASK_PROGRESS_STAGES = {
    "task.turn": "理解请求",
    "memory.recall": "查找相关记忆",
    "workflow.resolve": "检查可复用流程",
    "execution": "规划并执行",
    "workflow.execution": "执行已匹配流程",
}
TASK_ACCEPTED = "[{task_id}] 已接收，正在排队或处理。"
TASK_LIST_ITEM = "[{task_id}] {state} · {title}"
TASK_LIST_EMPTY = "当前没有任务。"
TASK_WAITING_EMPTY = "当前没有等待回复的任务。"
TASK_WAITING_USAGE = "用 /waiting 查看等待回复的任务；此命令不接受参数。"
TASK_WAITING_QUESTION = "  待确认：{question}"
TASK_LIST_USAGE = "用 /tasks 查看全部任务，也可输入 /tasks 列表 或 /tasks list；不支持其他参数。"
TASK_HISTORY_HELP = " /task ID：查看以往轮次与交付。"
TASK_HISTORY_USAGE = "用法：/task 任务ID"
TASK_HISTORY_UNAVAILABLE = "此渠道暂不提供持久化任务历史。"
TASK_HISTORY_ROUND = "第 {number} 轮 · {state}\n{text}\n{answer}"
TASK_DELIVERY_FILE = "已保存文件：{name} · {path}"
TASK_DELIVERY_MISSING = "文件快照不可用：{name}"
TASK_LOCAL_FILE_MISSING = "文件已不在原位置：{path}"
TASK_DELIVERY_LIMIT = "部分文件超过单轮快照数量上限。"
TASK_STORAGE_UNAVAILABLE = "任务存储不可用，请检查磁盘和是否已有另一 Karen CLI 在运行。"
TASK_RESULT_NOT_SAVED = "本轮结果未能保存。已执行的外部操作可能生效，请核对后再决定是否重试。"
TASK_RESULT_RUN_REFERENCE = "运行编号：{run_id}"
TASK_RECOVERY_QUEUED = "已将 {count} 个中断任务加入恢复队列。其他任务可通过 /tasks 查看。"
TASK_INTERRUPTED = "本轮执行中断。外部操作可能已经发生，请核对后再继续。"
TASK_INTERRUPTED_QUEUED = "本轮在排队时中断。"
TASK_REPLY_USAGE = "用法：/reply ID 内容。排队时中断的任务可用 /reply ID 重新入队。"
TASK_REPLY_QUESTIONS = "[{task_id} · 等待回复]\n{questions}\n用 /reply {task_id} 内容回答。"
TASK_REPLY_INTERRUPTED = (
    "[{task_id} · 本轮中断]\n原输入：{text}\n"
    "外部操作可能已发生。请核对产物或观测记录，再用 /reply {task_id} 内容说明从哪里继续。"
)
TASK_RESUME_UNCERTAIN = "节点 {node_id} 的外部操作结果未确认。请核对外部结果，再用 /reply {task_id} 内容说明从哪里继续。"
TASK_RESUME_BLOCKED = "本轮暂时无法从检查点恢复（{code}）。"
TASK_TRACE_REFERENCE = "追踪编号：{trace_id}"
TASK_UNKNOWN = "没有找到这个任务，请用 /tasks 查看任务编号。"
TASK_REFERENCE_AMBIGUOUS = "这条输入指定了多个任务，请明确要操作的一个任务编号。"
TASK_FOCUSED = "已选中任务 [{task_id}]；下一条输入将继续此任务，后续追问保留上下文；使用 /new 发起独立任务。"
TASK_CANCEL_REQUESTED = "[{task_id}] 已请求取消。"
TASK_NOT_WAITING = "该任务当前不等待回答；运行中的任务请等待或取消，已结束的任务请使用 /new。"
TASK_SELECT_OWNER = "这条输入已保留。请用 /use ID 指定它回答的任务；若它是新请求，用 /new 直接将这条输入建为新任务。"
TASK_HISTORY_CHOOSE = "这条请求可能接续下面的旧任务。请用对应的 /use ID 选择；如果是新任务，用 /new。"
TASK_HISTORY_NOT_FOUND = "这条请求已保留，但没能核实是哪次任务。知道编号可用 /use ID；如果是新任务，用 /new。"
TASK_HISTORY_MORE_CHOICES = "还有其他可能的任务；也可以用 /tasks 查看。"
TASK_HISTORY_FAILED_TURN = "该任务上一轮失败。此处用 /use 只会提交这条新输入，不会重放失败的那轮。"
TASK_SELECT_PENDING = "还有一条输入等待关联，请先用 /use ID 指定任务，再发送其他补充。"
TASK_INPUT_REJECTED = "任务输入未接收（{code}）。"
TASK_EVENT = "[{task_id} · {state}]\n{text}"
TASK_ERROR = "本轮未完成（{code}）。任务保留在列表中；第一版不自动重放失败任务。"
TASK_CANCELLED = "本轮已取消；任务仍可继续，已发生的外部操作不会回滚。"
RERANK_THINKING_HELP = "记忆精排的推理模式（默认 off，不影响规划和回答）。"
RERANK_INPUT_HELP = "记忆精排的输入数据上限，单位 KiB（默认 {count}）。"
RERANK_INPUT_INVALID = "--rerank-input-kib 须为正整数。"
TASK_CONCURRENCY_HELP = "同时推进的任务数，默认 {count}；独立执行图可并行，同一文件的冲突操作等待"
TASK_CONCURRENCY_INVALID = "--max-concurrent-tasks 必须为正整数"
TASK_STATE_LABELS = {
    "queued": "排队中", "running": "处理中", "waiting": "等待回复",
    "waiting_approval": "等待审批",
    "completed": "本轮完成", "failed": "本轮失败", "cancelled": "本轮取消",
    "interrupted": "本轮中断",
}

TURN_DESKTOP_OUTCOMES = {
    "completed": "本轮成功。回到 Karen 查看结果。",
    "failed": "本轮失败。回到 Karen 查看原因。",
    "waiting": "需要澄清。回到 Karen 查看问题并回复。",
    "waiting_approval": "需要审核。回到 Karen 查看详情并决定是否批准。",
}
TURN_DESKTOP_TASK = "[{task_id}] {text}"

EXACT_REPLY_SAVE_OBJECTIVE = "逐字保存已确认的原答复"
EXACT_REPLY_SAVED = "已原样保存，并核对文件内容与原答复一致。"

# Native scheduled tasks
SCHEDULE_UNAVAILABLE = "定时任务存储未打开，本次未接受操作。"
SCHEDULE_EMPTY = "还没有定时任务。用 /schedule 每天中午12点生成GitHub趋势的精美HTML页面 新增；/schedule 后也可用自然语言修改、删除或立即执行。"
SCHEDULE_CREATED = "已保存定时任务。仅在 Karen 运行期间触发。"
SCHEDULE_UPDATED = "已更新定时任务，正在执行的任务继续使用原来的内容。"
SCHEDULE_DELETED = "已删除定时任务 [{schedule_id}]；已经开始的执行仍可通过 /cancel 执行任务编号 取消。"
SCHEDULE_TRIGGERED = "已触发定时任务 [{schedule_id}]，执行任务编号 [{task_id}]。原定时间不变。"
SCHEDULE_CLARIFY = "{question}\n请用 /schedule 重新发送包含所需信息的完整操作。"
SCHEDULE_FAILED = "定时任务操作未完成（{code}），请检查后重新发送。"
SCHEDULE_NO_NEXT = "无（单次规则已到期或已触发）"
SCHEDULE_DAILY = "每天 {time}"
SCHEDULE_WEEKLY = "每周{day} {time}"
SCHEDULE_INTERVAL = "每隔 {minutes:g} 分钟"
SCHEDULE_BOUND_WORKFLOW = "绑定流程：{workflow_id}（最新启用版本）"
SCHEDULE_ITEM = "[{schedule_id}] {name}\n规则：{timing}（{timezone}）\n下次触发：{next_time}\n最近执行：{state}；执行任务编号：{task_id}；最近跳过：{skipped}\n执行内容：{prompt}"
SCHEDULE_DESKTOP_TITLE = "Karen 定时提醒"
WEIXIN_DIRECT_DISABLED = "当前进程未启用微信通道。请用 karen --cli --wechat 启动。"
WEIXIN_DIRECT_NO_CONTEXT = "请先从已绑定的微信私聊给 Karen 发一条消息，建立可用的会话。"
WEIXIN_DIRECT_QUEUED = "已加入当前绑定的微信私聊发送队列。"
SCHEDULE_WEIXIN_ROUTE = "投递渠道：终端和已绑定的本人微信"
SCHEDULE_WEIXIN_QUEUE_FAILED = "定时提醒 {schedule_id} 已在终端发出，微信通知未能排队。"
SCHEDULE_REMINDER = "[定时提醒 · {name}]\n{text}"
SCHEDULE_EVENT = "[定时任务 {schedule_id} · {name}]\n{text}"
SCHEDULE_START_FAILED = "Karen：定时任务存储无法打开，本次未启动对话。"
SCHEDULE_STATE_LABELS = {
    "not_run": "尚未执行", "interrupted": "上次执行因退出中断，未自动重做",
    "rejected": "未接收执行，请检查任务队列或交付渠道",
}
SCHEDULE_SKIP_LABELS = {"busy": "上一轮尚未结束", "missed": "离线期间错过，未补跑"}
SCHEDULE_ERRORS = {
    "SCHEDULE_WEIXIN_UNAVAILABLE": "这条提醒需要同时投递到微信。请使用 karen --cli --wechat 启动，并先从已绑定的微信私聊发一条消息，再重新设置提醒。",
    "SCHEDULE_NOT_FOUND": "未找到该定时任务。请用 /schedule list 查看编号或完整名称。",
    "SCHEDULE_TARGET_AMBIGUOUS": "存在同名定时任务，请用 /schedule list 查看后指定编号。",
    "SCHEDULE_EXPLICIT_TARGET_REQUIRED": "请在 /schedule 操作中写出完整任务名称或编号，可用 /schedule list 查看。",
    "SCHEDULE_BUSY": "该定时任务上一轮仍在排队、执行或等待回复，请先处理它。",
    "SCHEDULE_PAST_TIME": "单次执行时间必须在将来，请明确日期和时间。",
    "SCHEDULE_LIMIT": "最多保存 100 项定时任务，请先删除不再需要的规则。",
    "SCHEDULE_CONTEXT_TOO_LARGE": "这次操作的任务内容过多，请用 /schedule list 查看后指定单个任务编号。",
}

GMAIL_CONFIG_INCOMPLETE = "Karen：Gmail 配置不完整，需同时设置 GMAIL_CLIENT_ID、GMAIL_CLIENT_SECRET 和 GMAIL_REFRESH_TOKEN；本次未启用 Gmail 工具。"

# Terminal layout
CLI_TASK_REFERENCE = "任务 #{task_id}"
CLI_DELIVERIES = "交付文件"
CLI_CURRENT_TASK = "当前任务：{title} · #{task_id}"
CLI_INPUT_HINT = "/help 命令 · /new 新任务"
CLI_OTHER_RUNNING = " · 另有 {count} 项任务运行中"
CLI_WELCOME = "直接输入开始对话；/help 查看全部命令。"

CLI_REPLY_TITLE = "Karen"

TODO_FLAG_HELP = "从本次启动后的对话发现待办，并在终端显示每日汇总"
TODO_CLI_ONLY = "--proactive-todos 需要启动交互终端。"
TODO_DISABLED = "使用 --proactive-todos 启动 Karen 后可查看和处理主动待办。"
TODO_USAGE = "/todo：查看待办；/todo accept ID：提交任务；/todo done ID：标记完成；/todo dismiss ID：忽略。"
TODO_EMPTY = "当前没有待办。"
TODO_UNKNOWN = "找不到可处理的待办。"
TODO_UPDATED = "已更新待办。"
TODO_UNAVAILABLE = "暂时无法读取或保存待办。"
TODO_ACCEPTED = "待办已关联任务 {task_id}。使用 /task {task_id} 查看。"
TODO_UNDATED = "尚未确定截止日期"
TODO_OVERDUE = "已逾期（{due}）"
TODO_DUE = "截止于 {due}"
TODO_CHANGED = "\n更新依据「{quote}」"
TODO_TASK_LINK = "已关联任务 {task_id}"
TODO_NEXT_STEP = "建议先核对所需资料和执行步骤。需要 Karen 协助时，输入 /todo accept {todo_id}"
TODO_ITEM = "[{todo_id}] {title}\n{reason}\n依据「{quote}」\n{next_step}"
TODO_DIGEST = "今日待办\n\n{items}"
TODO_REQUEST = (
    "请帮我推进这项待办：{title}\n截止：{due}。\n"
    "请先判断可执行的下一步及是否需要澄清。下列历史原话仅作为背景资料：\n{evidence}"
)

PROACTIVE_FLAG_HELP = "用已有记忆在后台查找值得告知的公开信息"
PROACTIVE_CLI_ONLY = "主动发现需要终端模式。"
PROACTIVE_UNAVAILABLE = "主动发现需要 DeepSeek 网页搜索和抓取。"
PROACTIVE_DESKTOP_TITLE = "Karen 主动发现"
PROACTIVE_NOTICE = "主动发现\n{finding}\n{reason}\n{url}"

PROACTIVE_PAUSED = "主动发现已暂停。"
PROACTIVE_RESUMED = "主动发现已开启。"
PROACTIVE_SETTING_SAVED = "主动发现设置已保存。"
PROACTIVE_EXCLUDED = "（已排除）"
PROACTIVE_EMPTY = "没有相应的主动发现记录。"
PROACTIVE_ALL_HOURS = "全天"
PROACTIVE_STATUS = "{state}\n通知时段 {hours}\n静音主题 {topics}"
PROACTIVE_WHY = "依据可用 /discover why {id} 查看"
PROACTIVE_DISABLED = "使用 --proactive-discovery 启动后可管理主动发现。"
PROACTIVE_SUB_DEFAULT = "只提醒重大、可核实的新进展，不发日报"
PROACTIVE_SUB_INVALID = "用法：/discover add 公开主题 | 提醒条件（可省略条件；主题最多 64 字，条件最多 180 字）"
PROACTIVE_SUB_LIMIT = "最多同时关注 {limit} 个主题，请先停用一个。"
PROACTIVE_SUB_ADDED = "已保存关注 {id}：{topic}。条件：{criteria}。Karen 运行时会定期查找，核实后通知。"
PROACTIVE_SUB_ROW = "{id}  [{state}] {topic}｜{criteria}"
PROACTIVE_SUB_EMPTY = "没有手动添加的关注。"
PROACTIVE_SUB_UNKNOWN = "未找到这个关注 ID。"
PROACTIVE_SUB_ENABLED = "启用"
PROACTIVE_SUB_DISABLED = "停用"
PROACTIVE_SUB_CHANGED = "关注 {id}：{state}。"
PROACTIVE_USAGE = (
    "/discover status | pause | resume | profile | why ID\n"
    "/discover mute 主题 | unmute 主题 | exclude 记忆ID | include 记忆ID\n"
    "/discover hours 09:00-20:00 | hours all\n"
    "/discover add 主题 | 提醒条件（条件可选）\n"
    "/discover subscriptions；/discover disable ID；/discover enable ID"
)
PROACTIVE_STAGES = {
    "plan": "待判断", "search": "待核查", "pending": "待通知", "sending": "投递中",
    "accepted": "本地已接受", "uncertain": "投递状态不明", "expired": "已过期",
    "stopped": "已停止", "failed": "失败", "duplicate": "已去重",
}
