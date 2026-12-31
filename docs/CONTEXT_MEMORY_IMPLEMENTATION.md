# 上下文记忆：运行与验收说明

初版：2026-10-03；召回优化更新：2026-11-05。按最终详细设计实现，默认接入 CLI。所有代码位于 Karen；没有改动 DynamicAgentGraph 源码。

## 运行

```bash
uv sync
ollama serve                     # 已运行时无需重复启动
ollama pull bge-m3:latest         # 已安装时无需重复下载
uv run --env-file .env karen --timezone Asia/Shanghai
```

`.env` 提供已有的 `DEEPSEEK_API_KEY`，可选 `TAVILY_API_KEY`。默认记忆目录是用户指定拼写的
`~/.Karne/context`。只有 `start()` 创建目录；测试和下面的性能脚本使用临时目录。
Ollama 暂不可用时，已有记录可降级为 BM25；派生向量任务会报告失败并保留原文和已提交事实。
目录锁冲突、存储初始化失败会明确结束启动，避免在用户不知情时停用记忆或启动第二个写入进程。

### 召回、精排与装包配置

可将下列变量加入 `.env`，并用上面的启动命令加载。默认值如下。

```dotenv
KAREN_MEMORY_VECTOR_CANDIDATES_PER_LAYER=100
KAREN_MEMORY_BM25_CANDIDATES_PER_LAYER=100
KAREN_MEMORY_RERANK_CANDIDATES_PER_LAYER=20
KAREN_MEMORY_RERANK_MAX_RECORDS=80
KAREN_MEMORY_RERANK_INPUT_BYTES=49152
KAREN_MEMORY_CONTEXT_MAX_M1=5
KAREN_MEMORY_CONTEXT_MAX_M2=8
KAREN_MEMORY_FACTS_CONTEXT_MAX_M1=20
KAREN_MEMORY_MEMORY_BYTES=10240
KAREN_MEMORY_DETAIL_MAX_SOURCES=12
KAREN_MEMORY_DETAIL_MAX_TASKS=3
KAREN_MEMORY_DETAIL_MAX_EVENTS=200
KAREN_MEMORY_DETAIL_READ_BYTES=2097152
KAREN_MEMORY_DETAIL_TIMEOUT_SECONDS=2
KAREN_MEMORY_DETAIL_MEMORY_BYTES=6144
KAREN_MEMORY_DETAIL_CONTEXT_BYTES=11264
KAREN_MEMORY_CONTEXT_BYTES=12288
```

- `VECTOR_CANDIDATES_PER_LAYER` 与 `BM25_CANDIDATES_PER_LAYER` 分别控制每层的向量与关键词候选量。
- `RERANK_CANDIDATES_PER_LAYER` 限制每层融合后进入精排的主候选。补齐版本关系后，主候选及关联记录去重后共用 `RERANK_MAX_RECORDS`。精排的整份结构化输入另受 `RERANK_INPUT_BYTES` 限制，包含问题、候选、来源和历史定位线索。
- `CONTEXT_MAX_M1` 和 `CONTEXT_MAX_M2` 分别限制装包的两层主条目数。事实查询用 `FACTS_CONTEXT_MAX_M1` 作为 m1 上限。`MEMORY_BYTES` 是非详情召回的记忆条目预算。
- `DETAIL_MAX_SOURCES` 限制首轮原文回查的来源定位数，`DETAIL_MAX_TASKS` 限制追加回查的历史任务数。
- `DETAIL_MAX_EVENTS`、`DETAIL_READ_BYTES`、`DETAIL_TIMEOUT_SECONDS` 限制每次原文回查的扫描事件数、读取字节数和扫描时间，时间按事件之间的检查执行。
- `DETAIL_MEMORY_BYTES` 是详情召回的记忆条目预算，`DETAIL_CONTEXT_BYTES` 是该路径的记忆条目加原文摘录预算。最终装包会按 `CONTEXT_BYTES` 裁剪证据。希望增加可交给模型的详情时，按需同时调整这三项。

数量与字节数使用正整数，秒数可用正小数。非法值在启动时会报错。已运行的 Karen 需要重启才能读取新设置。

新建、另存或导出交付物时，查询分析会检查当前请求及澄清中尚未指定的交付选择。即使任务可以执行，也会为这些选择召回适用的长期偏好，例如文件格式和保存目录。显式指定的选择优先。只在聊天中回答或原位修改已有文件时，不为新文件的交付方式召回偏好。

对直接回答，模型输入保留原始证据和覆盖状态，省去召回诊断和证据清单里的重复正文。证据清单通过 ID 指向同次输入中的原文。独立匹配可复用流程时只提供 m1；需要关联历史任务时，匹配仍可使用召回的历史证据。

## 实现与公共接口

| 文件 | 职责 |
| --- | --- |
| `src/karen/context/contracts.py` | 事件、receipt、状态、事实/版本、查询与返回结果的 Pydantic 契约 |
| `src/karen/context/service.py` | 队列、两个后台 worker、前台优先、生命周期与原文检索 |
| `src/karen/context/storage.py` | JSONL/附件持久化、SQLite 原子修订、FTS5、向量存储及恢复 |
| `src/karen/context/extraction.py` | LangGraph：extract → verify → commit；来源核对及事实变化 |
| `src/karen/context/retrieval.py` | LangGraph：analyze → retrieve → rank → assemble；装配阶段按需补查原文 |
| `src/karen/context/prompts.py` | 独立的提取、核验、查询理解与精排指令 |

`ContextMemory(root_dir=..., model=..., embeddings=..., rerank_model=...)` 使用现有通用 `ModelClient` 与 LangChain
`Embeddings`。LLM 无提供商专用逻辑；Ollama embedding 在装配边界创建，核对已安装模型摘要以识别 latest 标签变化。
`rerank_model` 可单独注入精排客户端，省略时使用 `model`。CLI 注入思考 low 的精排客户端；
提取、核验及查询理解使用非思考客户端。查询理解最多 15 秒、精排最多 90 秒，所有重试共享阶段剩余时间。
查询分析首次输出预算为 4096，截断后最多翻倍一次；精排直接使用 8192，截断立即降级，不扩容重试。
提取/核验仍从 8192 开始，保留原有修复策略；总召回限制为 180 秒。
精排没有可排序的主候选或可供关联的历史记录时跳过模型调用。明确依赖外部历史的请求保留历史不可用状态。核验只在有归纳偏好的旧任务证据时附加归纳规则。后台提取或核验输出被截断时，修复请求根据原始证据重新生成完整响应。

其他 Embeddings 实现须提供稳定的 `model` 标识；不同模型标识、摘要或向量维度不会混用。

| 调用 | 行为 |
| --- | --- |
| `await start()` | 获取单写入目录锁，初始化/检查存储，恢复未登记文件尾部与任务 |
| `submit(ContextEvent, deferred=False, raw_only=False)` | 校验、脱敏并隔离输入，立即返回 WriteReceipt；deferred 等待请求收尾，raw_only 只保留原文 |
| `finish_request(conversation_id, request_id)` | 在原文写入队列中提交请求结束标记，释放此前同请求等待提取的事件 |
| `async with foreground()` | 暂停发起新后台模型/embedding 调用，原文落盘继续；支持嵌套 |
| `await recall(RecallQuery)` | 本轮等待最终召回结果；自动进入 foreground；总期限 180 秒 |
| `await search_details(DetailQuery)` | 直接读来源或按明确任务/会话/日期范围查 JSON 字段；无范围返回 needs_scope；`exclude_event_ids` 同时约束来源读取与范围扫描，召回补查沿用本轮排除列表 |
| `await write_status(receipt)` | 分别报告 raw、derived、index 状态和安全错误码 |
| `await flush(receipt=None)` | 等待原文入库和已释放事件的派生与索引终态；仍等待请求结束的 held 事件返回已落盘状态；失败返回汇总异常 |
| `await reindex()` | 重建 BM25 并使向量后台重建，保留原有事实、来源及修订 |
| `await close()` | 停止接收，等待原文、附件与恢复状态持久化，取消未完成模型请求并释放资源 |

`flush/close` 在调用方前台区间结束后调用，避免等待被自己暂停的后台步骤。
取消召回会传播取消，不转换为成功降级。终端输入使用可取消等待的独立读取线程，避免默认 executor 等待 stdin 导致 Ctrl+C 退出挂起；真实终端已验证退出码 130。关闭等待已经发出的磁盘线程完成；取消模型请求不保证服务端停止计算。
有限重试耗尽的派生任务在下次启动重新尝试；已提交事实只重试索引。重试不会重复应用事实替代。

二次路由和可复用流程匹配使用精简召回输入，省去检索统计、内部搜索描述及空的可选事实字段。原文证据、历史内容、时间和覆盖状态仍随请求传入；回答、澄清和目标构建继续使用完整召回包。

## 请求结束时提取

Karen 逐条保存用户请求、澄清对话、目标和执行结果。等待澄清的请求不发起抽取；继续执行后，在收到结果、直接回复、失败或显式取消/结束时释放同请求事件。直接回复在生成时入库，渠道实际投递继续留在渠道与观测记录。已渲染的执行答复也保存原文，执行结果事件提供结构化提取来源。

同一请求按时间顺序每批最多 12 条事件，共享一次 `memory_extract` 的输入。每条事件各自提供新增事实、摘要和原文证据，验证、提交及索引仍按事件处理。核验请求只携带事实候选实际引用的事件，保留这些事件在现有大小限制内的原文、时间及范围，以及匹配到的旧事实。

Oversized requests are split into batches. On an exhausted scoped batch repair, validated rows keep their source and extractor; only unresolved rows return to single-event extraction. TODO batches retain their existing fallback.

请求一直等待澄清时，m3 原文仍可回查；其新结构化记忆会等到后续收尾，期间跨任务召回可能延迟。进程中断时，已经持久化的收尾标记由后台继续处理；尚未收尾的原文保持待提取状态。

## 数据与一致性

- m3 按事件的用户当地日期写 JSONL；每行有 schema、提交序号、事件快照及校验摘要。
  超过 16 KiB 的字符串写成内容寻址附件，原始内容在读取时恢复。
- 原文和附件 fsync 后登记事件及 write_jobs，才报告 persisted。正常退出无额外确认，也不设置丢弃原文的关闭超时。
- fsync 后登记前中断时，下一次启动依据文件水位恢复。只截断不完整的最后一行；完整坏记录报告损坏。
- 来源角色由捕获事件决定，证据引用真实 event_id 和 JSON Pointer。文本引用连续原文；非文本 JSON 值使用 quote=null，并从原事件按类型重建。小对象或数组只有在提取与核验输入均保留完整内容时才能整体引用，详情回查按相同大小上限返回原值的 JSON 预览。助手复述不能新增用户 m1 支持来源。
  task_result 是程序捕获结果；其输出仍可能由 LLM 生成，不能视作所有内容均被工具独立验证。
- m1 的替代、纠正、冲突以及关联 m2 在同一事务提交。补充支持来源保留最早记录时间；未知变化时间保留 null。
  支持来源时间、现实有效日期与修订提交时间分别存储；day/month 精度不变成虚构的精确瞬间。
- known_at 根据已提交账本重建事实，不引用未来提交的版本。当前问题可从旧名称定位当前版本；过期、纠正、冲突及不明时间口径的事实标作 evidence_only。
- 提取核验不确定的候选只作为带 uncertain 标记的 m2；不进入可用于个性化的 m1。
- SQLite 使用一个 memories 表和内嵌来源 JSON 表达 m1/m2，不另建重复来源表。向量模型、维度、文本摘要和 indexed_at 在 embeddings 中；任务状态在 write_jobs 中。
- 显式凭据在提交边界脱敏，事件 redacted_fields 标注位置。个人信息仍作为用户要求的记忆保存。

日常是最终一致读取：原文可已落盘而派生尚未完成。`coverage.index` 报告派生和索引的积压/失败；
`snapshot_revision` 描述本次提交记忆的水位，相关原文的 storage_state 独立标明。需要严格 read-after-write 时使用 flush。

## 召回、关联与时间线

查询分析先给出 `recall_needed` 和 `recall_reason`。当前输入及当前任务澄清已足够、只需常识或外部工具时，
跳过索引读取、embedding 和精排，返回空结果并明确标记 `coverage.recall_needed=false`，不解释为“记忆不存在”。
需要个人事实、历史资料或约定时，`search_text` 描述要补充的信息，`needed_fact_keys`、`entities` 提供语义范围；
这些线索不用于字段名严格相等过滤。独立新请求也可能需要个人事实，不能用 `dialogue_dependency=none` 直接跳过。
模型判断不确定、缺少决策或分析失败时保留召回；“不召回”与事实/详情/历史需求矛盾时校验失败并降级召回。
显式传入 `time_constraint` 的有范围读取仍执行。仍使用原查询分析调用，不新增一轮路由模型调用。

精排的 `memories` 和共享 `sources` 表仅为模型输入投影，不改变 SQLite、原文或最终回答的完整证据：
相同证据只发送一次，各记忆以表键引用；保留来源角色、事件 ID、发生时间、顺序、持久化状态和 quote 截断标记，
去除磁盘路径与 JSON pointer。`text_source` 表示摘要与某个完整 quote 完全相同；`value` 与摘要完全相同时省略重复值。
不同记忆 ID、状态、核验状态、断言类型及非空版本关系均保留，不按文本相似度合并事实；空的结构化事实值也不会删除。
投影省略可恢复的默认值和与原问题重复的查询文本。模型按提示还原缺省的全局范围、来源状态和查询口径，仍可读取显式的非默认状态、时间和历史选择要求。
候选容量裁剪后重建来源表，不残留已删除候选的证据。精排失败仍回退融合顺序，最终上下文继续使用存储记录。
观测事件 `memory.recall.skipped` 记录跳过依据，`memory.rerank.input` 记录候选数、来源数和输入字节数，便于核对效果。
排序输出保留逐条相关性和历史定位依据，不再要求下游不使用的逐条解释。候选范围、来源、版本关系和历史定位校验不变。

A valid rerank may omit one candidate when it ranks at least 90%, does not omit a top-three fusion candidate or required fact, and passes the existing history checks. The omitted candidate has no semantic rank and cannot expand historical evidence.
精排输出预算固定从 8192 开始，只有一次模型调用；截断时直接保留融合顺序并标记降级。
本轮离线测试验证这些边界及输入缩减；20 条独立合成候选在保留相同候选集时，
精排数据输入从 35,019 字节降至 22,551 字节（减少 35.6%，不含提示词和输出 schema）。
该结果不代表真实模型的精排质量和耗时已经在线验收。

每层取向量与 BM25 各 Top-100，RRF 先融合，再选每层最多 20 个主候选，最多 80 条关联记录；
整个精排数据输入含定位线索最多 48 KiB，最终上下文最多 12 KiB。默认最终选 m1 五组、m2 八组及四个详情片段。

查询的时间口径以 QueryAnalysis 契约为准：effective_at/known_at 必须提供带时区的 at；
time_range 筛选原始记录发生时间，不能代替 at，也不是新任务的目标日期。
例如“查明天的天气”不限制记忆必须发生在明天；“昨天我问过哪些问题”才按用户时区筛选昨天的事件。
不完整的模型响应保留降级，不从区间起点猜造精确时点。

精排同时接收当前任务 ID 和当前任务澄清。候选需补充当前请求所需信息；相同话题、
重复提问或已被当前输入覆盖的旧澄清不构成相关性。回顾澄清或延续需要旧约定的任务仍可召回它们，
不按事件类型一概删除。提示词判断仍需根据实际使用持续校准。

先分析当前输入与当前任务澄清，不输入旧任务对话。QueryAnalysis.dialogue_dependency 区分独立输入 none、
已有澄清链可解释的 current_task，以及需要外部历史的 needed/uncertain。current_task 仍可召回相关事实，
但不读取 history_candidates，也不要求从 m3 再确认当前会话；当前任务自己的 m2 摘要不重复召回。
外部历史候选排除当前 request_id，避免把澄清链当成另一段待定位历史。
只有需要或可能需要外部历史时，读取近期三个任务、十二个原始事件，
以及粗检索定位到的有限旧来源；精排阶段确认真实任务/事件 ID。确定相关才输出 history.messages。
外部历史歧义或必要历史不可用时，意图模块澄清，不启动业务执行。下一次回答重新分析并召回，随后继续意图判断。
已有当前澄清链直接传入意图模块，相关事实召回或精排降级不阻止它继续评估原请求。

当前属性只补齐命中版本、当前版本和完整冲突组，不把百次历史变化都带入一个普通问题。
时间线查询可以展开更多版本，受同样预算限制；coverage.relation_mode 与降级标记说明裁剪，不能声称已得到完整历史。
候选包按组裁剪，不保留缺少当前替代版本的旧命中。精排失败保持融合位置顺序，并标 unverified；缺乏可解释关联时允许降级空上下文。

m3 按已登记偏移读取并验证内容，再查解码后的字段/附件，不调用 grep，也不接受模型指定任意文件路径。
一次查找最多 200 条事件、2 MiB、2 秒，达到限制报告 partial。缺原文不能虚构引用。

collection 查询由参数化 SQL 按用户时区对应的左闭右开日期范围统计已持久化原始事件。
`collection_target=interactions` 包含用户输入、助手回复和任务结果，按 request_id 合并，
同次请求的澄清、执行与回复只计一项；`tasks` 或 task_status 筛选只计有执行结果的任务，取范围内最新结果。
当前请求不计入历史集合。最多展示 50 项，总数不受 m2 Top-K 限制；原文预览各取前 160 字符，
附原文事件 ID 和截断标记，缺失或读取超限时保留计数并标明不完整，不虚构内容。
集合类查询在分析后直接读取 SQL 集合，不做语义检索、精排或语义上下文裁剪。按时间顺序提供最多 50 条预览，每条保留原有的字段长度限制。超出 50 条时保留精确总数，标明 `COLLECTION_PREVIEW_LIMIT`。
`complete` 描述已持久化集合的可用性；`display_complete` 描述是否已展示全部匹配项，
不代表所有原文内容或未保存的历史都完整。时间范围缺失进入澄清，范围内仍待持久化的相关事件标明未追平。
精排输入上限从 24 KiB 调整为 48 KiB，仍按关联包裁剪并报告预算降级；精排 90 秒、全流程 180 秒不变。
COMPLETED/output_complete 是引擎结构状态，不代替用户业务验收。

## Karen 接入

CLI 默认创建并启动记忆，将它注入 Karen。一次输入先分类并选择请求身份，再非阻塞 submit 原文；问题和任务 recall → 意图判断/澄清 →
GoalSpec.context.memory → 引擎执行 → task_result 记录 → 实际显示回复记录。新任务更新 request_id，conversation_id 保持。
当前明确要求覆盖旧偏好；当前项目的偏好优先于全局默认，项目身份只取调用方显式 project_id。

独立 API 调用方在 UI 展示结果后调用 `agent.record_response(session, displayed_text)`；不要用另一份摘要代替真正显示的回复。
只调用 IntentRecognizer，或构造 Karen 时不注入 memory，保持现有无记忆使用方式。记忆信息不能增加 ExecutionPolicy 权限。

## 验收证据与边界

离线检查：94 项 pytest 测试通过，`ruff check .` 与格式检查通过。测试不调用真实 API，不触碰全局用户数据。
后续日期、中文终端输入、退出清理与召回质量修正后的完整回归为 140 项通过。真实 DeepSeek 合成验证覆盖
新任务目标日期、历史事件范围、effective_at/known_at 时点，以及旧澄清排除和按需回顾关联。
复验命令：`uv run pytest`、`uv run ruff check .`、`uv run ruff format --check src tests scripts`。
覆盖多轮澄清与真实引擎离线执行、来源/作用域、时序和冲突、正常退出/重启恢复、坏记录、队列与磁盘失败、
向量/BM25/精排降级、索引重建、无关请求隔离、关联原文与歧义澄清、详情范围及集合统计。

2026-10-03 使用现有 DeepSeek 与本机 BGE-M3，在临时目录执行合成数据测试：

| 场景 | 实际结果 |
| --- | --- |
| 提取、核验、索引、召回、精排 | 五个步骤成功，没有降级 |
| 北京搬到上海后问当前城市 | 上海 active；北京 superseded 且 evidence_only；无无关对话历史 |
| 太阳温度这个独立问题 | empty，m1/m2/history 均为空 |
| 修改刚才的项目日报页面 | selected，定位到实际原请求 |
| 完整 Karen + DynamicAgentGraph 链路 | COMPLETED、output_complete=true、有 answer、GoalSpec 包含 memory；关闭后四类原始事件均存在 |

后三个召回测试约 3.4–4.2 秒；完整执行合成任务约 11.85 秒。这是少量接口与流程验收，不是通用语义准确率或 P95 保证。

性能脚本可重复运行：

```bash
uv run python scripts/benchmark_context.py --records 10000
```

本机 Intel i7/16 GiB 下，10,000 条合成摘要、1024 维固定向量，快照读取 + BM25 + 余弦 + RRF
约 0.63–0.73 秒，文件总量约 65.8 MiB；该次批量元数据/FTS 写入约 14.2 秒。
脚本排除 LLM 和 embedding 推理，不把 SQLite 理论容量视为检索性能保证。
第一版精确扫描随记录数增长；更大规模、长关系链及实际输入的抽取/关联质量仍需持续测量。

当前不实现主动发现任务、记忆删除/归档、ANN 或模型选择平台，保持已确认的模块范围。


## 个人事实查询与回答展示

查询理解的 `facts` 类型用于个人长期事实、偏好及其列表；`collection` 专用于历史任务/对话枚举。
默认当前事实查询不索取历史起止日期。当前事实召回优先精排 m1 的候选和必要版本/冲突关系，
无 m1 候选时才使用 m2 线索。历史事实口径仍保留两层候选。事实列表允许最多 20 个 m1 主候选，
仍受既有字节预算约束；截断会记录降级，不能声称已穷尽用户全部事实。

回答策略同时供意图识别和 GoalSpec 使用，避免把内部证据、记录时间、来源 ID 和预算状态
添加为用户未要求的成功标准。CLI 有 answer 时不重复附上标准 evidence/limitations；
必要缺失、冲突、失败和用户要求的来源需自然写入 answer。无 answer 的回退展示与结构化输出保留。
原始模型输出和召回元信息继续进入观测记录，`--json` 仍输出完整 RunResult。

回归包含：两次偏好写入后重启再查询、无关的大量 m2 摘要、六项爱好、当前城市版本与冲突，
以及日常展示和审计输出隔离。另以合成数据验证真实 DeepSeek 的查询分类及完整执行链路。


输入分类后的纯信息告知与普通交流可以直接回应，生成的用户原文及实际回复继续进入 m3，
不生成 goal_created/task_result；问题直接回应前先判断是否需要召回相关记忆。后台记忆写入与业务执行状态独立。
路由与相关测试见 [输入路由说明](INPUT_ROUTING.md)。

## 思考精排的预算与降级边界（2026-10-10）

召回全流程预算为 180 秒；查询理解最多 15 秒，精排最多 90 秒，均受全流程剩余时间约束。
该阶段最初对截断扩张一次输出预算。2026-11-05 起，精排改为默认 8192 且不重试；
查询分析保留截断扩容一次，重试共享原阶段截止时间。其他阶段和收尾使用剩余预算，取消不作为失败重试。

QueryAnalysis 将两个判断分开：dialogue_dependency 表示信息是否来自外部历史；
requires_task_selection 表示是否必须唯一选定旧任务，才能继承其约定或继续操作对象。
仅读取事实、经历、偏好，或据此形成新建议，即使依赖历史，也不强制选定旧任务。
coverage.requires_history 现在专用于后者的执行门槛；存储失败和精排降级均沿用这一判断。
无法定位必须继续的旧任务仍会澄清，历史记录也不提供新的操作授权。

精排失败仍采用原融合顺序，并标为 unverified，不能假装精排成功或历史已唯一关联。
2026-10-12 修正：精排失败保留受容量限制的融合候选，不再用字段严格相等或词面交集
模拟语义相关性筛选。范围、来源、时间与版本处理仍在候选生成和装配中执行。
候选可能无关，unverified 不等于事实已确认，也不表示旧任务已经选定；回答必须核对原始来源。
needed_fact_keys 是查询线索，不能与存储的机器字段名作硬匹配后清空候选。
可用的 m1/m2/details 不因历史关联未完成而整体失效，回答仍须核验事实并保留实质不确定性。

通过定时服务处理的纯提醒只将用户原话保留在 m3。提醒的设置回执和到点通知不触发记忆提取，纯提醒也不生成重复的主动待办。

### 历史证据的预算选择

讨论回顾先在请求内识别原始相邻用户/助手问答，再按已核验引文优先选择；内部目标与回执事件不消耗问答名额。仍校验项目、请求、角色与时间边界，不把排除或跨界的消息重新拼成问答。长正文的有限摘录保留与当前查询和来源引文相关的原始片段及首尾线索，原文与来源定位不被修改；预算不足时明确标记截断或覆盖不完整。此选择不改变模型调用次数。

### 例行工作流仅保留原始记录

已独立审查、目标和完整执行图匹配的定时例行工作流，在本轮成功完整交付后，可用请求级 `finish_request(..., raw_only=True)` 将本请求尚未处理的 held 事件标记为 skipped。原始用户输入、目标、执行结果、展示内容、任务历史和文件交付照常持久化；不启动后台模型提取或派生索引。该策略只处理当前请求，不能撤销已提取记忆或影响其他请求。失败、等待审批、未知工作流以及用户的后续请求继续走正常记忆流程。

首个适用场景为明确绑定的 GitHub Daily Trending 定时任务。切换 `KAREN_ROUTINE_WORKFLOW_MEMORY=full` 可恢复成功例行任务的原派生记忆流程；默认 `raw_only`。用户主动发起的新问题、反馈和偏好不会受该策略影响。

### Conversation-oriented detail expansion

Implicit expansion of recalled tasks uses the conversation view by default:
original interactions, business goals and inputs, user constraints, result
content, material limitations and diagnostics. Generated schema definitions,
execution instructions, routing metadata, and artifact bookkeeping are not
replayed as conversation content. Explicit references still resolve against the
original event, the raw DetailQuery API remains unchanged by default, and
query analysis selects detail_view=raw when the user needs execution internals.
The configured context and ranking budgets are not reduced. Coverage records the
view; original events are neither deleted nor rewritten.

For background extraction, the actual result's outputs wrapper can be restored
locally for a summary citation only if the exact visible quote matches the exact
corrected path. Known machine statuses, phases, and diagnostic identifiers may
supply the whole visible string when the model omits its quote. A failed batch
repair preserves independently validated entries when all unresolved entries
are incapable of todo mutations. If any unresolved entry could affect todo
state, the existing ordered full fallback remains.

### Lossless verification wire and provider prefix cache

On the supported official DeepSeek JSON-mode backend, verification defaults to
prefix_v2 for sufficiently large inputs when the projected wire is measurably
smaller. Fixed defaults retain explicit null vs absent fields; the original
candidate-relevance order is separately recorded. Unchanged records that are
also authorized in the current request are transmitted in the previous physical
order, ahead of volatile candidate/events. Previous records never supply
current values or widen the selected fact set. A full exact reconstruction is
checked before use. Invalid structured replies still use the normal bounded
legacy-wire repair and original validation. KAREN_MEMORY_VERIFY_WIRE=off
opts out; compact_v1 remains supported. Other providers keep the legacy wire
unless explicitly configured.

### Latency: concurrent retrieval preparation

Compute the query embedding and read the keyword/history snapshot concurrently.
The process-local database mutation generation fences the snapshot; a concurrent
write or index rebuild triggers a fresh snapshot before candidate selection.
Recall lanes, ranking, evidence budgets and degradation behavior are unchanged.
