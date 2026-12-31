# 可复用流程：接口与运行

## 使用方式

更新 Karen 与配套 DynamicAgentGraph 后执行 `uv sync`，继续使用原启动命令：

```bash
uv run --env-file .env karen --timezone Asia/Shanghai --observe
```

新任务执行完成后，后台 worker 从实际运行记录提取模板。首次成功可以自动启用，但必须通过结构校验和有证据的业务核验；candidate 不参与自动执行。启动只对已保存候选安排当前提取版本尚未处理的重审（每次最多 32 个），不扫描任意历史 runs，也不重放工具来“试验”模板。

自动匹配默认关闭，启动时加 `--match-workflows` 启用。已进入流程补参的请求可继续完成补参。启用后，新请求仍先输入路由、召回相关约束；匹配已启用模板时直接生成本轮 GoalSpec 与执行图，省去完整清晰度/意图提取和 planner。缺少必需参数进入同一请求的补参循环；目标、范围、交付或副作用不适用时走正常理解路径。已有普通澄清不被流程匹配抢占。

日期默认值仅支持提取时明确声明的“本轮用户当地今天”；其他参数不把来源值当默认值。已绑定参数在补参期间保留，日期参照首次输入时间和用户时区。节点指令中未被精确槽位覆盖的变化值、未绑定的变量或缺少核验证据的模板不会自动启用。

定时任务可在启动环境中设置 `KAREN_SCHEDULE_WORKFLOW_BINDINGS`，值为定时任务 ID 到流程 ID 的 JSON 对象。使用 `--env-file .env` 启动时可在该文件中设置，例如：

```dotenv
KAREN_SCHEDULE_WORKFLOW_BINDINGS='{"01234567":"0123456789abcdef0123456789abcdef"}'
```

绑定对周期触发和 `/schedule run` 均生效。每次执行按流程 ID 加载最新启用版本，使用触发时间和任务时区填充模板默认参数。直接绑定跳过路由、自动匹配和规划，执行前仍检查当前能力、授权和图。流程不可用、参数缺失或图校验失败会结束本次任务。修改绑定配置后需重启 Karen；流程新版本启用后在下一次执行时自动生效。

## 模块接口

独立包 `karen.workflow` 导出：

- `ReusableWorkflows(root_dir, runs_dir, model, observer, matching_enabled=False)`：注入现有 ModelClient 和 Observer。
- `await start()` / `await close()`：存储锁、单 worker、退出 drain；先关闭流程 worker，再关闭 Observer。
- `submit(CompletedWorkflowRun)`：非等待式入队，返回 accepted/job_id 或拒绝原因；不在前台读文件或调用模型。
- `await resolve(WorkflowRequest)`：同步等待完整匹配/绑定结果；15 秒总预算，不确定或失败返回 no_match。
- `await bind(workflow_id, WorkflowRequest)`：按 ID 加载最新启用版并填充默认参数，不调用匹配模型。
- `record_outcome(...)`：异步核验复用结果，统计每次运行；明确业务失败或图失效暂停模板，不自动重放。
- `review_feedback(...)`：通过上一轮完成运行 ID、流程版本，或精确请求 ID 关联刚才的任务，后台判断否定和针对 unknown 标准的明确认可。证据记录原话、用户角色、标准 ID、原始事件/请求/trace 与来源运行；无关新话题、泛泛致谢不能改变模板状态。

CLI 装配默认 DeepSeek 非思考模型用于发现、核验、匹配与反馈，传输由现有客户端管理。worker 模型继续由执行库装配。流程模块自身的每次模型调用有 60 秒时限，结构错误或截断最多恢复一次，截断按通用规则增大输出预算；后台每作业总时限 120 秒，因此不会无限重试。输入载荷上限 256 KiB。单队列最多 32 个作业，队列满拒绝额外工作，不阻塞交互。模板候选检索使用 SQLite FTS5，最多 5 个候选进入匹配。Karen 的执行节点上限为 180 秒、整次引擎运行仍为 600 秒；流程模块的匹配与后台调用时限不随之增加。

`WorkflowResolution.status` 为 matched / needs_parameters / no_match。matched 包含本轮独立的 goal、graph_spec、模板 ID/版本及已绑定参数；needs_parameters 包含问题与已解析参数。内部原因不自动附加到用户回答中。

## 执行库协议

配套 DynamicAgentGraph 提供公共 `GraphSpec` 以及：

```python
result = await engine.run_graph(
    goal=current_goal,
    graph_spec=current_graph,
    policy=current_policy,
    cancellation_token=current_token,
)
```

该入口不调用 planner，沿用现有校验、编译、预算、取消、输出和运行记录。每次运行拥有新 run_id 和新状态。模型生成内容的节点仍调用 worker。当前实现不在指定图失败后自动另起规划运行，以免重置预算或重复副作用；无效模板记录失败并在后台暂停，后续请求可走正常路径。

模板只保存原生 GraphSpec。参数变化通过 input_field 映射、精确 binding site 与受限 text_slots 表达。fixed_inputs 是保持原值的源输入，独立于变量；请求与其固定行为冲突时不匹配。变量必须实际绑定到执行图；不能把未使用的开关声明成可切换步骤。

text_slots 指定种类（instruction、node_literal 或 state_literal）、owner、binding 和来源字符串的零基 occurrence。指令中的参数槽位转换为 `{{input._workflow_parameter_<name>}}` 及对应的强类型输入绑定，实际数据不拼接进指令；其他 literal 字符串仅在声明的位置做确定性组合，不执行表达式或代码。独立的固定说明文字即使碰巧含相同源值，也必须显式声明 role=invariant 并解释原因。拒绝错误位置、重叠、类型不符、保留字段碰撞和未声明的指令值；不新增工具、节点或依赖，只为 LLM 参数引用增加对应输入字段与 schema。

提取模型收到源输入与合法位置清单，输出 schema 限定可选字段和位置；模型端以 `{field,value}` 列表选择固定输入，边界转换为模块内部的字典。结构或泛化核验失败时，最多反馈修正两次，所有恢复仍共享作业总预算；不会仅因业务证据 unknown 而反复提取。参数 schema 直接使用执行库 SchemaSpec，并检查与来源输入/绑定目标的兼容性。新 GoalSpec 不复制旧 context、conversation、memory 或授权。

确定性编译器核对来源位置与结构，语义核验模型只接收实际参数化后的 prepared_graph/prepared_goal、来源目标和执行证据，不重复发送整份旧图。源值实例化后路径可能保持相同，但 literal 槽位会在每次实例化时重新组合；指令参数通过结构化输入提供。没有可用的已启用模板时，workflow.resolve 会记录拒绝原因与各状态模板数量。

启用依据不是模型一句“成功”：核验须覆盖原 GoalSpec 的全部成功标准，并提供以 `/evidence/` 开头、实际存在的执行证据指针。主观质量、外部浏览器渲染等没有独立证据时仍为 unknown。业务判断依然包含模型评估，不能保证所有语义错误都被发现。

核验读取已提交的录制产物，单文件最多 4 MiB、合计最多 8 MiB，再投影为最多 96 KiB 的证据载荷。较大文本保留预览、结尾、哈希和基于输出短值定位的有限摘录，并保留 URL、抓取时间等字段；超预算处明确标记截断或缺失。可见摘录只能证明其中呈现的信息，内容哈希相同不代表页面渲染成功或主观质量达标。

## 本地存储与失败边界

```text
~/.Karne/workflows/
├── .lock
├── index.sqlite
└── definitions/<workflow_id>/<version>.json
```

JSON 定义不可变，索引是模板状态的权威来源。保存先写临时文件并 fsync，以原子排他链接发布完整文件，再提交 SQLite 元数据/FTS 事务；不会覆盖已有版本。未索引孤立文件不会加载或启用，读取时检查路径、哈希和定义版本。新版本跳过失败事务留下的孤立文件名，避免覆盖或永久卡在同一版本号。来源使用配置 runs_dir 下的 run_id 和 graph_hash，不能通过任意 graph_ref 读取其他文件。目录 0700、文件 0600，不进入 Git。

SQLite 存储版本升级为 3：先获取实例锁，再事务迁移旧索引，保存不可变文件与 FTS 搜索内容，并建立请求来源索引。去重键包含来源运行、图哈希与审查版本/证据键；同一算法或同一反馈不反复发布。候选重审生成新版本：通过全部校验才启用；失败的新候选不取代原已启用版本。成功发布后旧版标为 superseded，仍可读取其原始定义、证据和使用记录。迁移或发布失败回滚索引；未知存储版本拒绝打开。

正常退出等待队列处理及写入完成；强退可以丢失尚未入库的候选/统计。存储损坏或锁被占用时，CLI 记录 workflow.unavailable，保持普通交互。观察故障不影响模板事务；模板事务失败不影响原任务结果。

## 可观测性

`--observe` 的“可复用流程 / Reusable workflows”面板展示当前模板状态和后台作业，可按模板/作业字段搜索，跳转后台详情或来源任务。模型输入/输出、发现、提取、核验、保存的全过程独立记录，敏感数据沿用现有脱敏规则。

- 来源任务完成后保持完成状态，不因为后台提取而重新显示运行中。
- 每个作业有独立 trace_id/job_id，以 source_trace_id 和 request_id 关联来源。
- workflow.discovery/submission：是否值得检查、入队或拒绝。
- workflow.extraction/validation：参数、适用范围、校验和业务证据。
- workflow.persistence/saved：去重、文件与索引发布结果；saved 在事务提交后记录。
- workflow.resolve/parameter_binding/execution：匹配、参数来源与实际执行。
- workflow.model_retry/extraction_repair：输出协议、结构与泛化判定的有界修正。
- workflow.review/feedback：算法重审、用户反馈证据与版本发布原因。
- workflow.paused/unavailable：暂停与存储不可用。
- 未记录终态且进程已结束的排队/运行作业显示 interrupted_unknown，而非保存成功。

界面支持中文和英文；原始参数、模型结果和技术标识保留原值。列表受现有 trace 文件/字节预算及模板条数限制，覆盖不足时显示警告；事件缺失不能证明步骤没有发生。

## 验证

离线测试：

```bash
uv run pytest tests/test_workflow.py tests/test_workflow_revisions.py tests/test_observability.py tests/test_cli.py
```

覆盖真实引擎运行记录→后台提取→重启加载→跨日参数绑定→指定图执行，以及证据不足、错误 schema、缺参多轮、取消、权限、工具版本、模板损坏、发布失败、队列饱和、退出等待、去重、反馈暂停与副作用失败不重放。

2026-10-24 隔离真实模型验收：实际抓取 GitHub Trending daily，模型提取项目/链接、生成 HTML，并通过文件工具写入和回读。后台自动提取并启用模板；新请求改为 weekly 与新文件路径，匹配后完成同样处理，planner 调用数 0，后台复用验收 supported。来源图由受控 fixture 提供，首次不是实时模型规划；此验收验证流程提取和复用链路，不是自主规划质量或全部项目覆盖率的评测，也未验证原生浏览器渲染、完整 HTML 文档结构或页面美观。

2026-10-27 验证：完整离线测试 598 项通过；调整核验载荷后，流程相关 63 项再次通过。覆盖旧索引迁移/回滚、旧 JSON 不变、新版本发布、日期与路径槽位、固定行为、精确来源认可、去重和可观测关联。真实 DeepSeek 对明确认可、普通致谢、条件性认可三个隔离样本的分类符合预期；这只是小样本检查，不代表分类准确率。

复制实际候选与其来源记录到临时目录后，后台重审生成 v2，结构错误清空，旧版保留。用新日期、新目录实例化 v2，确认旧指令日期移除、输出路径改变、固定打开步骤保留；未执行工具、未修改用户的实际流程库。v2 仍为 candidate：“美观”和浏览器实际展示缺少充分证据。核验模型也曾忽略 literal 槽位语义，最终一次响应出现 generalizable 字段与解释不一致；减少旧图干扰可以缓解混淆，仍不能保证模型语义判定可靠。本次不能宣称该真实候选已可自动复用，更没有绕过验收门槛强制启用。


## 重审与验收边界

重审只读取保存的来源图、GoalSpec、结果与已提交节点的记录，核对图哈希和来源状态。旧的无关 memory/context 不发送给提取和核验模型。来源丢失、损坏、暂停或无法核验时不启用。模型判定原任务不值得复用的审查会记录算法版本，避免每次启动重复处理；临时失败可在下次启动再审。

业务核验评价的是来源任务实际已经产生的结果；参数化安全评价的是 prepared_graph/prepared_goal，二者不互相冒充。用户认可只补足其明确确认的 unknown 标准，不能覆盖结构失败或客观失败，也不能证明未来每次执行都成功。含糊认可继续保持 unknown。审批证据与新版本一同持久化；接受输入不会直接更新旧 JSON 或把旧记录的状态强改为 enabled。

离线新增测试位于 `tests/test_workflow_revisions.py`，覆盖固定/变量区分、精确槽位、跨日与路径组合、旧库迁移及中断回滚、源请求反馈关联、新话题隔离、版本发布失败、原定义保留与重启去重。模型的语义判断仍可能失误，遇到协议或证据不充分时保留候选。

### 展示时间的时区

实例化复用图时，将当前请求的 IANA 时区作为 `_karen_user_timezone` 绑定到每个 LLM 节点的输入，
并提示面向用户的文字和 HTML 按该时区转换时间，明确标注时区。原始抓取时间及证据仍保留 UTC。
实例化时也附加共用正文规则，把关键时间、归因和证据限制写进对应事实的句子。结构化交付继续保留契约字段。
仅将时区写入 GoalSpec.context 不保证执行节点能读取，因此这里使用实际节点输入绑定。
此改动作用于下一次实例化的流程；已生成页面需重新生成或单独修正。模型输出的具体转换仍需验收。

## 参数化的数据依赖边界

提取与语义核验版本 workflow_v5 要求沿实际绑定追踪参数对下游工具及交付的影响。来源任务成功写出流程说明或核验固定样例，不证明它已经是可换输入执行的图；若下游仍读取来源常量而非前序解析结果，或交付要求复述预期样例答案，应拒绝泛化。当前提取器只提升参数，不修改图拓扑和指令；需要新增依赖或改写交付行为时，应明确要求新的可执行来源，而不是把派生值和参考答案声明为固定输入来通过核验。该语义检查仍依赖模型，不能替代多输入实际执行验收。

泛化核验现在额外生成一条符合声明用途的新请求和一组不同参数，逐项检查参数齐全、确实改变且符合 schema，然后用正式参数编译器生成第二份执行图。核验模型同时检查这份换输入后的实际图，原任务的 criteria 仍只根据原始证据验收。缺失、未改变或无法编译的探测输入不得启用，即使模型声称原任务成功。探测过程不执行工具，不访问外部服务、不重放副作用；它是静态泛化检查，不代表新输入已真实运行成功。探测请求与编译图通过 workflow.generalization_probe 留在观测中。模型探测沿用每次 60 秒、8192 输出 token、已有契约重试与后台作业 120 秒总截止时间，不扩大预算；失败或超时不会启用模板。现有历史模板不因规则版本更新自动获得新验收结论。

2026-11-09 验证：相关流程、任务管理及观测离线测试 141 项通过，新增参数编译断言单独通过。真实模型在换输入后的图中识别并拒绝了下游仍使用固定样例的历史模板；正确模板的在线核验遇到模型服务连接失败，未完成，不计为通过。该有限检查不代表泛化准确率或对任意输入的执行保证。
## 手动启用与禁用

运行观测页的流程定义详情支持按版本启用/禁用。手动启用是用户明确选择，不代表自动业务核验通过；保留原核验证据，实际请求仍经过匹配、授权和图校验。禁用将状态设为 paused，停止参与后续匹配，不中断已有执行。同一流程最多保留一个已启用版本。

运行观测页支持删除指定流程版本。删除后索引标为 deleted 并移除搜索条目，列表和匹配不再提供该版本，也不能重新启用；其他版本不受影响。保留不可变定义和历史执行证据，晚到的结果或重审不能恢复该版本。此操作不撤销已开始的执行。

反事实探针接收流程目的、适用范围、排除条件、固定输入和参数契约。参数绑定位置由现有编译器检查，验证阶段继续检查实际编译后的图和可追溯证据。

### 已审查流程的确定性节点

对于已独立核对、图和目标完整匹配的工作流，纯数据转换和基于工具回执的结果汇报可由确定性的本地实现完成，无需调用模型。仍执行原图、审批、Schema 校验、工具调用与留档。本地实现仅匹配已审查的节点指令、Schema 和实际输入，未识别的格式、截断、数据缺失、回执不一致或重试均回到原模型路径。不同运行之间不共享中间数据。

首个应用为 GitHub Daily Trending 的榜单解析和交付回执汇报：不改变仓库顺序及字段，不补造来源未提供的信息，不把打开请求当作页面渲染验收。本地执行的实际供应商调用和 Token 为零，图中的逻辑模型节点计数保持不变。通过 `KAREN_REVIEWED_LOCAL_WORKERS=off` 可恢复原先的模型执行方式。

### 限制说明的展示范围

标准交付的最终模型调用可附带一个可选的展示索引列表，标记不影响用户结论、交付、可信度或后续行动的内部限制，以及正文已充分说明的重复项。列表只供 Karen 展示，不属于执行图的输出契约；原来的 `limitations` 字符串列表或旧版 description 对象列表、证据、原始执行记录全部保留。程序只在完整成功、原始结果摘要校验匹配且索引有效时隐藏相应条目。部分完成、失败、无法确定、历史未分类、自定义输出契约和 JSON 原始输出仍保留原信息。已审查日榜的 HTML 已包含采集备注，交付回执不重复正文中的辅助备注。不开启额外模型调用。通过 `KAREN_LIMITATION_PRESENTATION=full` 恢复原有展示策略。

用户明确要求完整限制、过程或审计细节时，原目标生成阶段标记 `full_limitation_delivery`；该标记使展示分类和已有的内部诊断代码过滤都不适用。常规场景中无法确认展示范围时仍显示限制。

最终或中间模型节点出现封闭对象 Schema 未声明的根级 null 属性，或标准取证/交付结构中精确的 JSON 响应格式标记 `"type":"json_object"` 时，如果其余输出已经完整通过原 Schema，适配器可以去掉这些无业务值的附加字段；保留原模型响应观测记录。任何非空业务值、已声明字段、遗漏必填项或其他结构/类型错误都不会被修改，仍由原校验及重试机制处理。


### Final evidence handoff: nested cards and exact citation references

The lossless final-worker wire now recognizes homogeneous evidence rows inside
nested cards, including the standard `{"source": "...", "text": "..."}` shape.
It deduplicates only identical source metadata; every row, observation,
limitation and ordering is retained. For the ordinary final source/text
evidence schema, an optional wire-only source_ref can select one exact source
string from the existing table. Karen restores the original string before
engine validation and persistence, keeps the model's evidence text unchanged,
and rejects unknown/misplaced references. The next permitted attempt uses the
full original input and schema without packing. Specialized source schemas,
small savings, or unavailable retry budget do not use the reference output.
The existing KAREN_FINAL_EVIDENCE_HANDOFF switch still controls the optimization.
