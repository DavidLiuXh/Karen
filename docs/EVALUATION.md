# Karen 评测与修复协议 v1

- [P0 任务回归集与端到端验收](P0_REPLAY.md)

本轮评测对象是 Karen 当前产品流程：输入路由、澄清、GoalSpec、记忆写入与召回，以及 DynamicAgentGraph 的实际规划与执行。采用真实 DeepSeek、Ollama BGE-M3，不以模拟模型结果冒充模型评测。

## 冻结标准

- CLAMBER：官方 `require_clarification` 是必要澄清的判定依据。0 时应直接回答或产生 GoalSpec；1 时必须澄清，而且提问应解决参考澄清指出的实质缺口。这里是意图评测，GoalSpec 不代表任务执行完成。源文件实际 3,202 条，每条双重 JSON 编码。只向被测模块提供 question/context，参考问题和预测字段不输入 Karen。
- LongMemEval：历史完整按时间排序输入现有 ContextMemory；保留 user/assistant 角色和会话边界；每条消息经实际提取、核验、向量化。完成 flush 后关闭再启动，证明持久化跨重启有效。答案和 has_answer/answer_session_ids 不进入记忆或意图模型。最终回答用独立评分调用核对参考答案，时间计算、知识更新、信息缺失必须准确。
- 中文回归：路由、跨轮澄清、日期、并存偏好、居住地变更、未知个人信息与取消任务。必须满足明确路由/状态/原子事实断言；结果不得暴露断言列出的内部元数据。未知信息和解释类问题另作语义评分。未来扩充用例须保留本轮用例并另开基线。
- 执行成功必须是 COMPLETED 且 output_complete=true，同时通过业务断言。时间只存在 GoalSpec.context 不算日期约束正确，必须出现在目标、输入或成功标准中。
- 评分模型为 DeepSeek 的单独调用，使用固定评分提示词；不是官方 LongMemEval GPT-4o 分数。评分失败记 judge_error，不改判成功；硬断言失败不能被评分模型推翻。
- 每例首次尝试为本轮结果。既有模块重试保留在 model_calls 和 trace；不可选择某次成功覆盖前一次失败。修复后新建运行目录、保留旧结果。错误和判定失败均计入总分母。

## 数据范围与局限

CLAMBER 每个 category × label 各取两例，按原始行号确定开发/留出：共 12 例。LongMemEval oracle 每种 question_type 加 abstention 取两例，按完整历史消息数、ID 排序：共 14 例。中文合成用例共 12 例，8 个开发、4 个留出。先跑开发集取得基线并修复，然后首次打开留出集验收。

Oracle 只含官方证据会话，是短历史诊断，不能报告成完整 LongMemEval_S/M 的抗干扰召回能力。适配器也接受 S/M 的相同字段，但本轮不声称已经运行 S/M。优先短历史的抽样不具总体代表性，报告必须给出样本数和类别。公开数据时间不含时区，固定解释为 UTC，不能假称知道原作者时区。

数据预检发现 oracle 500 条中 43 条含晚于 question_date 的历史会话。协议拒绝未来泄漏；将这些原始记录作为无效输入单独列入 manifest.excluded_invalid_records，之后在有效记录中抽样。不会删除某例未来消息后继续把它计作成功，也不会因模型失败改变排除标准。

所有记忆、m3、SQLite、文件工具、执行记录、可观测记录在各例独立 runs/evaluation 目录。不会读取 ~/.Karne/context 或用户实际历史。中文天气执行使用符合正式工具 schema 的离线固定搜索响应；测试日期解析和规划，不能证明真实天气数据正确。文件读写使用真实工具但范围限制在例内 artifacts。没有注册浏览器或发送消息工具。

## 运行

公开源：

- https://github.com/zt991211/CLAMBER （clamber_benchmark.jsonl）
- https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned （longmemeval_oracle.json）

原始文件放在 runs/evaluation/data（不提交大数据），tests/fixtures/evaluation_selection_v1.json 保存校验和和固定 ID。全量 manifest 和每次 run.json 保存输入、版本、源码哈希，不能覆盖已有运行目录。

```bash
uv run --env-file .env python -m karen.evaluation prepare \
  --data-dir runs/evaluation/data --output runs/evaluation/manifest-v1.json
uv run --env-file .env python -m karen.evaluation run \
  --manifest runs/evaluation/manifest-v1.json \
  --split development --output runs/evaluation/baseline-v1 --concurrency 1
```

run 支持 --suite、--case 精确选择，--split heldout 验收留出集。每例 result.json 和汇总 results.jsonl/summary.json 包含首次结果、失败阶段、判定、模型调用/耗时、实际使用量；observability 下保存因果追踪。诊断时优先定位路由、澄清、提取、召回、评分、规划、执行哪一步失败，不直接修改最终答案。

`token_usage.json` 按模型角色汇总调用、失败和已知 token 用量，单例 `result.json` 也保留同口径统计。失败响应携带的用量计入总量，每项指标另列供应商未提供该值的调用数。

建议串行运行真实模型评测（`--concurrency 1`），减少服务并发与本地资源竞争的干扰。运行开始和结束分别校验两个项目 src 下的 Python、提示词文本和 JSON 资源哈希。`run.json` 的 `source_integrity=stable` 才能用于同版本比较；源码变化时保留所有结果并以 `SOURCE_CHANGED_DURING_EVALUATION` 报错，不能把该轮当作冻结版本验收。旧轮次没有结束校验，需在报告中明确其验证范围。

产品当前使用 DeepSeek Flash 的 JSON object 输出。意图理解、直接回答与执行启用低强度思考；记忆提取、核验、查询和精排保持非思考，遵守已有召回截止时间。各客户端设置和实际调用用量单独记录。评分器仍使用协议 1 原来的 DeepSeek Chat / function calling 请求，与产品工厂隔离，不随产品思考设置改变。严格 JSON/schema 校验、有界重试和原截止时间保持；思考模式不会自动提高评分或证明业务正确。

直接回答召回记忆的问题时，先生成候选回应，再用原始输入与原文证据复核前提和范围，两步及其重试共享同一截止时间。草稿不是事实证据；复核失败不发布初稿。没有实际 m1/m2/details 时不增加复核调用。需要执行的目标继续使用既有 GoalSpec 覆盖复核。所有阶段通过可观测记录区分，不能将直接回应当成执行库已完成的任务。

产品输出预算在结构化解析器组合前绑定到供应商请求，避免 include_raw 的并行封装丢弃生成参数。评分器显式保留旧请求不发送输出上限，不借产品预算变更修改冻结评分协议。清晰度初评、复核与要求核查共用 8192 token 输出上限及原 60 秒截止时间；这是思考模式预算调整，不能与旧 2048 配置当作同一推理配置比较。异步记忆提取和核验上限为 8192 token，共享原单阶段 30 秒截止时间；同步查询与精排仍为原 4096/8 秒预算。SDK 提前拒绝截断响应时与原始响应路径统一报告 MODEL_RESPONSE_TRUNCATED，保存已知用量及请求 ID，不接受片段、不按服务不可用重试同样的预算。

产品召回采用“先融合、再精排”：粗召回最多保留 80 条候选及其版本关系，不因完整记录的字节大小提前丢弃。精排使用语义摘要、来源角色、时间与状态等元数据，整个模型请求限制 24KB；失败时沿用融合顺序并标记降级；其正向词法核对同时使用摘要与合法来源原话，避免摘要翻译导致跨语言原文证据被排除。m3 补查显式沿用本轮排除事件 ID，不把当前问题再当作历史证据。最终上下文单独限制 12KB；m3 扩展限定在至多三个召回任务内，保留相邻用户补充和必要的助手衔接。展示时省略重复引文、截断的助手衔接有明确标记；完整原始记录留在 m3。

独立变体保存在 `tests/fixtures/evaluation_variants_v1.json`；转换成相同 manifest 格式后单独运行。变体明确关闭中文天气固定搜索响应，避免把与问题无关的固定资料提供给执行器。变体用于修复后补充回归，一旦用于诊断和修复，就不能继续声称它们是未见数据。

## 修复门槛

先保存完整开发基线，再按机制归类问题。通用修复不得读取评测 ID、参考答案、题面关键词白名单，或为某例加特殊分支。修复需有验证可观察行为与边界的离线测试，并对相应开发例真实复测；每个问题在对应项目单独本地提交。留出首次验收结果完整保留；若需据此继续修复，它就变成开发证据，不能再称未见留出。必要时补独立变体进行后续验收。

## 后续未见批次

`prepare-next` 从公开数据中排除所有 `--previous` 清单的 ID，并排除 LongMemEval 已使用问题的同源 `_abs` / 非 `_abs` 版本，防止同一证据历史被当作新的独立样本。验证原始文件 SHA256 不变后，各类别按 `sha256("karen-expansion-v1:" + ID)` 排序，选择 CLAMBER 四条、oracle 两条，交替分为开发与留出。选择不读取模型结果、不按历史长度优先、不修改评分协议。后续批次应把所有已使用清单都传入 `--previous`。

第一扩展批次共 38 条，19 开发、19 留出；LongMemEval 完整历史 10–24 条消息。仍属于 oracle，而非含大量干扰的 S/M。所有未来记录继续列为预检排除；原始标注疑点保持原分数，不混入新批次成绩。`tests/fixtures/evaluation_expansion_selection_v1.json` 保存源、清单校验和、ID、候选数量和历史大小。旧中文回归与公开样本另行复测，不计作未见成绩。

首轮扩展运行保留原来的文件工具配置。随后发现公开论文/会议推荐确实需要外部查证，文件工具无法完成这一任务；不能通过削弱目标的真实性要求来消除能力缺口。评测 case 可显式设置 `live_search=true`，注册与真实 CLI 相同的只读 Tavily 搜索；缺少配置时记 setup 错误，不静默退回文件工具。固定天气响应与实时搜索互斥。开启实时搜索的环境单独冻结清单并取得新基线，与文件工具环境分开报告；判定提示词和标签仍为协议 1，不修改原分数。工具查询和返回来源保存于每例执行/可观测记录。所有搜索只基于公开/合成数据。

```bash
uv run --env-file .env --no-sync python -m karen.evaluation prepare-next \
  --data-dir runs/evaluation/data --previous runs/evaluation/manifest-v1.json \
  --output runs/evaluation/manifest-expansion-v1.json
uv run --env-file .env --no-sync python -m karen.evaluation run \
  --manifest runs/evaluation/manifest-expansion-v1.json --split development \
  --output runs/evaluation/expansion-baseline-v1 --concurrency 3
```

## Fast paths that preserve task ownership

- `KAREN_TEXT_FAST_PATH=on` is the default for Karen entry points. An explicit rewrite of the immediately preceding direct reply can reuse the ordinary response path and its visible context. Mixed requests and those requiring evidence, delivery, or actions use the normal task path. `shadow` logs candidates without switching the route; `off` disables the new admission rule. Approval and interruption continue on the original checkpoint; a missing approval link cannot create a new run.
- `KAREN_DAILY_TRENDING_FAST_PATH=on` is also the default. The complete request “生成今天的 GitHub Trending 中文日榜 HTML，保存到 /tmp 并用浏览器打开” can bind a single compatible, enabled daily template already present in local storage. A new installation without that template, an ambiguous or stale template, incompatible permissions or timezone, and requests for other formats, scopes, or destinations use the ordinary path. The fixed graph validates the saved HTML before browser launch and never overwrites a same-named file. It does not bypass permissions, approvals, or checkpoints. Set `off` to disable or `shadow` to log matches only.
- In offline frozen replays, the rewrite went from five model calls to two. On the main-based branch, the daily report went from six calls on the general path, or five with legacy template matching and model-generated HTML, to three on the directly bound route. In a checkout where the legacy matcher already uses the fixed renderer, that comparison is four to three. Simulated network and browser responses establish handoff correctness, not a live token, latency, or rendering benchmark.

## GitHub Trending 日榜逐项验收

仅匹配已审查的目标、成功标准、执行图和固定渲染探针。现有文件回读哈希、链接、写入与打开回执均验证后，比较同一次运行已提交的源快照与报告结构：本地日期、仓库及链接、条数、源顺序、语言和星数/Fork 数。只证明与记录的源快照一致，不证明抓取服务未用缓存，也不证明浏览器实际渲染或排版质量。

一致且非抽查日：不请求后台模型。每周一抽查来源与文字，来源无法确定或不一致时，只复核涉源条件；先发来源、结构化结果和必要回执，保留旧的范围内回退。模板、目的、图指纹或交付证据不再符合时，沿用主分支原复核。此改动不改变请求或定时任务的前台图选择：只有实际记录使用固定渲染器且通过验收边界的图才有资格。未观察到的视觉条件保留 unknown，不能当作验收通过。可用 `KAREN_DAILY_DETERMINISTIC_ACCEPTANCE=off` 恢复旧路径。

四次归档回放：三次可不调用模型，一次周抽查只剩一个条件；该样本的证据 JSON 约 22,865 → 9,730 字节（不含提示词）。四次同长度篡改均不走快速验收。回放使用隔离文件和已记录的提交回执，不是线上 token 实测或真实浏览器验收。
