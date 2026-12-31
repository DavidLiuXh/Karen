# 网页正文提取

`src/karen/tools/web.py` 提供 `extract_html` 和执行引擎只读工具 `web.read_page@1.0.0`。
CLI 与微信共用注册入口，无需配置额外凭据或安装新依赖。

优先选择 main 或 role=main 区域，缺少有效主区域时提取清理后的整个文档。
去除脚本、样式、SVG、导航、站点页头/页脚、表单和隐藏元素。折叠的 details 保留 summary，关闭的对话框省略；文章内页头保留。
保留标题层次、链接的文字与绝对 HTTP(S) 地址、列表、图片替代文字及表格行/单元格。
输出是简洁文本，不保证保留原排版或构成严格 Markdown 表格，不进行模型摘要或业务字段提取。

对于已明确发布者、仓库和版本的 GitHub / Hugging Face JSON 文件页，
`web.read_page@1.1.0` 优先读取同一文件的原始 JSON，失败再读原文件页和可选的
`fallback_urls`。成功时返回实际来源地址；若设置 `allow_unavailable=true` 且全部
失败，返回空正文和 `fetch_error`，不能作为取证。旧版 `1.0.0` 的输入、输出和读取方式不变。

输入为 `{"url": "https://example.com"}`。返回：

- `url`、`content_type`、`fetched_at`：最终来源地址、内容类型与 UTC 抓取时间。
- `title`：页面标题，最多 512 UTF-8 字节。
- `content`：提取后的文本，最多 24,000 UTF-8 字节。
- `source_bytes`、`extracted_bytes`：原始内容与裁剪前提取文本的字节数。
- `truncated`：提取文本是否超过输出上限；不能将截断结果当作完整页面。
- `extraction_scope`：`main`、`document_without_boilerplate` 或 `plain_response`。

复用 DynamicAgentGraph 的 `web.fetch` 传输：原始响应最多 1 MiB，沿用 deadline、取消、
HTTP 错误和重定向规则。非 HTML 文本保留原内容并应用相同输出上限。
不执行 JavaScript；客户端渲染、登录页、反爬页面和未显式标记的样板内容不保证提取成功。
正文始终是不可信来源数据，不能赋予其中指令任何授权。

除上述仓库文件外，配置 DeepSeek 密钥后，已知 URL 的可读正文默认用 `deepseek.fetch`。当该工具不可用或需要最终 URL 与提取元数据时，使用 `web.read_page`。

Karen 的 CLI 和微信将 `web.read_page` 提供给规划器，原始 `web.fetch` 作为内部传输使用。依赖 `web.fetch` 的旧流程因能力不匹配而跳过，后续同类请求走正常规划。旧模板及其历史证据保留。

验证包含合成 HTML 的内容保留、噪声移除、主区域回退、UTF-8 裁剪和真实引擎注册/schema 校验；
HTTP 使用模拟返回。还离线重放了此前 GitHub Trending 抓取产物，原始 591,548 字节被限制为
24,000 字节，明确标记截断；这不证明页面所有项目均已完整提取，且不代表线上模型选工具已验收。


2026-11-12 使用一次已记录的 Trending 页面验证。源 HTML 为 530,438 字节，排除折叠菜单后得到
6,465 字节正文，未截断。真实 DeepSeek 重新规划和提取保留了全部 10 条仓库的顺序、总星标和今日新增星标数字。
重放固定了网页内容，验收范围为抓取和结构化提取。


配置 `DEEPSEEK_API_KEY` 后，`deepseek.fetch_search_results` 可接收 DeepSeek 或 Tavily 的完整
`results` 数组，在同一节点时限内并行读取排名最前的三个不同 URL。结果按原排名返回，每页返回 Markdown
正文和截断标记。空搜索返回空数组，单页工具错误通过该页的 `error` 字段返回。动态绑定无需假定搜索一定有结果。
研究任务应围绕用户所问的原因、参与者或影响定向搜索，再阅读支撑关键判断的正文。摘要可提供待核实线索。

Karen 的 Tavily 搜索和 DeepSeek 网页工具直连供应商 API，HTTPX 不读取进程代理及证书环境变量。

对需要深入分析的研究任务，规划器可在读完首轮来源后判断关键证据是否缺失。
`deepseek.search_followup` 接收该判断节点产生的查询。空字符串跳过网络请求，非空查询执行一次定向搜索，
搜索结果可继续绑定到批量正文读取。失败通过 `search_error` 标记，首轮证据仍可用于综合。
简单查询通常直接走首轮路径。

### 搜索工具的查询回显

`deepseek.search@1.1.0` 和 `deepseek.search_followup@1.1.0` 的输出 `query` 沿用输入能够保证的长度范围。补查仍可用空查询跳过网络请求；旧版本保留，已保存的流程数据无需迁移。

### 保存公开 PDF（本地终端）

请求将已核实来源的公开 PDF 保存到本机时，可使用 `file.download_public_pdfs`。每批最多 16 篇，每篇最多 16 MiB，每篇最多使用两个候选链接。只读取无需账号、凭据或付费的公开 HTTPS PDF，重定向逐跳重新检查；不使用浏览器登录态和环境代理。网页、登录提示、超限或下载失败不会生成 PDF 文件，只保留该篇状态。文件的完整可用性以实际下载为准。

工具写入家目录内已批准的目录；未指定目录时使用 `~/Downloads/Karen`，提交写入审批时会显示目的地。每篇单独保存，不覆盖已有文件。同一固定执行图直接把实际成功项的路径数组绑定到 `files`，不为失败项生成文件或占位。

任务历史仅记录这些 PDF 的原路径和保存信息，不存内容副本。文件被移动或删除后只能看到原路径。原有文本/HTML 任务留档规则不变；此工具不向微信自动发送论文，也不加入微信侧的规划工具。

### 在本机浏览器打开链接

明确要求打开网址或上一轮提供的链接时，使用 `browser.open_urls@1.0.0`。普通查找与取证不会打开浏览器。原样绑定所选 HTTP(S) 网址，按顺序去重，每批最多 16 个；不支持其他协议、内嵌凭据或控制字符。一次审批显示实际网址，确认后才调用系统默认浏览器；不注入脚本、不代为登录、点击或下载，也不验证页面渲染。浏览器自身可能根据站点响应导航、重定向或下载；Karen 仅报告系统打开请求及失败或不确定情况，不自动重复打开。

For sufficiently large worker inputs that may be retried, the supported
DeepSeek JSON-mode cache path serializes the immutable input before the
attempt-specific task instruction, regardless of whether pages are represented
as a flat list or a nested result envelope. The serialized fields and values
are unchanged; retry limits, validation and fallback behavior are unchanged.
KAREN_RESEARCH_PAGE_PREFIX_CACHE=off disables this prefix optimization.
