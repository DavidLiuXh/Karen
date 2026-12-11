"""Render the fixed GitHub Trending delivery from extracted repository data."""

from html import escape
from urllib.parse import urlsplit

from dynamic_graph import ToolDefinition
from dynamic_graph.execution.errors import ToolCallError

_CSS = """
:root{--bg:#0b0f16;--card:#151c26;--border:#26303d;--text:#e8eef6;--muted:#93a2b4;--accent:#5eead4;--accent2:#8b93f8;--gold:#f6c453;--shadow:0 12px 28px rgba(0,0,0,.38);--chip:rgba(94,234,212,.12)}
@media (prefers-color-scheme: light){:root{--bg:#f2f5fa;--card:#ffffff;--border:#e3e9f1;--text:#0f172a;--muted:#5a6b80;--accent:#0f766e;--accent2:#4338ca;--gold:#b45309;--shadow:0 10px 24px rgba(15,23,42,.10);--chip:rgba(15,118,110,.10)}
}
*{box-sizing:border-box}
body{margin:0;padding:0;font-family:system-ui,-apple-system,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;color:var(--text);background:radial-gradient(1000px 500px at 10% -12%,rgba(94,234,212,.16),transparent 60%),radial-gradient(900px 460px at 90% -6%,rgba(139,147,248,.18),transparent 62%),var(--bg);background-attachment:fixed;-webkit-font-smoothing:antialiased}
.wrap{max-width:1200px;margin:0 auto;padding:40px 20px 64px}
.hero{background:linear-gradient(160deg,rgba(94,234,212,.10),rgba(139,147,248,.10));border:1px solid var(--border);border-radius:22px;padding:30px 28px;box-shadow:var(--shadow)}
.pill{display:inline-block;font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);background:var(--chip);border:1px solid var(--border);border-radius:999px;padding:6px 12px;margin-bottom:14px}
h1{margin:0 0 10px;font-size:clamp(22px,3.2vw,34px);line-height:1.25;letter-spacing:-.01em}
.lede{margin:0 0 20px;color:var(--muted);font-size:15px;line-height:1.7;max-width:76ch}
.facts{list-style:none;display:flex;flex-wrap:wrap;gap:10px;margin:0;padding:0}
.facts li{display:flex;min-width:0;max-width:100%;align-items:center;gap:8px;background:var(--card);border:1px solid var(--border);border-radius:12px;padding:8px 14px;font-size:13px;color:var(--muted)}
.facts li strong,.facts li a{color:var(--text);font-weight:600;text-decoration:none;word-break:break-all}
.facts li a{border-bottom:1px dashed var(--border)}
.facts li a:hover{color:var(--accent)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,320px),1fr));gap:18px;margin-top:26px}
.card{display:flex;flex-direction:column;background:var(--card);border:1px solid var(--border);border-radius:18px;padding:20px;box-shadow:var(--shadow);transition:transform .18s ease,border-color .18s ease}
.card:hover{transform:translateY(-3px);border-color:var(--accent)}
.card-top{display:flex;align-items:flex-start;gap:12px}
.rank{flex:0 0 auto;width:30px;height:30px;border-radius:10px;display:grid;place-items:center;font-size:13px;font-weight:700;color:var(--accent);background:var(--chip);border:1px solid var(--border)}
.repo{margin:0;font-size:16px;line-height:1.4;font-weight:700}
.repo a{color:var(--text);text-decoration:none;word-break:break-word}
.repo a:hover{color:var(--accent);text-decoration:underline}
.desc{overflow-wrap:anywhere;margin:14px 0 0;font-size:13.5px;line-height:1.65;color:var(--muted);flex:1 1 auto}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:16px 0 0}
.stat{background:rgba(127,127,127,.07);border:1px solid var(--border);border-radius:12px;padding:8px 10px}
.stat .k{display:block;font-size:11px;color:var(--muted);letter-spacing:.04em;margin-bottom:3px}
.stat .v{display:block;font-size:14px;font-weight:700;font-variant-numeric:tabular-nums}
.stat.today .v{color:var(--gold)}
.card-foot{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:16px;padding-top:14px;border-top:1px solid var(--border);font-size:12.5px;color:var(--muted)}
.lang{display:inline-flex;align-items:center;gap:7px;color:var(--text);font-weight:600}
.dot{width:9px;height:9px;border-radius:50%;background:var(--accent2);box-shadow:0 0 0 3px var(--chip)}
.foot{margin-top:30px;text-align:center;font-size:12.5px;color:var(--muted);line-height:1.7}
@media (max-width:520px){.wrap{padding:24px 14px 48px}
.hero{padding:22px 18px;border-radius:18px}
.card{padding:16px}
}
"""


def github_trending_renderer():
    text = {"type": "string"}
    repo_keys = ("name", "url", "description", "language", "stars", "forks", "stars_today", "built_by")
    repo = {"type": "object", "properties": dict.fromkeys(repo_keys, text),
            "required": list(repo_keys), "additionalProperties": False}
    data_properties = {
        "source_url": text, "fetched_at": text, "as_of_local": text,
        "repos": {"type": "array", "items": repo}, "notes": text,
    }
    input_properties = {
        "date": text, "timezone": text, "trending_data": {
            "type": "object", "properties": data_properties,
            "required": list(data_properties), "additionalProperties": False,
        },
    }

    def github_link(url):
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != "github.com":
            raise ToolCallError("Trending links must use HTTPS on github.com")
        return escape(url, quote=True)

    async def render(data, _context):
        trending = data["trending_data"]
        title = escape(f"GitHub Trending · {data['date']}（{data['timezone']}）")
        source = github_link(trending["source_url"])
        count = len(trending["repos"])
        fetched = escape(trending["fetched_at"] or "抓取时间未提供")
        cards = []
        for rank, entry in enumerate(trending["repos"], start=1):
            url = github_link(entry["url"])
            row = {key: escape(value or "未提供") for key, value in entry.items() if key != "url"}
            stats = "".join(
                f'<div class="stat {style}"><span class="k">{label}</span>'
                f'<span class="v">{row[key]}</span></div>'
                for key, label, style in (
                    ("stars", "总星数", ""), ("forks", "Fork 数", ""),
                    ("stars_today", "今日新增星数", "today"),
                )
            )
            cards.append(
                f'<article class="card"><div class="card-top"><span class="rank">{rank}</span>'
                f'<h2 class="repo"><a href="{url}" rel="noopener noreferrer">{row["name"]}</a></h2></div>'
                f'<p class="desc">{row["description"]}</p><div class="stats">{stats}</div>'
                f'<div class="card-foot"><span class="chip">{row["language"]}</span>'
                f'<span class="chip">Built by: {row["built_by"]}</span></div></article>'
            )
        return {"html": (
            '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{title}</title><style>{_CSS}</style></head><body><div class="wrap">'
            f'<header class="hero"><span class="pill">Daily Trending</span><h1>{title}</h1>'
            '<p class="lede">按来源顺序展示抓取时的榜单，排名与星数可能随时间变化。</p><ul class="facts">'
            f'<li><span>数据来源</span><a href="{source}">{source}</a></li>'
            f'<li><span>仓库数量</span><strong>{count}</strong></li>'
            f'<li><span>抓取时间</span><strong>{fetched}</strong></li></ul></header>'
            f'<main class="grid">{"".join(cards)}</main>'
            f'<footer class="foot">{escape(trending["notes"])}</footer></div></body></html>'
        )}

    return ToolDefinition(
        "github.render_daily_trending", "1.0.0",
        "Render the fixed Chinese GitHub Daily Trending HTML layout from extracted repository records.",
        {"type": "object", "properties": input_properties,
         "required": list(input_properties), "additionalProperties": False},
        {"type": "object", "properties": {"html": text}, "required": ["html"], "additionalProperties": False},
        render, read_only=True,
    )
