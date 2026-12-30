"""Opt-in real intent and planner, isolated task ledger and bounded launcher."""
import json
import os

import pytest

from dynamic_graph import DynamicGraphEngine, EngineConfig, ModelBindings
from karen import IntentRecognizer, IntentSession, Karen
from karen.model.models import KarenPlannerModel, KarenWorkerModel, deepseek_client
from karen.model.response import format_result
from karen.task import TaskInteraction, TaskManager
from karen.task.resources import ExecutionResources
from karen.task.storage import TaskStore
from karen.tools import browser
from test_historical_task_routing import seed, append_exchange
from test_waiting_ownership_competition import seed_waiting


@pytest.mark.skipif(os.getenv("KAREN_BROWSER_LIVE") != "1", reason="opt-in live DeepSeek")
@pytest.mark.parametrize("followup", [True, False])
async def test_real_browser_request_through_task_entrypoint(tmp_path, monkeypatch, followup):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    targets = (["https://example.com/report?q=1#image", "https://example.org/photo?q=2#section"] if followup
               else ["https://example.com/"])
    call_log = []
    original_launch = browser._launch

    async def launch(url, deadline):
        call_log.append(url)
        # Only the single explicit public test URL can actually launch during
        # the opt-in OS acceptance. Follow-up batch never touches the desktop.
        if not followup and os.getenv("KAREN_BROWSER_OS_LIVE") == "1":
            assert url == "https://example.com/"
            return await original_launch(url, deadline)
        return "requested"

    monkeypatch.setattr(browser, "_launch", launch)
    backend = deepseek_client()
    planner = deepseek_client(reasoning_effort="medium")
    guard = ExecutionResources()
    engine = DynamicGraphEngine(
        config=EngineConfig(runs_dir=tmp_path / "runs"),
        models=ModelBindings(KarenPlannerModel(planner), KarenWorkerModel(backend)),
    )
    engine.register_tool(guard.independent_effect(browser.browser_open_urls_tool()))
    store = TaskStore(tmp_path / "tasks")
    owner = "cafe0011"
    if followup:
        seed(store, owner, "找两份资料的公开来源", "旧资料甲：https://example.com/report?q=1；旧资料乙：https://example.org/photo?q=2。")
        append_exchange(store, owner, "再次获取相关资料",
                        f"这次提供两条链接：甲 [查看]({targets[0]})；乙 [查看]({targets[1]})。")
        seed_waiting(store, "cafe0022", "帮我用浏览器打开",
                     "请提供要用浏览器打开的具体对象：网址、本地文件路径或页面名称。")
    agent = Karen(intent=IntentRecognizer(backend, capabilities=engine.list_capabilities),
                  engine=engine, resources=guard,
                  approved_call=store.approved_call, link_run=store.link_run)
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    if followup:
        ui.focus = owner
    try:
        question = "打开它们" if followup else "用默认浏览器打开 https://example.com/"
        await ui.accept_input(question)
        await manager.drain()
        actual = ui.submitted_task_id
        assert actual and (not followup or actual == owner)
        task = manager.tasks[actual]
        row = list(store.history(actual))[-1]
        print("BEFORE APPROVAL", task.state, row["error"], row["approval_json"], flush=True)
        assert task.state == "waiting_approval" and not call_log
        approval = json.loads(row["approval_json"])
        assert approval["tool"] == browser.CAPABILITY
        assert approval["summary"]["parameter_summary"]["urls"] == targets
        assert manager.decide_approval(approval["approval_id"], approved=True)
        await manager.drain()
        task = manager.tasks[actual]
        result = task.turn.result
        print("AFTER APPROVAL", task.state, call_log, result.outputs if result else None, flush=True)
        assert task.state == "completed" and call_log == targets
        assert result.execution_status == "COMPLETED"
        assert result.outputs.get("browser_launches") == [{"url": u, "status": "requested"} for u in targets]
        assert all(u in format_result(result) for u in targets)
        assert "不代表网页已加载" in format_result(result)
        print("RESULT", json.dumps(result.usage.model_dump(mode="json") if hasattr(result.usage,"model_dump")
                                   else result.usage, ensure_ascii=False), flush=True)
    finally:
        await manager.close()
        store.close()
