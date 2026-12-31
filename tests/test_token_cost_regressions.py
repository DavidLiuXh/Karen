"""Regression cases from real task cost traces; synthetic data, no real side effects."""
from datetime import UTC, datetime
import json
from types import SimpleNamespace

import pytest
from dynamic_graph import ModelResponse
from karen.context import ContextMemory, DetailQuery
from karen.context.contracts import SourceRef
from karen.context.storage import encode
from karen.intent import IntentRecognizer, IntentSession, InputRouting
from karen.intent.recognizer import ClarificationItem, Message
from test_context import LocalEmbeddings, MemoryModel, event, query
from intent_helpers import ClarityAwareModel


@pytest.mark.asyncio
async def test_implicit_conversation_detail_retains_business_evidence_and_raw_access(tmp_path):
    service = ContextMemory(root_dir=tmp_path, model=MemoryModel(), embeddings=LocalEmbeddings())
    await service.start()
    try:
        user = event("星河项目每周复盘，只使用公开资料。")
        goal = event("", kind="goal_created").model_copy(update={"payload": {
            "objective": "总结星河项目",
            "inputs": {"topic": "项目成本"},
            "success_criteria": [{"description": "给出实际消耗"}],
            "context": {"constraints": ["仅使用公开资料"],
                        "supporting_facts": ["预算为十万元"],
                        "response_instruction": "GENERATED_RESPONSE_PROMPT " * 120,
                        "execution_instruction": "GENERATED_EXECUTION_PROMPT " * 120,
                        "input_routing": {"reason": "INTERNAL_ROUTE"},
                        "time_context": {"tz": "Asia/Shanghai"}},
            "output_schema": {"properties": {f"field{i}": {"description": "GENERATED_FIELD"} for i in range(100)}},
            "input_schema": {"type": "object"},
        }})
        result = event("", kind="task_result").model_copy(update={"payload": {
            "outputs": {"answer": "项目完成了一次测试。", "limitations": ["缺少完整日志"]},
            "execution_status": "FAILED", "phase": "execution",
            "diagnostics": [{"code": "TOOL_ERROR", "message": "读取报告超时"}],
            "artifacts": [{"node_id": "INTERNAL_NODE", "path": "/tmp/internal.json"}],
            "recording": {"path": "/tmp/run"},
        }})
        for item in (user,goal,result):
            await service.flush(service.submit(item, raw_only=True))
        raw = await service.search_details(DetailQuery(text="",request_id="task-1"))
        compact = await service.search_details(DetailQuery(text="",request_id="task-1",view="conversation"))
        compact_texts = {hit.text for hit in compact.hits}
        for content in ("星河项目每周复盘，只使用公开资料。","总结星河项目","项目成本","给出实际消耗",
                        "仅使用公开资料","预算为十万元","项目完成了一次测试。","缺少完整日志","FAILED",
                        "TOOL_ERROR","读取报告超时"):
            assert content in compact_texts
        assert not any("GENERATED_" in hit.text or "INTERNAL_" in hit.text for hit in compact.hits)
        raw_bytes = len(encode([x.context() for x in raw.hits]).encode())
        compact_bytes = len(encode([x.context() for x in compact.hits]).encode())
        print(f"DETAIL raw={raw_bytes} compact={compact_bytes} hits={len(raw.hits)}->{len(compact.hits)}")
        assert compact_bytes < raw_bytes / 3
        # An explicit exact reference stays resolvable even in conversation view.
        selected = next(x for x in raw.hits if x.source.pointer == "/payload/context/response_instruction")
        exact = await service.search_details(DetailQuery(text="",sources=[selected.source],view="conversation"))
        assert exact.hits and exact.hits[0].source.pointer == selected.source.pointer
        assert "GENERATED_RESPONSE_PROMPT" in exact.hits[0].text
        assert (await service.load_event(goal.event_id)).payload == goal.payload
    finally:
        await service.close()


@pytest.mark.parametrize("external,awaiting,operation", [(False,False,False),(True,False,False),(False,True,False),(False,False,True)])
async def test_context_answer_uses_existing_clarity_and_preserves_execution_guards(external,awaiting,operation):
    class AnswerModel(ClarityAwareModel):
        async def generate(self, request):
            if request.role == "intent_clarity":
                result = await super().generate(request)
                # An action-bearing request correctly selects assess. The other
                # guards must reject even a contradictory affirmative flag.
                result.payload["answer_from_context"] = not operation
                if external:
                    result.payload["external_information_needed"] = ["需要核对最新资料"]
                if awaiting:
                    result.payload["questions"] = [{"question_id":"","kind":"missing_requirement",
                        "text":"请确认必要信息","resolution_source":"user","blocking_reason":"缺少必要前提"}]
                return result
            return await super().generate(request)
    answer={"decision":{"outcome":"reply","answer":"你可能希望建立独立复盘能力。"}}
    goal={"decision":{"outcome":"ready","goal":{"objective":"执行用户指定任务","success_criteria":["实际交付"]}}}
    model=AnswerModel([goal if external or operation else answer])
    routing=InputRouting(input_types=["task_request"],handling="assess",task_relation="new",reason="fixture")
    memory={"m1":[],"m2":[],"details":[{"text":"我想学会独立复盘。","source":{"event_id":"e","pointer":"/payload/content","source_role":"user"}}],
            "coverage":{"requires_history":False}}
    text="把已有记录整理并保存为文件" if operation else "结合我们之前的交流，给我一个具体建议"
    session=await IntentRecognizer(model).advance(IntentSession(),text,routing=routing,memory_context=memory)
    roles=[r.role for r in model.requests];print("ROLES",roles)
    if awaiting:
        assert session.questions and session.goal is None
    elif external or operation:
        assert session.goal is not None and "intent" in roles
    else:
        assert session.reply == answer["decision"]["answer"]
        assert "intent" not in roles and roles == ["intent_clarity","intent_response","intent_response_review"]


async def test_task_result_outputs_wrapper_and_phase_evidence_are_repaired_without_model_retry(tmp_path):
    class OutputModel(MemoryModel):
        def extract_event(self,item):
            if item["event_type"] == "task_result":
                return {"facts":[],"summaries":[{"text":"任务在规划阶段失败：未取得资料。",
                    "event_kind":"task_result","evidence":[
                        {"event_id":item["event_id"],"pointer":"/payload/phase","quote":None},
                        {"event_id":item["event_id"],"pointer":"/payload/diagnostics/0/code","quote":None},
                        {"event_id":item["event_id"],"pointer":"/payload/limitations/0","quote":"未取得资料"}]}]}
            return super().extract_event(item)
    model=OutputModel()
    service=ContextMemory(root_dir=tmp_path,model=model,embeddings=LocalEmbeddings())
    await service.start()
    try:
        result=event("",kind="task_result").model_copy(update={"payload":{
            "execution_status":"FAILED","phase":"planning","diagnostics":[{"code":"PLANNING_BLOCKED"}],"outputs":{"limitations":["未取得资料"]}}})
        await service.flush(service.submit(result))
        requests=[r for r in model.requests if r.role=="memory_extract"]
        assert len(requests)==1
        _, memories, _=service.storage.snapshot()
        row=next(m for m in memories.values() if m.text.startswith("任务在规划"))
        assert {(s.pointer,s.quote) for s in row.sources} == {
            ("/payload/phase","planning"),("/payload/diagnostics/0/code","PLANNING_BLOCKED"),("/payload/outputs/limitations/0","未取得资料")}
    finally:
        await service.close()


async def test_batch_fallback_preserves_todo_when_only_tool_row_invalid(tmp_path):
    from test_proactive_todos import TodoModel, event as todo_event, change, COMMITMENT, TodoStore
    model=TodoModel({COMMITMENT:[change("add",COMMITMENT,"提交报表")]})
    service=ContextMemory(root_dir=tmp_path,model=model,embeddings=LocalEmbeddings())
    await service.start()
    try:
        first=todo_event("user-1",COMMITMENT)
        second=todo_event("tool-1","结果",role="task_result",capture=False,offset=1).model_copy(update={"request_id":first.request_id})
        for item in (first,second):service.submit(item,deferred=True)
        original=model.generate
        async def generate(req):
            resp=await original(req)
            if req.role=="memory_extract" and "new_event_ids" in req.input_data:
                for row in resp.payload["events"]:
                    if row["event_id"]==second.event_id:
                        row["summaries"][0]["evidence"][0]["pointer"]="/payload/not_present"
            return resp
        model.generate=generate
        service.finish_request(first.conversation_id,first.request_id)
        await service.flush()
        single=[r.input_data["new_event_id"] for r in model.requests if r.role=="memory_extract" and "new_event_id" in r.input_data]
        assert single==[second.event_id]
        assert [r["title"] for r in TodoStore(service.storage).open()]==["提交报表"]
    finally:
        await service.close()


async def test_colliding_state_symbol_renamed_locally_without_second_plan(tmp_path):
    from dynamic_graph import DynamicGraphEngine, EngineConfig, ExecutionPolicy, FakeModelClient, GoalSpec, ModelBindings
    from karen.model.models import KarenPlannerModel
    from test_planner_local_contract_repair import obj,state,worker
    text={"type":"string"}; envelope=obj(value=text)
    graph={"dsl_version":"1.0","state_fields":{"followup_pages":state(text),"result":state(text)},
        "nodes":[worker("followup_pages",obj(),{},envelope,[{"field":"followup_pages","output_pointer":"/value"}],[]),
                 worker("compose",envelope,{"value":{"source":"state","field":"followup_pages","pointer":""}},
                        envelope,[{"field":"result","output_pointer":"/value"}],["followup_pages"])],
        "outputs":{"value":{"source":"state","field":"result","pointer":""}}}
    planner=FakeModelClient([{"response_version":"1.0","outcome":"graph","graph":graph,"diagnostics":[]}])
    workers=FakeModelClient([{"value":"查证依据"},{"value":"查证依据"}])
    engine=DynamicGraphEngine(config=EngineConfig(runs_dir=tmp_path),models=ModelBindings(KarenPlannerModel(planner),workers))
    result=await engine.run(goal=GoalSpec(objective="交付结果",output_schema=envelope),
                            policy=ExecutionPolicy(max_planning_rounds=1))
    assert result.execution_status=="COMPLETED", result.diagnostics
    assert result.outputs=={"value":"查证依据"} and len(planner.requests)==1
    assert graph["nodes"][0]["writes"][0]["field"]=="followup_pages"
    assert workers.requests[1].input_data["value"]=="查证依据"


def test_symbol_normalization_preserves_literal_data_and_avoids_new_collisions():
    from karen.model.state_names import separate_state_names
    literal={"literal":{"source":"state","field":"read","pointer":""}}
    graph={"nodes":[{"id":"read","input_bindings":{"x":literal},"writes":[{"field":"read","output_pointer":""}]},
                    {"id":"state_read","input_bindings":{"x":{"source":"state","field":"read","pointer":""}},"writes":[]}],
           "state_fields":{"read":{},"state_read_1":{}},
           "outputs":{"read":{"source":"state","field":"read","pointer":""}}}
    repaired,count=separate_state_names(graph)
    assert count==1 and repaired["nodes"][0]["input_bindings"]["x"]==literal
    new=repaired["nodes"][0]["writes"][0]["field"]
    assert new=="state_read_2" and repaired["outputs"]["read"]["field"]==new
    assert repaired["nodes"][1]["input_bindings"]["x"]["field"]==new
    assert graph["outputs"]["read"]["field"]=="read"


@pytest.mark.parametrize("scenario",["insight","retry","file","external"])
async def test_real_model_routes_context_without_sacrificing_requested_work(scenario):
    import os
    if os.getenv("KAREN_TOKEN_AUDIT_LIVE")!="1":
        pytest.skip("opt-in synthetic DeepSeek evaluation")
    from karen.model.models import deepseek_client
    backend=deepseek_client()
    calls=[]
    class Capture:
        @property
        def metadata(self):return backend.metadata
        async def generate(self,req):
            resp=await backend.generate(req)
            calls.append((req.role,resp.usage))
            if req.role=="intent_clarity":print("CLARITY",scenario,resp.payload,flush=True)
            return resp
    text="结合我们过去的交流，提出一个我可能没有意识到的真实需求，并给我一个惊喜。"
    routing=InputRouting(input_types=["task_request"],handling="assess",task_relation="new",reason="needs known context")
    sess=IntentSession()
    if scenario=="retry":
        sess=IntentSession(messages=(Message(role="user",content=text),
                    Message(role="assistant",content="请补充判断依据。")),
                    clarification_items=(ClarificationItem(question_id="q1",text="请补充判断依据。",asked_after=0),))
        routing=InputRouting(input_types=["task_control"],handling="assess",task_relation="continue",reason="clarifying prior request")
        text="依据这段时间我们交流的已有记录即可。"
    elif scenario=="file":
        text="依据这些历史记录，整理成一份 Markdown 文件保存到 /tmp/insight.md。"
    elif scenario=="external":
        text="联网查找本周发布的三篇关于 Transformer 表达能力的原始论文，核验论文链接，并按照之前的学习偏好解释创新点。"
    detail_texts=["我希望不仅找到错误，更要知道类似错误为何反复发生。",
                  "在学习新算法时，请先让我独立思考，再分层给提示。",
                  "复查时希望给出可验证的标准，而不是让我重复检查同一内容。"]
    memory={"status":"ok","coverage":{"requires_history":False,"complete":True,"query_kind":"detail"},
            "details":[{"text":item,"source":{"event_id":f"e{i}","pointer":"/payload/content","source_role":"user"},
                        "request_id":f"r{i}","truncated":False} for i,item in enumerate(detail_texts)],
            "m1":[],"m2":[]}
    result=await IntentRecognizer(Capture()).advance(sess,text,routing=routing,memory_context=memory)
    print("LIVE",scenario,"calls",calls,"response",result.reply,"goal",result.goal.objective if result.goal else None,flush=True)
    if scenario in ("insight","retry"):
        assert result.reply and len(result.reply)>30 and result.goal is None
        assert not any(role=="intent" for role,_ in calls)
        assert "intent_response_review" in {role for role,_ in calls}
    else:
        assert result.goal is not None and result.reply is None


async def test_real_memory_query_retains_original_dependency_when_retrying():
    import os
    if os.getenv("KAREN_TOKEN_AUDIT_LIVE")!="1":
        pytest.skip("opt-in synthetic DeepSeek evaluation")
    from dynamic_graph import ModelRequest
    from karen.context.contracts import QueryAnalysis
    from karen.context.prompts import QUERY, MEMORY_SYSTEM
    from karen.model.models import deepseek_client
    backend=deepseek_client(thinking=False)
    data={"text":"重试这个任务","timezone":"Asia/Shanghai","current_time_utc":"2026-12-30T14:00:00+00:00",
          "time_constraint":None,"project_id":None,"current_task_messages":[
              {"role":"user","content":"根据你对我的了解，提出一项我还未意识到的真实需求。"},
              {"role":"assistant","content":"任务执行失败，未成功生成答案。"}],
          "bound_delivery":{"objective":"根据历史交流提出个性化洞察","delivered_files":[],"execution_status":"FAILED"}}
    result=await backend.generate(ModelRequest(role="memory_query",system_instruction=MEMORY_SYSTEM,
        task_instruction=QUERY,input_data=data,output_schema=QueryAnalysis.model_json_schema(),timeout_seconds=30))
    analysis=QueryAnalysis.model_validate(result.payload)
    print("RETRY-RECALL",analysis,result.usage,flush=True)
    assert analysis.recall_needed and not analysis.requires_task_selection


async def test_real_conversation_detail_projection_measures_provider_tokens(tmp_path):
    import os
    if os.getenv("KAREN_TOKEN_AUDIT_LIVE")!="1":
        pytest.skip("opt-in synthetic DeepSeek evaluation")
    from dynamic_graph import ModelRequest
    from karen.intent.recognizer import ClarityAssessment
    from karen.intent import prompts
    from karen.model.models import deepseek_client
    svc=ContextMemory(root_dir=tmp_path,model=MemoryModel(),embeddings=LocalEmbeddings())
    await svc.start()
    try:
        items=[event("我希望自己推导新算法，遇到困难再逐层提示。"),
               event("我习惯用可验证的标准复查错误。"),
               event("",kind="goal_created").model_copy(update={"payload":{
                   "objective":"整理学习记录","inputs":{"topic":"自主学习"},
                   "context":{"response_instruction":"Synthetic rendering rule: use a neutral theme and distinguish internal state. "*35,
                              "execution_instruction":"Synthetic orchestration rule: use a validated graph for execution. "*35},
                   "input_schema":{"properties":{f"prior_field_{i}":{"description":f"Internal schema description for field {i}."} for i in range(40)}},
                   "output_schema":{"properties":{f"node_output_{i}":{"description":f"Output state description {i}."} for i in range(40)}}}})]
        for item in items:await svc.flush(svc.submit(item,raw_only=True))
        results=[await svc.search_details(DetailQuery(text="",request_id="task-1",view=view)) for view in ("raw","conversation")]
        backend=deepseek_client()
        usages=[]
        for view,recall in zip(("raw","conversation"),results):
            details=[h.context() for h in recall.hits]
            query_text="结合已记录的两条学习偏好，给出一项能够让我更独立解决问题的建议。"
            data={"messages":[{"role":"user","content":query_text}],"timezone":"Asia/Shanghai","user_context":{},
                  "clarification_items":[],"memory":{"m1":[],"m2":[],"details":details,
                  "coverage":{"complete":True,"requires_history":False,"query_kind":"detail"}}}
            req=ModelRequest(role="intent_clarity",system_instruction=prompts.CLARITY_SYSTEM_INSTRUCTION+prompts.MEMORY_CONTEXT_INSTRUCTION,
                task_instruction=prompts.CLARITY_TASK_INSTRUCTION+prompts.CONTEXT_ANSWER_ROUTE_INSTRUCTION,
                input_data=data,output_schema=ClarityAssessment.model_json_schema(),timeout_seconds=45)
            res=await backend.generate(req)
            verdict=ClarityAssessment.model_validate(res.payload)
            print("TOKEN-AB",view,"hits",len(details),res.usage,verdict.answer_from_context,verdict.reason,flush=True)
            assert verdict.answer_from_context and not verdict.questions
            usages.append(res.usage["input_tokens"])
        assert usages[1] < usages[0]*0.6
    finally:
        await svc.close()


async def test_real_memory_query_keeps_raw_diagnostics_for_requested_execution_internals():
    import os
    if os.getenv("KAREN_TOKEN_AUDIT_LIVE")!="1":
        pytest.skip("opt-in synthetic DeepSeek evaluation")
    from dynamic_graph import ModelRequest
    from karen.context.contracts import QueryAnalysis
    from karen.context.prompts import QUERY, MEMORY_SYSTEM
    from karen.model.models import deepseek_client
    data={"text":"前次星河任务失败时的执行图 schema、节点和状态字段、具体诊断是什么？我要检查原始执行记录。",
          "timezone":"Asia/Shanghai","current_time_utc":"2026-12-30T14:00:00+00:00","time_constraint":None,"project_id":None,
          "current_task_messages":[]}
    result=await deepseek_client(thinking=False).generate(ModelRequest(role="memory_query",system_instruction=MEMORY_SYSTEM,
        task_instruction=QUERY,input_data=data,output_schema=QueryAnalysis.model_json_schema(),timeout_seconds=30))
    analysis=QueryAnalysis.model_validate(result.payload)
    print("RAW-DIAG",analysis,result.usage,flush=True)
    assert analysis.recall_needed and analysis.detail_view=="raw"
