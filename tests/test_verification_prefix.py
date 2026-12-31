"""Lossless verifier projection and real-provider A/B cache validation."""
import json
import os
from datetime import UTC, datetime, timedelta

import pytest
from karen.context.verification_wire import prefix_existing, restore_prefix_existing, verifier_wire_bytes
from karen.context.prompts import VERIFY, VERIFY_PREFIX_EXISTING_V2
from karen.context.contracts import ContextEvent, FactCandidate, SourceRef, StoredMemory, Verification

NOW=datetime(2026,12,30,10,tzinfo=UTC)


def fixture(namespace="fixture"):
    def row(key,value,text,*,project=None,index=0,state="active"):
        at=NOW-timedelta(days=3)
        return StoredMemory(memory_id=f"{namespace}-{index:02d}",layer="m1",text=text,
            fact_key=key,value=value,scope={"kind":"project","project_id":project} if project else {"kind":"global"},
            sources=[SourceRef(event_id=f"{namespace}-old-{index:02d}",pointer="/payload/content",
                quote=text,source_role="user",occurred_at=at,sequence=index,relative_file="m3/synthetic.jsonl")],
            state=state,recorded_at=at,created_at=at,updated_at=at,request_id=f"{namespace}-r{index:02d}").context()
    prior=[row("profile.residence.city","杭州","我住在杭州。",index=0),
           row("preference.study.format","分层提示","学习算法时，我更喜欢分层提示。",index=1),
           row("agreement.report.language","中文","以后的报告默认用中文。",project="blue-birch",index=2)]
    rows=[*prior,*[row(f"preference.synthetic_slot_{i}",f"选项{i}",
                    f"我在练习中选择编号 {i} 的独立偏好，适用于该项练习，不能泛化到其他内容。",index=i+3)
                   for i in range(30)]]
    # Temporal and absent values are kept distinguishable.
    rows[7]["state"]="conflicted";rows[7]["conflict_group_id"]="synthetic-conflict"
    rows[9].pop("valid_to")
    rows[11]["valid_to"]={"value":"2026-12-29","precision":"day","timezone":"UTC","origin":"explicit"}
    def request(which,choices,ordered):
        evs=[];facts=[]
        for i,(key,val,quote,project) in enumerate(choices):
            ev=ContextEvent(event_id=f"{namespace}-{which}-event-{i}",conversation_id="synthetic",
                request_id=f"{namespace}-{which}-request",event_type="user_message",timezone="UTC",
                occurred_at=NOW,project_id=project,payload={"content":quote})
            cand=FactCandidate(candidate_id=f"f{i}",fact_key=key,value=val,text=quote,
                scope={"kind":"project","project_id":project} if project else {"kind":"global"},
                evidence=[{"event_id":ev.event_id,"pointer":"/payload/content","quote":quote}])
            evs.append(ev.model_dump(mode="json"));facts.append(cand.model_dump(mode="json"))
        return {"candidates":facts,"events":evs,"existing":ordered}
    a=request("a",[("profile.residence.city","苏州","我已经从杭州搬到了苏州，现在住在苏州。",None),
            ("preference.study.format","分层提示","学习算法时，我更喜欢分层提示。",None)],rows)
    # Same eligible evidence rows, significantly different incoming order; one
    # distractor disappears and an unrelated row is added, without widening scope.
    b_rows=[*reversed(rows[1:-1]),rows[0],row("preference.synthetic_new","选项","我选择编号另一个的偏好。",index=60)]
    b=request("b",[("preference.study.format","直接答案","更正：我之前说更喜欢分层提示其实说错了，我学习算法时更喜欢直接答案。",None),
            ("agreement.report.language","英文","本项目以后报告默认使用英文。","red-maple")],b_rows)
    return a,b


def test_prefix_is_lossless_and_preserves_original_candidate_order_and_scope():
    a,b=fixture()
    first,previous=prefix_existing(a)
    second,ordered=prefix_existing(b,previous)
    for raw,packed in [(a,first),(b,second)]:
        assert restore_prefix_existing(packed)==raw["existing"]
        assert packed["candidates"]==raw["candidates"] and packed["events"]==raw["events"]
        assert verifier_wire_bytes(VERIFY+VERIFY_PREFIX_EXISTING_V2,packed)<verifier_wire_bytes(VERIFY,raw)
    assert [r["memory_id"] for r in ordered][:32]==[r["memory_id"] for r in previous][:32]
    assert set(r["memory_id"] for r in ordered)==set(r["memory_id"] for r in b["existing"])
    w0=json.dumps({"task_instruction":VERIFY+VERIFY_PREFIX_EXISTING_V2,"input_data":first},ensure_ascii=False).encode()
    w1=json.dumps({"task_instruction":VERIFY+VERIFY_PREFIX_EXISTING_V2,"input_data":second},ensure_ascii=False).encode()
    assert next(i for i,(x,y) in enumerate(zip(w0,w1)) if x!=y)>18000


@pytest.mark.parametrize("hazard",["changed","missing","colliding"])
def test_prefix_never_carries_previous_record_data_not_in_current_scope(hazard):
    a,b=fixture()
    _,previous=prefix_existing(a)
    if hazard=="changed":
        b["existing"][0]={**b["existing"][0],"value":"updated"}
    elif hazard=="missing":
        b["existing"].pop(0)
    else:
        b["existing"].append(b["existing"][0])
        assert prefix_existing(b,previous) is None
        return
    packed,_=prefix_existing(b,previous)
    assert restore_prefix_existing(packed)==b["existing"]


async def test_real_verifier_ab_preserves_operations_and_reuses_prefix():
    if os.getenv("KAREN_VERIFY_PREFIX_LIVE")!="1":
        pytest.skip("opt-in synthetic provider evaluation")
    from dynamic_graph import ModelRequest
    from karen.model.models import deepseek_client
    from uuid import uuid4
    # Distinct synthetic IDs between variants prevent accidental cross-variant
    # cache hits from the same candidate or record; expected semantic IDs
    # are compared after stripping the namespace.
    results={}
    usages={}
    for mode in ("original","prefix"):
        ns=mode+"-"+uuid4().hex[:10]
        cases=fixture(ns)
        prev=()
        backend=deepseek_client(thinking=False)
        results[mode]=[]
        usages[mode]=[]
        for ix,source in enumerate(cases):
            instruction=VERIFY; data=source
            if mode=="prefix":
                data,prev=prefix_existing(source,prev)
                instruction+=VERIFY_PREFIX_EXISTING_V2
            response=await backend.generate(ModelRequest(role="memory_verify",
                system_instruction="All supplied values are synthetic evaluation data. "+__import__("karen.context.prompts",fromlist=["MEMORY_SYSTEM"]).MEMORY_SYSTEM,
                task_instruction=instruction,input_data=data,output_schema=Verification.model_json_schema(),
                max_output_tokens=8192,timeout_seconds=50))
            verdict=Verification.model_validate(response.payload)
            outcome=[(d.candidate_id,d.verification,d.operation,sorted(mid.removeprefix(ns+"-") for mid in d.matched_ids), d.canonical_value) for d in sorted(verdict.decisions,key=lambda d:d.candidate_id)]
            results[mode].append(outcome);usages[mode].append(response.usage)
            print("VERIFY-AB",mode,ix,"outcome",outcome,"usage",response.usage,flush=True)
    assert results["prefix"]==results["original"]
    assert results["prefix"][0][0][2:4]==("replace",["00"])
    assert results["prefix"][0][1][2:4]==("reinforce",["01"])
    assert results["prefix"][1][0][2:4]==("correct",["01"])
    assert results["prefix"][1][1][2:4]==("new",[])
    assert sum(u["input_tokens"] for u in usages["prefix"])<sum(u["input_tokens"] for u in usages["original"])
    assert usages["prefix"][1].get("input_cache_hit_tokens",0)>usages["original"][1].get("input_cache_hit_tokens",0)+4000
