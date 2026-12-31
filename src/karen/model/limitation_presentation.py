"""Run-scoped presentation decisions, separate from the validated business result.

Only a final delivery model (or an independently reviewed local report) may
select ancillary limitations. The original output contract and every recorded
limitation remain intact. An unknown or mismatched decision is never applied.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import json
import os

from dynamic_graph.contracts import default_output_schema


WIRE_FIELD = "internal_limitation_indices"
RECORDING_FIELD = "limitation_presentation"
_VERSION = 1
_MAX_INTENT_BYTES = 4096
# The published graph engine may still default to legacy description objects.
# The wire adapter normalizes them to flat strings before presentation.
_STANDARD = {**default_output_schema()["properties"],
             "limitations": {"type": "array", "items": {"type": "string"}}}
_LEGACY_ITEMS = {
    "type": "object", "properties": {"description": {"type": "string"}},
    "required": ["description"], "additionalProperties": False,
}


@dataclass
class _Scope:
    intent: str
    decision: dict | None = None


_ACTIVE = ContextVar("karen_limitation_presentation", default=None)


def _standard_properties(properties):
    if not isinstance(properties, dict) or set(properties) != set(_STANDARD):
        return False
    if any(properties[k] != _STANDARD[k] for k in ("answer", "evidence")):
        return False
    return properties["limitations"] in (
        _STANDARD["limitations"], {"type": "array", "items": _LEGACY_ITEMS},
    )


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@contextmanager
def limitation_presentation_scope(goal):
    scope = None
    if goal is not None and os.getenv("KAREN_LIMITATION_PRESENTATION", "selective").lower() == "selective":
        try:
            properties = goal.output_schema.document()["properties"]
            if _standard_properties(properties) and goal.context.get("full_limitation_delivery") is not True:
                intent = json.dumps({
                    "objective": goal.objective,
                    "success_criteria": [criterion.description for criterion in goal.success_criteria],
                    "constraints": goal.context.get("constraints", []),
                }, ensure_ascii=False, separators=(",", ":"))
                # Do not decide against a truncated description of the user's goal.
                if len(intent.encode()) <= _MAX_INTENT_BYTES:
                    scope = _Scope(intent)
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
    token = _ACTIVE.set(scope)
    try:
        yield scope
    finally:
        _ACTIVE.reset(token)


def presentation_wire(schema, *, final_delivery):
    """Optional wire-only index list; never add a field to the graph contract."""
    scope = _ACTIVE.get()
    if scope is None or not final_delivery:
        return schema, ""
    scope.decision = None
    props = schema.get("properties")
    if not _standard_properties(props) or WIRE_FIELD in props:
        return schema, ""
    wire = {**schema, "properties": {
        **props, WIRE_FIELD: {"type": "array", "items": {"type": "integer", "minimum": 0}},
    }}
    # Indices rather than copied strings keep the protocol small and lossless.
    instruction = f"""
用户交付目标（仅用于判断展示范围）：{scope.intent}
最高优先级：先判断用户是否明确要求列出完整限制、核验缺口、过程或审计信息。若有此要求，或者无法确定，{WIRE_FIELD} 必须为 []，即使某条内容通常属于内部信息或已在正文表达，也不允许选择隐藏。明确要求优先于下文所有精简规则。
完整保留有证据支持的 limitations 原文；不要为了分类改写、删去或合并其中的事实。
仅当上述完整展示要求不存在时，从 0 开始选择不影响用户所问结论、交付完整性、可信度、可用性、行动或安全的内部辅助信息下标，以及正文已充分交代且没有新增事实的重复项，写入 {WIRE_FIELD}。
缺少必要证据、来源冲突、结果不完整、未完成或未确认的实际交付、显著适用条件等实质限制必须保留；正文中在涉及结论的位置自然说明关键不确定性。无法确定是否有影响时不选择，没有可隐藏条目则返回 []。
这是展示选择，不是新的执行要求；不得补造限制或改变答复、核验与授权。仅当用户没有要求时避免例行免责声明、检索日志或无关自我评价。
"""
    return wire, instruction


def split_presentation(payload, *, enabled):
    if not enabled or not isinstance(payload, dict):
        return payload, None
    if WIRE_FIELD not in payload:
        return payload, None
    # Discard only the known wire-only field. Other schema violations still
    # reach the original engine validator. Invalid indices simply show all text.
    return {k: v for k, v in payload.items() if k != WIRE_FIELD}, payload[WIRE_FIELD]


def _valid_indices(output, indices):
    if not isinstance(output, dict) or set(output) != set(_STANDARD):
        return False
    limitations = output.get("limitations")
    if not isinstance(output.get("answer"), str) or not output["answer"].strip():
        return False
    if not isinstance(limitations, list) or not (
        all(isinstance(item, str) for item in limitations)
        or all(isinstance(item, dict) and set(item) == {"description"}
               and isinstance(item["description"], str) for item in limitations)
    ):
        return False
    return (isinstance(indices, list) and bool(indices)
            and all(type(i) is int and 0 <= i < len(limitations) for i in indices)
            and len(set(indices)) == len(indices))


def record_internal_limitations(output, indices):
    scope = _ACTIVE.get()
    if scope is None:
        return
    scope.decision = None
    if _valid_indices(output, indices):
        try:
            scope.decision = {"version": _VERSION, "digest": _digest(output),
                              "internal_indices": sorted(indices)}
        except (ValueError, TypeError):
            pass


def _is_complete(result):
    return result.execution_status == "COMPLETED" and result.output_complete is True


def finalize_presentation(result, scope):
    if scope is None or scope.decision is None or not _is_complete(result):
        return result
    decision = scope.decision
    try:
        if decision["digest"] != _digest(result.outputs):
            return result
    except (TypeError, ValueError):
        return result
    # Keep engine recording paths/status, artifact and output contracts unchanged.
    # The formatted delivery and this metadata are captured by Karen separately.
    return result.model_copy(update={"recording": {
        **result.recording, RECORDING_FIELD: decision,
    }})


def hidden_limitation_indices(result):
    if os.getenv("KAREN_LIMITATION_PRESENTATION", "selective").lower() != "selective" or not _is_complete(result):
        return set()
    decision = result.recording.get(RECORDING_FIELD)
    if not isinstance(decision, dict) or set(decision) != {"version", "digest", "internal_indices"}:
        return set()
    indices = decision["internal_indices"]
    if type(decision["version"]) is not int or decision["version"] != _VERSION or not _valid_indices(result.outputs, indices):
        return set()
    try:
        return set(indices) if decision["digest"] == _digest(result.outputs) else set()
    except (TypeError, ValueError):
        return set()
