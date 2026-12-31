"""DeepSeek clients with observable inference settings and the engine model contract."""

import asyncio
import json
import os
import re
from dataclasses import replace
from inspect import signature

from dynamic_graph.execution.privacy import REDACTED
from dynamic_graph.graph.schemas import SchemaError, compatible, pointer_schema, strict_loads, validate_value
from dynamic_graph.graph.spec import Binding
from dynamic_graph.models.adapters import LangChainModelClient
from dynamic_graph.models.client import ModelCallError, ModelResponse
from langchain_deepseek import ChatDeepSeek
from langchain_ollama import OllamaEmbeddings
from pydantic import TypeAdapter

from ..prompt.prompts import (ANSWER_PRESENTATION_INSTRUCTION, DELIVERY_SCOPE_INSTRUCTION,
                              RESPONSE_EVIDENCE_INSTRUCTION, RESPONSE_INSTRUCTION,
                              SOURCE_PRESENTATION_INSTRUCTION)
from ..tools.output_contracts import prefer_count_contracts
from .output_normalization import remove_nonsemantic_output_extras
from .local_workers import try_local_worker
from .state_names import separate_state_names
from .limitation_presentation import (presentation_wire, split_presentation, record_internal_limitations)
from .evidence_handoff import (SOURCE_GUIDANCE, OUTPUT_SOURCE_GUIDANCE, has_wire_reference,
                               pack_evidence_handoff, evidence_output_wire, restore_evidence_output)
from .planner_schemas import (
    SCHEMA_WIRE_INSTRUCTION,
    compact_planner_instruction,
    expand_planner_schemas,
    planner_wire_schema,
)
from .prompts import (
    FINAL_DELIVERY_PLANNING,
    LEGACY_LIMITATION_WIRE_INSTRUCTION,
    FOCUSED_DELIVERY_FIELDS,
    BROWSER_OPEN_PLANNING,
    LOCAL_EDIT_PLANNING,
    PDF_DOWNLOAD_PLANNING,
    PLANNER_BINDING_REPAIR,
    PLANNER_BINDING_REPAIR_SYSTEM,
    PLANNER_RESPONSE_WITHOUT_RECALL,
    RESEARCH_FOLLOWUP_PLANNING,
    LOOKUP_PLANNING,
    LOOKUP_WRITER_INSTRUCTION,
    LOOKUP_WRITER_MARKER,
    WEB_TOOL_SELECTION,
)

DEFAULT_OUTPUT_TOKEN_LIMIT = 32768

# Keep this alongside the graph response contract, where a low-reasoning planner
# is choosing the exact bindings. It applies to the shape of any data source,
# not particular tool names or user requests.
DATAFLOW_PREFLIGHT = """
State field names and node IDs occupy separate namespaces in the graph: choose distinct names.
Before emitting a graph, trace every binding through the declared producer, state
and receiver schemas. JSON pointers select values; they cannot convert types.
An array with only maxItems, or no minItems, permits zero items: /items/0 is NOT
safe. Even a requested count is not a producer guarantee. Bind /items as a whole
collection to a compatible batch tool or worker; process legitimate [] explicitly.
If the consumer expects an array (e.g. URLs, documents, records), have its upstream
producer emit that array directly and use the same item schema throughout the
output, state and binding. A string cannot bind to an array parameter. A literal
singleton array is valid only for a known exact value; never add minItems, dummy
items or guessed values to force an unknown source into a required slot.
Use a scalar pointer only when EVERY path segment is guaranteed by actual schemas.
If the goal requires reading/inspecting candidates before selecting a target, plan
that registered read/inspection step and bind its returned evidence into selection.
Search summaries cannot substitute for required content verification; an LLM worker
cannot independently fetch missing evidence. Keep known targets direct.
"""

class DeepSeekModelClient(LangChainModelClient):
    def __init__(
        self, *, model: str = "deepseek-flash", mode: str = "json_mode",
        thinking=True, reasoning_effort="low", cache_research_page_prefix=False,
    ):
        settings = (
            {"extra_body": {"thinking": {"type": "enabled"}}, "reasoning_effort": reasoning_effort}
            if thinking
            else {"temperature": 0, "extra_body": {"thinking": {"type": "disabled"}}}
        )
        chat = ChatDeepSeek(model=model, max_retries=0, **settings)
        adapter_options = {}
        if cache_research_page_prefix and "cache_research_page_prefix" in signature(
            LangChainModelClient.__init__
        ).parameters:
            adapter_options["cache_research_page_prefix"] = True
        super().__init__(
            chat_model=chat, model=model, mode=mode, allow_json_mode=mode == "json_mode",
            max_output_tokens=DEFAULT_OUTPUT_TOKEN_LIMIT, **adapter_options,
        )
        self.output_token_limit_source = "default"
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort if thinking else None

    def _render_user_content(self, request):
        # The engine adds attempt-specific error feedback to task_instruction,
        # not to the immutable, validated worker input. The upstream adapter's
        # page-list special case misses nested page envelopes and other large
        # inputs. Keep all data and fields, place the stable input first on
        # both initial and final retry calls, and leave all other roles intact.
        if (
            getattr(self, "_cache_research_page_prefix", False)
            and request.role == "worker"
            and isinstance(request.input_data, (dict, list))
            and (getattr(request, "node_can_retry", False) or getattr(request, "node_attempt", 1) > 1)
            and len(json.dumps(request.input_data, ensure_ascii=False, allow_nan=False).encode()) >= 8192
        ):
            return json.dumps({"input_data": request.input_data, "task_instruction": request.task_instruction},
                              ensure_ascii=False, allow_nan=False)
        return super()._render_user_content(request)

    async def generate(self, request):
        try:
            return await super().generate(request)
        except ModelCallError as error:
            raw = error.raw_response
            syntax = error.details.get("json_syntax", {})
            cause = error.__cause__
            extra_data = syntax.get("message") == "Extra data" or (
                isinstance(cause, json.JSONDecodeError) and cause.msg == "Extra data"
            )
            if (self.mode != "json_mode" or error.code != "MODEL_RESPONSE_INVALID"
                    or not extra_data or not isinstance(raw, str)):
                raise
            payload = _recover_json_object(raw)
            if payload is None:
                raise
            return ModelResponse(
                payload, error.usage, error.provider_request_id,
                {"model": self.model, "mode": self.mode, "json_recovery": "surplus_closing_delimiters"},
            )

    @property
    def metadata(self):
        return {
            **super().metadata,
            "output_token_limit_source": self.output_token_limit_source,
            "thinking": self.thinking,
            "memory_query_history_prefix_supported": (
                self.model == "deepseek-flash" and self.mode == "json_mode"
                and str(self._chat.api_base).rstrip("/") in {
                    "https://api.deepseek.com", "https://api.deepseek.com/v1",
                }
            ),
            "reasoning_effort": self.reasoning_effort,
            "effective_reasoning_effort": (
                "high" if self.reasoning_effort in {"medium", "xhigh"}
                else "low" if self.reasoning_effort == "minimal"
                else self.reasoning_effort
            ),
        }


def _recover_json_object(raw):
    raw = raw.lstrip()
    try:
        root, end = json.JSONDecoder().raw_decode(raw)
        suffix = raw[end:].translate(str.maketrans("", "", " \t\r\n"))
        if not isinstance(root, dict) or not suffix or set(suffix) - {"}", "]"}:
            return None
        payload = strict_loads(raw[:end])
        json.dumps(payload, allow_nan=False)
        return payload
    except ValueError:
        return None


def deepseek_client(
    *, model: str = "deepseek-flash", mode: str = "json_mode", thinking=True,
    reasoning_effort="low", cache_research_page_prefix=False,
) -> DeepSeekModelClient:
    return DeepSeekModelClient(
        model=model, mode=mode, thinking=thinking, reasoning_effort=reasoning_effort,
        cache_research_page_prefix=cache_research_page_prefix,
    )



WORKER_SCHEMA_RULE = (
    "Where the schema forbids extra fields, use only declared keys, including in nested "
    "objects; put useful qualifications in the closest declared field instead of adding keys."
)


LEGACY_LIMITATION_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"description": {"type": "string"}},
        "required": ["description"],
        "additionalProperties": False,
    },
}


class KarenWorkerModel:
    """Simplify legacy delivery at the model boundary, not in the execution graph."""

    def __init__(self, model, *, pack_final_evidence=False):
        self.model = model
        self.pack_final_evidence = pack_final_evidence

    @property
    def metadata(self):
        return getattr(self.model, "metadata", {})

    async def generate(self, request):
        if request.role != "worker":
            return await self.model.generate(request)
        local = try_local_worker(request)
        if local is not None:
            return local
        schema = request.output_schema
        props = schema.get("properties", {})
        standard_delivery = isinstance(props, dict) and set(props) == {
            "answer", "evidence", "limitations",
        }
        legacy = standard_delivery and props["limitations"] == LEGACY_LIMITATION_SCHEMA
        final_delivery = standard_delivery and getattr(request, "direct_delivery", False)
        guidance = f"{request.system_instruction}\n{WORKER_SCHEMA_RULE}"
        if final_delivery:
            guidance += f"\n{DELIVERY_SCOPE_INSTRUCTION}\n{SOURCE_PRESENTATION_INSTRUCTION}\n{FOCUSED_DELIVERY_FIELDS}"
        if final_delivery and LOOKUP_WRITER_MARKER in request.task_instruction:
            guidance += f"\n{LOOKUP_WRITER_INSTRUCTION}"
        if legacy:
            # Graph bindings, state, checkpoints, and typed results use the original shape.
            schema = {**schema, "properties": {
                **props, "limitations": {"type": "array", "items": {"type": "string"}},
            }}
        # Ask for lightweight display classification during the existing final
        # call. Only the wire is augmented; the graph still validates its exact
        # original result and stores every limitation.
        # Do not add an optional property to a strict-schema/function-call
        # backend whose provider may require every declared key.
        mode = (self.metadata or {}).get("mode")
        schema, presentation_instruction = presentation_wire(
            schema, final_delivery=final_delivery and mode in {None, "json_mode"},
        )
        guidance += presentation_instruction
        packed = None
        if (
            self.pack_final_evidence and final_delivery
            and getattr(request, "node_attempt", 1) == 1 and getattr(request, "node_can_retry", False)
        ):
            packed = pack_evidence_handoff(request.input_data)
        output_refs = False
        wire_overhead = 0
        if packed and mode in {None, "json_mode"}:
            candidate, output_refs = evidence_output_wire(schema, packed)
            if output_refs:
                wire_overhead = (len(json.dumps(candidate, ensure_ascii=False).encode())
                                 - len(json.dumps(schema, ensure_ascii=False).encode())
                                 + len(OUTPUT_SOURCE_GUIDANCE.encode("utf-8")))
                if packed.bytes_before - packed.bytes_after - wire_overhead < 512:
                    output_refs = False
                else:
                    schema = candidate
        response = await self.model.generate(replace(
            request, output_schema=schema,
            input_data=packed.data if packed else request.input_data,
            system_instruction=(f"{guidance}\n{SOURCE_GUIDANCE}"
                                + (f"\n{OUTPUT_SOURCE_GUIDANCE}" if output_refs else "")
                                if packed else guidance),
            task_instruction=(
                f"{request.task_instruction}\n{LEGACY_LIMITATION_WIRE_INSTRUCTION}"
                if legacy else request.task_instruction
            ),
        ))
        try:
            restored_payload, restored_count = restore_evidence_output(
                response.payload, packed, output_refs,
            )
            if packed and has_wire_reference(restored_payload):
                raise ValueError("Temporary reference outside allowed evidence source field")
        except ValueError as error:
            # The engine handles the retry using the original, unpacked input.
            raise ModelCallError(
                "MODEL_RESPONSE_INVALID", str(error), retryable=True, usage=response.usage,
                provider_request_id=response.provider_request_id,
            ) from error
        if restored_count:
            response = replace(response, payload=restored_payload)
        metadata = {}
        if restored_count:
            metadata["evidence_source_refs_restored"] = restored_count
        if output_refs:
            metadata["evidence_handoff_wire_overhead_bytes"] = wire_overhead
        if packed:
            metadata.update(evidence_handoff="shared_source_metadata",
                            evidence_handoff_bytes_before=packed.bytes_before,
                            evidence_handoff_bytes_after=packed.bytes_after)
            observer = getattr(self.model, "observer", None)
            if observer is not None:
                observer.emit("worker.evidence_handoff", data={
                    "bytes_before": packed.bytes_before,
                    "bytes_after": packed.bytes_after,
                    "output_wire_overhead_bytes": wire_overhead if output_refs else 0,
                    "source_refs_restored": restored_count,
                })
        payload, internal_indices = split_presentation(
            response.payload, enabled=bool(presentation_instruction),
        )
        limits = payload.get("limitations") if legacy and isinstance(payload, dict) else None
        if legacy:
            # A uniform legacy response is left to the existing engine validator; mixed
            # arrays and non-strings are not normalized. Record the wire shape separately.
            metadata["limitations_wire"] = "strings_requested"
            if isinstance(limits, list) and limits:
                if all(isinstance(item, str) for item in limits):
                    payload = {**payload, "limitations": [{"description": item} for item in limits]}
                    metadata["limitations_wire"] = "strings_adapted_to_legacy"
                elif all(isinstance(item, dict) for item in limits):
                    metadata["limitations_wire"] = "legacy_objects_returned"
        payload, extras = remove_nonsemantic_output_extras(payload, request.output_schema)
        if extras:
            metadata["nonsemantic_output_extras_removed"] = extras
            observer = getattr(self.model, "observer", None)
            if observer is not None:
                observer.emit("worker.output_metadata_normalized", data={"fields": extras})
        if presentation_instruction:
            record_internal_limitations(payload, internal_indices)
        if metadata or payload is not response.payload:
            return replace(response, payload=payload,
                           response_metadata={**response.response_metadata, **metadata})
        return response


class KarenPlannerModel:
    """Project the planner request while retaining the full goal in run records."""

    def __init__(self, model, *, lookup_model=None):
        self.model = model
        self.lookup_model = lookup_model
        provider = os.environ.get("KAREN_WEB_SEARCH_PROVIDER", "").strip().lower()
        preferred, alternate = (
            ("tavily.search", "deepseek.search") if provider == "tavily"
            else ("deepseek.search", "tavily.search")
        )
        self.web_tool_selection = WEB_TOOL_SELECTION.format(preferred=preferred, alternate=alternate)

    @property
    def metadata(self):
        return getattr(self.model, "metadata", {})

    async def generate(self, request):
        goal = request.input_data["goal"]
        context = {
            key: value for key, value in goal.get("context", {}).items()
            if key != "input_routing" and value not in (None, [], {})
        }
        memory = context.get("memory")
        if isinstance(memory, dict):
            memory = context["memory"] = {
                key: value for key, value in memory.items()
                if key != "snapshot_revision" and value not in (None, [], {})
            }
        history = memory.get("history") if isinstance(memory, dict) else None
        empty_recall = (
            isinstance(memory, dict)
            and memory.get("status") == "empty"
            and memory.keys() <= {"status", "history", "coverage"}
            and isinstance(history, dict)
            and history.get("status") == "none"
            and history.get("complete") is True
            and not history.get("messages")
        )
        # An exact user quote already in inputs needs no second copy in the dialogue.
        # Retain all turns when anything refers to their positions in the ledger.
        inputs = goal.get("inputs", {})
        conversation = context.get("conversation")
        if (
            (not memory or empty_recall)
            and not context.get("clarification_items")
            and (conversation is None or isinstance(conversation, list) and len(conversation) <= 1)
            and context.get("response_instruction") == RESPONSE_INSTRUCTION
        ):
            context["response_instruction"] = PLANNER_RESPONSE_WITHOUT_RECALL
        elif (context.get("response_instruction") == RESPONSE_INSTRUCTION
              and ANSWER_PRESENTATION_INSTRUCTION in FINAL_DELIVERY_PLANNING
              and RESPONSE_INSTRUCTION == ANSWER_PRESENTATION_INSTRUCTION + RESPONSE_EVIDENCE_INSTRUCTION):
            # FINAL_DELIVERY_PLANNING already includes the entire identical
            # presentation block verbatim. It is in the planner system message,
            # so repeating it in the goal data adds no requirement. Preserve
            # every evidence rule and never project custom/older instructions.
            context["response_instruction"] = (
                "通用正文要求已完整包含在系统的最终交付规划规则中；以下是补充的证据规则。"
                + RESPONSE_EVIDENCE_INSTRUCTION
            )
        if isinstance(conversation, list) and len(conversation) == 1:
            message = conversation[0]
            if (isinstance(message, dict) and message.get("role") == "user"
                    and isinstance(message.get("content"), str)
                    and message["content"] in inputs.values()
                    and not context.get("clarification_items")):
                context.pop("conversation")
        data = {**request.input_data, "goal": {**goal, "context": context}}
        if "examples" in data:
            # The engine has already selected examples by authorized capability.
            # Keep their goals and graph responses, omitting selection metadata.
            data["examples"] = [
                {key: value for key, value in example.items()
                 if key not in {"case_name", "capability_keys"}}
                for example in data["examples"]
            ]
        if "allowed_capabilities" in data:
            data["allowed_capabilities"] = [
                {key: value for key, value in capability.items() if value is not None}
                for capability in data["allowed_capabilities"]
            ]
        # The adapter serializes input keys in insertion order. Keep the stable
        # catalog and execution rules ahead of the goal, wall clock and repairs.
        stable = {
            "allowed_capabilities", "builtin_reducers", "execution_constraints",
            "dsl_rules_version", "examples",
        }
        ordered_data = {
            **{key: value for key, value in data.items() if key in stable},
            **{key: value for key, value in data.items() if key not in stable},
        }
        catalog = data.get("allowed_capabilities")
        tools = {entry.get("name") for entry in catalog or () if entry.get("kind") == "tool"}
        if context.get("delivery_scope") == "lookup":
            followup = LOOKUP_PLANNING
        else:
            followup = (
                RESEARCH_FOLLOWUP_PLANNING
                if catalog is None or {"deepseek.search_followup", "deepseek.fetch_search_results"} <= tools
                else ""
            )
        backend_request = replace(
            request,
            system_instruction=(request.system_instruction + self.web_tool_selection + followup + FINAL_DELIVERY_PLANNING
                                + LOCAL_EDIT_PLANNING + DATAFLOW_PREFLIGHT
                                + (PDF_DOWNLOAD_PLANNING if "file.download_public_pdfs" in tools else "")
                                + (BROWSER_OPEN_PLANNING if "browser.open_urls" in tools else "")),
            input_data=prefer_count_contracts(ordered_data, extra_tools={"web.read_page"}),
        )
        scope = _binding_repair_scope(data.get("repair"))
        if scope is None:
            wire = planner_wire_schema(request.output_schema)
            if wire is not request.output_schema:
                backend_request = replace(
                    backend_request, output_schema=wire,
                    system_instruction=compact_planner_instruction(backend_request.system_instruction),
                    task_instruction=(
                        compact_planner_instruction(request.task_instruction) + SCHEMA_WIRE_INSTRUCTION
                    ),
                )
            backend = (
                self.lookup_model if self.lookup_model is not None
                and context.get("delivery_scope") == "lookup" and not data.get("repair")
                else self.model
            )
            response = await backend.generate(backend_request)
        else:
            previous, index = scope
            graph = previous["graph"]
            bindings_schema = TypeAdapter(dict[str, Binding]).json_schema()
            definitions = bindings_schema.pop("$defs", {})
            # The repair can only change one binding map. Other nodes contribute
            # source contracts and topology, not their full worker prompts.
            source_fields = {"id", "kind", "depends_on", "writes", "output_schema", "capability"}
            repair_graph = {**graph, "nodes": [
                node if position == index or not isinstance(node, dict)
                else {key: value for key, value in node.items() if key in source_fields}
                for position, node in enumerate(graph["nodes"])
            ]}
            repair_data = {
                key: value for key, value in data.items()
                if key not in {"examples", "allowed_capabilities", "repair"}
            }
            response = await self.model.generate(replace(
                backend_request,
                system_instruction=PLANNER_BINDING_REPAIR_SYSTEM,
                task_instruction=PLANNER_BINDING_REPAIR,
                input_data={
                    **repair_data, "repair_node_index": index,
                    "repair": {
                        **data["repair"], "previous_response": {**previous, "graph": repair_graph},
                    },
                },
                output_schema={
                    "type": "object",
                    "properties": {"input_bindings": bindings_schema},
                    "$defs": definitions,
                    "required": ["input_bindings"],
                    "additionalProperties": False,
                },
            ))
            patch = response.payload
            if (not isinstance(patch, dict) or set(patch) != {"input_bindings"}
                    or not isinstance(patch["input_bindings"], dict)):
                raise ModelCallError(
                    "MODEL_RESPONSE_INVALID", "Planner returned an invalid binding repair",
                    retryable=True, usage=response.usage, provider_request_id=response.provider_request_id,
                )
            nodes = list(graph["nodes"])
            nodes[index] = {**nodes[index], "input_bindings": patch["input_bindings"]}
            response = replace(
                response, payload={**previous, "graph": {**graph, "nodes": nodes}},
                response_metadata={**response.response_metadata, "repair_scope": "node_input_bindings"},
            )
        payload = response.payload
        graph = payload.get("graph") if isinstance(payload, dict) else None
        if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
            return response

        try:
            graph = expand_planner_schemas(graph)
        except ValueError as error:
            raise ModelCallError(
                "MODEL_RESPONSE_INVALID", str(error), retryable=True,
                usage=response.usage, provider_request_id=response.provider_request_id,
                raw_response=json.dumps(payload, ensure_ascii=False),
            ) from error

        graph, renamed = separate_state_names(graph)
        if renamed:
            response = replace(response, response_metadata={**response.response_metadata,
                "state_symbol_normalizations": renamed})

        # The catalog owns capability contracts. The engine still validates
        # authorization, bindings, writes, and the rest of the candidate graph.
        contracts = {
            (entry.get("kind"), entry.get("name"), entry.get("version")): entry
            for entry in data.get("allowed_capabilities", [])
            if "input_schema" in entry and "output_schema" in entry
        }
        nodes = []
        registered = set()
        for index, node in enumerate(graph["nodes"]):
            ref = node.get("capability") if isinstance(node, dict) else None
            if isinstance(ref, dict) and node.get("kind") in ("tool", "check"):
                name, version = ref.get("name"), ref.get("version")
                if isinstance(name, str) and isinstance(version, str):
                    contract = contracts.get((node["kind"], name, version))
                    if contract is not None:
                        registered.add(index)
                        node = {**node, "input_schema": contract["input_schema"],
                                "output_schema": contract["output_schema"]}
            nodes.append(node)
        fields = _repair_data_contracts(graph, nodes, registered)
        repaired = {**graph, "nodes": nodes}
        if fields is not None:
            repaired["state_fields"] = fields
            if isinstance(fields, dict):
                _inherit_bound_llm_object_schemas(nodes, fields)
        if context.get("delivery_scope") == "lookup":
            _mark_lookup_answer_writer(repaired)
        if _discarded_repair_input(data.get("repair"), repaired):
            raise ModelCallError(
                "MODEL_RESPONSE_INVALID", "Repair discarded a bound input by replacing it with an empty literal; preserve the source and correct its receiving schema.",
                retryable=True, usage=response.usage, provider_request_id=response.provider_request_id,
            )
        return replace(response, payload={**payload, "graph": repaired})


def _binding_repair_scope(repair):
    if not repair or repair.get("attempt") != 2 or not repair.get("remaining_rounds"):
        return None
    previous = repair.get("previous_response")
    errors = repair.get("validation_errors")
    if not isinstance(previous, dict) or previous.get("outcome") != "graph" or not errors:
        return None
    graph = previous.get("graph")
    if not isinstance(graph, dict) or REDACTED in json.dumps(graph):
        return None
    nodes = graph.get("nodes")
    if not isinstance(nodes, list):
        return None
    indices = set()
    for error in errors:
        code = error.get("code")
        path = error.get("path", "")
        if code == "MISSING_INPUT_BINDING":
            match = re.fullmatch(r"/nodes/([0-9]+)", path)
        elif code in {"INVALID_BINDING", "TYPE_COMPATIBILITY_UNPROVEN"}:
            match = re.fullmatch(r"/nodes/([0-9]+)/input_bindings(?:/.*)?", path)
        else:
            return None
        if match is None:
            return None
        indices.add(int(match[1]))
    if len(indices) == 1:
        index = indices.pop()
        if index < len(nodes) and isinstance(nodes[index], dict):
            return previous, index
    return None


def _mark_lookup_answer_writer(graph):
    """Mark the actual answer producer, not intermediate extraction workers."""
    outputs = graph.get("outputs")
    answer = outputs.get("answer") if isinstance(outputs, dict) else None
    if not isinstance(answer, dict) or answer.get("source") != "state":
        return
    for node in graph.get("nodes", []):
        if not isinstance(node, dict) or node.get("kind") != "llm":
            continue
        instruction = node.get("instruction")
        if not isinstance(instruction, str) or LOOKUP_WRITER_MARKER in instruction:
            continue
        writes = node.get("writes", [])
        if isinstance(writes, list) and any(
            isinstance(write, dict) and write.get("field") == answer.get("field")
            for write in writes
        ):
            node["instruction"] = f"{instruction}\n{LOOKUP_WRITER_MARKER}\n{LOOKUP_WRITER_INSTRUCTION}"


def _inherit_bound_llm_object_schemas(nodes, fields):
    """Resolve an empty LLM input object placeholder from its explicit state binding.

    Only a closed object with no declared properties/requirements is eligible.
    Inherit the entire exact source contract, not an unconstrained object; do
    not change state, bindings, tool contracts or any explicit nonempty schema.
    The engine still verifies all references, topology and type contracts.
    """
    for index, node in enumerate(nodes):
        if not isinstance(node, dict) or node.get("kind") != "llm":
            continue
        schema = node.get("input_schema")
        if not isinstance(schema, dict) or not isinstance(schema.get("properties"), dict):
            continue
        props = dict(schema["properties"])
        bindings = node.get("input_bindings")
        if not isinstance(bindings, dict):
            continue
        for name, binding in bindings.items():
            target = props.get(name)
            if (not isinstance(target, dict) or target.get("type") != "object"
                    or target.get("additionalProperties") is not False
                    or target.get("properties", {}) != {} or target.get("required", []) != []
                    or target.keys() - {"type", "properties", "required", "additionalProperties"}
                    or not isinstance(binding, dict) or binding.get("source") != "state"
                    or not isinstance(binding.get("field"), str)):
                continue
            field = fields.get(binding.get("field"))
            if not isinstance(field, dict) or not isinstance(binding.get("pointer"), str):
                continue
            try:
                source = pointer_schema(field["value_schema"], binding["pointer"])
            except (SchemaError, ValueError, KeyError, TypeError):
                continue
            if (isinstance(source, dict) and source.get("type") == "object"
                    and source.get("additionalProperties") is False
                    and isinstance(source.get("properties"), dict) and source["properties"]):
                props[name] = source
        if props != schema["properties"]:
            nodes[index] = {**node, "input_schema": {**schema, "properties": props}}


def _discarded_repair_input(repair, graph):
    """A type repair must not silently satisfy a receiver using an empty placeholder."""
    if not isinstance(repair, dict):
        return False
    previous = repair.get("previous_response")
    if not isinstance(previous, dict) or not isinstance(previous.get("graph"), dict):
        return False
    old_nodes = previous["graph"].get("nodes", [])
    errors = repair.get("validation_errors", [])
    if not isinstance(old_nodes, list) or not isinstance(errors, list):
        return False
    new_nodes = {n["id"]: n for n in graph.get("nodes", [])
                 if isinstance(n, dict) and isinstance(n.get("id"), str)}
    for error in errors:
        if not isinstance(error, dict) or error.get("code") != "TYPE_COMPATIBILITY_UNPROVEN":
            continue
        match = re.fullmatch(r"/nodes/([0-9]+)/input_bindings/([^/]+)", error.get("path", ""))
        if not match or int(match[1]) >= len(old_nodes):
            continue
        node = old_nodes[int(match[1])]
        if not isinstance(node, dict) or not isinstance(node.get("id"), str):
            continue
        name = match[2].replace("~1", "/").replace("~0", "~")
        old_bindings = node.get("input_bindings")
        new_bindings = new_nodes.get(node.get("id"), {}).get("input_bindings")
        if not isinstance(old_bindings, dict) or not isinstance(new_bindings, dict):
            continue
        old, new = old_bindings.get(name), new_bindings.get(name)
        if (isinstance(old, dict) and old.get("source") in {"state", "input"}
                and isinstance(new, dict) and "literal" in new
                and new["literal"] in ({}, [], "", None)):
            return True
    return False


def _close_objects(schema):
    if not isinstance(schema, dict):
        return schema
    closed = dict(schema)
    kind = schema.get("type")
    if kind == "object" or isinstance(kind, list) and "object" in kind:
        closed.setdefault("additionalProperties", False)
    for key in ("properties", "$defs"):
        if isinstance(schema.get(key), dict):
            closed[key] = {name: _close_objects(value) for name, value in schema[key].items()}
    for key in ("items", "additionalProperties"):
        if isinstance(schema.get(key), dict):
            closed[key] = _close_objects(schema[key])
    return closed


def _repair_data_contracts(graph, nodes, registered):
    writers = {}
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        if node.get("kind") == "llm":
            nodes[index] = {**node, **{
                key: _close_objects(node[key]) for key in ("input_schema", "output_schema") if key in node
            }}
        writes = node.get("writes")
        for write in writes if isinstance(writes, list) else ():
            if isinstance(write, dict) and isinstance(write.get("field"), str):
                writers.setdefault(write["field"], []).append((index, write.get("output_pointer")))
    fields = graph.get("state_fields")
    if not isinstance(fields, dict):
        return fields
    repaired = dict(fields)
    for name, field in fields.items():
        if not isinstance(field, dict):
            continue
        field = repaired[name] = {**field, **{
            key: _close_objects(field[key]) for key in ("value_schema", "update_schema") if key in field
        }}
        reducer, initial = field.get("reducer"), field.get("initial")
        sources = writers.get(name, ())
        if (not isinstance(reducer, dict) or reducer.get("name") != "builtin.replace"
                or reducer.get("version") != "1.0.0" or len(sources) != 1
                or not isinstance(initial, dict) or "literal" not in initial):
            continue
        index, pointer = sources[0]
        writer = nodes[index]
        if index not in registered and writer.get("kind") != "llm":
            continue
        if not isinstance(pointer, str) or "output_schema" not in writer:
            continue
        whole_registered_output = index in registered and pointer == ""
        try:
            # The writer already enforces this schema. In particular, carry a
            # declared bound through state without changing any binding or
            # asking the model to rewrite the graph. A missing field, an
            # incompatible declared state contract, or initial value all defer
            # to the regular engine validator and repair path.
            source = (
                writer["output_schema"] if pointer == ""
                else pointer_schema(writer["output_schema"], pointer)
            )
            if not (
                compatible(source, field["value_schema"])
                and (whole_registered_output or compatible(source, field["update_schema"]))
            ):
                continue
            validate_value(source, initial["literal"])
        except (SchemaError, ValueError, KeyError, TypeError):
            continue
        # Preserve the existing whole-tool passthrough normalization. New
        # inheritance applies only when both declared state contracts accept
        # the source and it proves an otherwise unproven downstream binding.
        if not whole_registered_output and not _resolves_state_binding(
            nodes, name, field["value_schema"], source
        ):
            continue
        field["value_schema"] = field["update_schema"] = source
    return repaired


def _resolves_state_binding(nodes, field_name, previous, producer):
    for reader in nodes:
        if not isinstance(reader, dict) or not isinstance(reader.get("input_bindings"), dict):
            continue
        for name, binding in reader["input_bindings"].items():
            if (
                not isinstance(binding, dict) or binding.get("source") != "state"
                or binding.get("field") != field_name
            ):
                continue
            try:
                token = name.replace("~", "~0").replace("/", "~1")
                target = pointer_schema(reader["input_schema"], f"/{token}")
                narrowed = pointer_schema(producer, binding["pointer"])
                broad = pointer_schema(previous, binding["pointer"])
                if compatible(narrowed, target) and not compatible(broad, target):
                    return True
            except (SchemaError, ValueError, KeyError, TypeError):
                continue
    return False


async def configure_execution_output_limits(planner, worker) -> int:
    """Read the CLI backend's model catalog once for both execution clients."""
    if not isinstance(worker, DeepSeekModelClient):
        return DEFAULT_OUTPUT_TOKEN_LIMIT
    try:
        async with asyncio.timeout(5):
            catalog = await worker._chat.root_async_client.models.list()
    except Exception:
        # Provider exceptions may include credentials or request data. Keep the
        # existing budget if model metadata cannot be retrieved at startup.
        return DEFAULT_OUTPUT_TOKEN_LIMIT

    limits = {entry.id: (entry.model_extra or {}).get("max_output_tokens")
              for entry in catalog.data}
    for client in (planner, worker):
        limit = limits.get(client.model)
        if type(limit) is int and limit > 0:
            client.max_output_tokens = limit
            client.output_token_limit_source = "provider"
    # Each adapter clamps this shared engine request to its own model limit.
    return max(planner.max_output_tokens, worker.max_output_tokens)


def memory_embeddings() -> OllamaEmbeddings:
    """Installed BGE-M3 supports Chinese/English through the Embeddings contract."""
    return OllamaEmbeddings(model="bge-m3:latest")
