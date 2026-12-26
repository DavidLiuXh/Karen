"""Answer-first presentation retains the underlying research output."""
import pytest
from dynamic_graph import FakeModelClient, GoalSpec, ModelRequest, RunResult

from karen.model.models import KarenWorkerModel
from karen.model.response import format_result

URL = "https://example.org/paper"
OTHER = "https://example.org/benchmark"
EVIDENCE = [
    {"source": URL, "text": "Long account of source methodology."},
    {"source": OTHER, "text": "Detailed excerpt from the benchmark."},
    {"source": URL, "text": "Another long passage from the same paper."},
]


def result(answer, *, status="COMPLETED", complete=True):
    return RunResult(
        run_id="research", execution_status=status, output_complete=complete,
        outputs={"answer": answer, "evidence": EVIDENCE, "limitations": [{"description": "尚无同预算的实测。"}]},
    )


def test_complete_numbered_answer_uses_a_short_resolvable_reference_index():
    r = result("混合模型减少缓存[1][2]。其检索质量随任务变化[3]。")
    before = r.model_dump_json()
    rendered = format_result(r)
    assert rendered.startswith(r.outputs["answer"])
    assert "Long account" not in rendered and "Detailed excerpt" not in rendered
    assert rendered.count(URL) == 1 and rendered.count(OTHER) == 1
    assert f"[1][3] {URL}" in rendered and f"[2] {OTHER}" in rendered
    assert "尚无同预算的实测。" in rendered
    assert before == r.model_dump_json()


@pytest.mark.parametrize("answer,status,complete", [
    ("说明只有[1][2]。", "COMPLETED", True),
    ("超出范围[1][2][3][4]。", "COMPLETED", True),
    ("两个引用[1][2]，示例是 `[3]`。", "COMPLETED", True),
    ("两个引用[1][2]。\n\n```text\n[3]\n```", "COMPLETED", True),
    ("两个引用[1][2]，[3](https://example.org/elsewhere) 在别处。", "COMPLETED", True),
    ("临时结论[1][2][3]。", "FAILED", False),
    ("暂时完成[1][2][3]。", "COMPLETED", False),
    ("", "COMPLETED", True),
])
def test_incomplete_or_nonstandard_citations_keep_the_rich_fallback(answer, status, complete):
    assert "Long account of source methodology." in format_result(result(answer, status=status,
                                                                             complete=complete))


@pytest.mark.parametrize("direct_delivery", [False, True])
async def test_generated_and_reused_final_writers_receive_the_presentation_policy(direct_delivery):
    schema = GoalSpec(objective="Research request").output_schema.document()
    request = ModelRequest("worker", "system", "Use the supplied evidence.", {}, schema,
                           direct_delivery=direct_delivery)
    output = result("Answer").outputs
    backend = FakeModelClient([output])
    response = await KarenWorkerModel(backend).generate(request)
    assert response.payload == output
    assert len(backend.requests) == 1
    sent = backend.requests[0]
    assert sent.task_instruction == request.task_instruction
    assert sent.input_data == request.input_data and sent.output_schema == schema
    assert ("查证过程不是正文" in sent.system_instruction) is direct_delivery
