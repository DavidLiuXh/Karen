from karen.intent.prompts import DIRECT_RESPONSE_INSTRUCTION
from karen.model.prompts import FINAL_DELIVERY_PLANNING
from karen.prompt.prompts import SOURCE_PRESENTATION_INSTRUCTION
from karen.workflow.prompts import TIME_DISPLAY


def test_citation_style_used_by_direct_planned_and_workflow_prose():
    for prompt in (DIRECT_RESPONSE_INSTRUCTION, FINAL_DELIVERY_PLANNING, TIME_DISPLAY):
        assert prompt.count(SOURCE_PRESENTATION_INSTRUCTION) == 1
        assert "转载不等于原文已核实" in prompt
        assert "推断不能写成事实" in prompt
        assert "用户明确要求原话、出处细节" in prompt
        assert "结构化输出按契约保留字段" in prompt
