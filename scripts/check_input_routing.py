"""Opt-in semantic checks with synthetic inputs only, never a user's memory or trace files."""

import argparse
import asyncio
import json
from pathlib import Path

from karen.intent import IntentRecognizer, IntentSession
from karen.intent.recognizer import ClarificationItem, Message
from karen.model.models import deepseek_client


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "basic", "ownership"), default="all")
    suite = parser.parse_args().suite
    fixtures = Path(__file__).resolve().parents[1] / "tests/fixtures"
    cases = []
    if suite in {"all", "basic"}:
        cases.extend(json.loads((fixtures / "input_routing_cases.json").read_text()))
    if suite in {"all", "ownership"}:
        cases.extend(json.loads((fixtures / "task_ownership_cases.json").read_text()))
    intent = IntentRecognizer(deepseek_client())
    semaphore = asyncio.Semaphore(3)
    session = IntentSession(timezone="Asia/Shanghai")
    pending = session.model_copy(
        update={
            "messages": (
                Message(role="user", content="帮我写邮件"),
                Message(role="assistant", content="给谁写？"),
            ),
            "clarification_items": (
                ClarificationItem(question_id="q1", text="给谁写？", asked_after=1),
            ),
        }
    )

    async def check(case):
        async with semaphore:
            try:
                focused = "history" in case
                if focused:
                    history = []
                    for i, (question, answer) in enumerate(case["history"]):
                        padding = "概述与背景资料。\n" * 180 if case.get("padded_index") == i else ""
                        history.extend((Message(role="user", content=question),
                                        Message(role="assistant", content=padding + answer + padding)))
                    current = session.model_copy(update={"messages": tuple(history), "reply": history[-1].content})
                else:
                    current = pending if case["pending"] else session
                route = await intent.classify(current, case["text"])
                if focused:
                    passed = (
                        route.handling == case["handling"] and route.task_relation == case["relation"]
                        and route.conversation_answer is case["direct"]
                        and getattr(route, "task_answer_index", None) == case["anchor"]
                    )
                else:
                    passed = (
                        route.handling == case["handling"]
                        and route.task_relation == case["task_relation"]
                        and set(case["input_types"]).issubset(route.input_types)
                    )
                detail = route.model_dump(mode="json")
                if focused:
                    detail["task_answer_index"] = getattr(route, "task_answer_index", None)
            except Exception as error:
                passed, detail = (
                    False,
                    {"error_type": type(error).__name__, "code": getattr(error, "code", None)},
                )
        print(
            json.dumps(
                {
                    "text": case["text"],
                    "case": case.get("id"),
                    "pending": case.get("pending"),
                    "passed": passed,
                    "actual": detail,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return passed

    results = await asyncio.gather(*(check(case) for case in cases))
    print(json.dumps({"passed": sum(results), "total": len(results)}))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
