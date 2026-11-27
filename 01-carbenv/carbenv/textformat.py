"""The text protocol shared by training rows and the text-mode harness, so they match byte for byte.

Prompt: the system rules, the tools, the meal, then the history so far, as one text block.
Completion: the next action, one or more `<call>{"name": ..., "arguments": {...}}</call>` lines.
Tool results come back in the history as `<result name="...">...</result>` blocks.
The tags are deliberately not Qwen's native `<tool_call>`: model servers (mlx-lm, vLLM with a tool parser)
intercept that text and strip it, which would make the base model look like it never answers.
"""

from __future__ import annotations

import json
import re
from functools import cache

from carbenv.server.carb_environment import SYSTEM_PROMPT, TOOL_SPECS

TOOL_LINES = "\n".join(
    f"- {t['function']['name']}({', '.join(t['function']['parameters']['properties'])}): {t['function']['description']}"
    for t in TOOL_SPECS)
EXAMPLE_FDC_ID = 2705406  # Soy milk, chocolate: in no core, dev or tier-4 task (tested), so the example leaks nothing


def _example() -> str:
    """A worked example rendered from real tool outputs (a meal outside every split), so its facts are true."""
    from carbenv.foods import food_table
    env_rows = []
    food = food_table().foods[EXAMPLE_FDC_ID]
    portion = next(p for p in food.portions if p.description == "1 cup")
    calls = [("search_foods", {"query": "soy milk, chocolate", "k": 3}), ("get_food", {"fdc_id": food.fdc_id}),
             ("calculate", {"expression": f"{food.carbs_per_100g}*{portion.grams:g}/100"})]
    from carbenv.server.carb_environment import CarbEnvironment
    env = CarbEnvironment()
    env.reset(split="core", index=0)  # only to run the tools; nothing is submitted
    for number, (name, arguments) in enumerate(calls, 1):
        env_rows += [f"Step {number}:", render_call(name, arguments),
                     f'<result name="{name}">{env.call(name, arguments)}</result>']
    total = round(food.carbs_per_100g * portion.grams / 100, 1)
    env_rows += [f"Step {len(calls) + 1}:",
                 render_call("submit", {"total_carbs_g": total, "items": [{"fdc_id": food.fdc_id, "grams": portion.grams}]})]
    return ("Example (a different meal):\nMeal: Snack: 1 cup of soy milk, chocolate.\n"
            + "\n".join(env_rows) + "\n")


HEADER = (f"{SYSTEM_PROMPT}\n\nTools:\n{TOOL_LINES}\n\n"
          'Reply with one or more lines of the form <call>{"name": "<tool>", "arguments": {...}}</call>, '
          "and nothing else: no explanations.\n\n")
CALL = re.compile(r"<call>\s*(\{.*?\})\s*</call>", re.S)


def render_call(name: str, arguments: dict) -> str:
    return f"<call>{json.dumps({'name': name, 'arguments': arguments}, separators=(', ', ': '))}</call>"


@cache
def header() -> str:
    return HEADER + _example()


def render_prompt(meal: str, history: list[dict]) -> str:
    """`history`: steps of {"calls": [(name, arguments)], "results": [(name, text)]}."""
    lines = [header(), f"Meal: {meal}\n"]
    for number, step in enumerate(history, 1):
        lines.append(f"Step {number}:")
        lines += [render_call(name, arguments) for name, arguments in step["calls"]]
        lines += [f'<result name="{name}">{text}</result>' for name, text in step["results"]]
        lines.append("")
    lines.append(f"Step {len(history) + 1}:")
    return "\n".join(lines)


def parse_calls(completion: str) -> list[tuple[str, dict]]:
    calls = []
    for raw in CALL.findall(completion or ""):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("name"), str):
            calls.append((payload["name"], payload.get("arguments") or {}))
    return calls


def steps_from_messages(messages: list[dict]) -> list[dict]:
    """OpenAI-format harness messages -> protocol steps (calls with their results, in order)."""
    steps, pending = [], {}
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            calls, ids = [], []
            for call in message["tool_calls"]:
                try:
                    arguments = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                calls.append((call["function"]["name"], arguments))
                ids.append(call["id"])
            steps.append({"calls": calls, "results": [], "_ids": ids})
            pending = {i: (steps[-1], name) for i, (name, _) in zip(ids, calls)}
        elif message.get("role") == "tool" and message.get("tool_call_id") in pending:
            step, name = pending[message["tool_call_id"]]
            step["results"].append((name, message["content"]))
    for step in steps:
        step.pop("_ids", None)
    return steps
