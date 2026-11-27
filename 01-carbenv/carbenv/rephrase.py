"""Tier 4: rewrite a meal the way a person writes a food diary, then keep it only if exact checks pass.

The rewriter (any chat model) must return JSON {"description": ..., "phrases": [one per item, in order]}.
Checks, all deterministic: one phrase per item, each phrase appears in the text, every original quantity
appears unchanged, no new numbers, and each phrase passes `ambiguity_g` within 7.5 g at the gold grams.
The gold label is the source task's, never the rewriter's.
"""

from __future__ import annotations

import json
import re

from carbenv.foods import food_table
from carbenv.reward import TOLERANCE_G
from carbenv.tasks import ambiguity_g

REWRITE_PROMPT = """Rewrite this meal log the way a real person would describe the meal in a food diary or a message.
Rules:
- Keep every quantity and its unit exactly as written (for example "1 1/2 cup", "2 slice", "180 g"). Do not convert units or add any other numbers.
- Refer to each food the way people usually say it (a short, common name), but keep the details that change what the food is, such as whether rice is white or brown, milk is whole or skim, a drink is diet or regular, bread is whole wheat or white.
- Keep the meal type at the start (Breakfast, Lunch, Dinner, Snack ...). Write one or two natural sentences.
Return only JSON: {"description": "<the rewritten meal>", "phrases": ["<the exact words you used for food 1>", "<food 2>", ...]} with one phrase per food, in the same order as the log.

Meal log: """

NUMBER = re.compile(r"\d+(?:[./]\d+)?")
PLURAL = re.compile(r"\b([a-z]{3,}?)(es|s)\b")


def singular(text: str) -> str:
    """Lower-case with plural endings dropped, so "1 1/2 cups" matches "1 1/2 cup" (quantity check only)."""
    return PLURAL.sub(r"\1", text.lower())


def quantity_text(task_item_text: str) -> str:
    """The quantity at the start of one source item, e.g. "1 1/2 cup" from "1 1/2 cup of rice, white"."""
    return task_item_text.split(" of ", 1)[0].strip()


def check(task: dict, rewrite: dict) -> tuple[bool, str]:
    """Exact checks on a rewrite; returns (kept, reason)."""
    description, phrases = rewrite.get("description", ""), rewrite.get("phrases", [])
    if not isinstance(description, str) or not isinstance(phrases, list) or len(phrases) != len(task["items"]):
        return False, "phrase count"
    source_items = task["description"].split(": ", 1)[1].rstrip(".").split("; ")
    lowered = description.lower()
    for phrase in phrases:
        if not isinstance(phrase, str) or not phrase.strip() or phrase.lower() not in lowered:
            return False, "phrase not in text"
    for item_text in source_items:
        if singular(quantity_text(item_text)) not in singular(description):
            return False, "quantity changed"
    if set(NUMBER.findall(description)) - set(NUMBER.findall(task["description"])):
        return False, "new number"
    table = food_table()
    for item, phrase in zip(task["items"], phrases):
        if ambiguity_g(phrase, table.foods[item["fdc_id"]], item["grams"]) > TOLERANCE_G:
            return False, "ambiguous phrase"
    return True, "kept"


def rewrite_task(task: dict, client, model: str) -> tuple[dict | None, str]:
    reply = client.chat.completions.create(model=model, temperature=0.7, max_tokens=3000,
                                           messages=[{"role": "user", "content": REWRITE_PROMPT + task["description"]}],
                                           response_format={"type": "json_object"})
    try:
        content = reply.choices[0].message.content or ""
        rewrite = json.loads(content[content.find("{"):content.rfind("}") + 1])
    except (json.JSONDecodeError, TypeError):
        return None, "not json"
    kept, reason = check(task, rewrite)
    if not kept:
        return None, reason
    return {**task, "id": task["id"] + "_t4", "tier": 4, "description": rewrite["description"],
            "source_description": task["description"], "phrases": rewrite["phrases"],
            "rewriter": model}, reason
