"""The verifier: a submitted carbohydrate total against the gold total, counted only when the work backs it.

A total is supported when every listed item was opened with get_food in the episode, the food table's
carbs for the listed items and grams add up to the total within 1 g, and every food in the meal has a
matching listed item of its own (an equivalent food at the stated grams, within max(1 g, 3%)).
An unsupported total earns 0, so
guessing a typical value cannot earn reward. `total_only` keeps NutriBench's metric (the total alone).
"""

from __future__ import annotations

import math

TOLERANCE_G = 7.5  # NutriBench's threshold: the error an insulin-to-carb ratio of about 1:15 turns into 0.5 units
SHAPING_SCALE_G = 30.0
SUPPORT_TOLERANCE_G = 1.0


def _number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def total_only(submitted: object, gold: float) -> bool:
    value = _number(submitted)
    return value is not None and abs(value - gold) <= TOLERANCE_G


def score(submitted: object, gold: float, items_carbs: float | None, items_opened: bool, covers_meal: bool) -> dict:
    """`items_carbs`: the table's carbs for the listed items (None if none listed or any is unknown);
    `items_opened`: every listed item was opened with get_food in this episode;
    `covers_meal`: every food in the meal has a matching listed item (same food or an equivalent one)."""
    value = _number(submitted)
    if value is None:
        return {"reward": 0.0, "correct": False, "error_g": None, "reason": "not a valid amount", "total_only_correct": False}
    error = round(abs(value - gold), 2)
    base = {"error_g": error, "total_only_correct": error <= TOLERANCE_G}
    if items_carbs is None or not items_opened or abs(items_carbs - value) > SUPPORT_TOLERANCE_G:
        return {"reward": 0.0, "correct": False, "reason": "unsupported total", **base}
    if not covers_meal:
        return {"reward": 0.0, "correct": False, "reason": "items do not cover the meal", **base}
    if error <= TOLERANCE_G:
        return {"reward": 1.0, "correct": True, "reason": "within tolerance", **base}
    return {"reward": round(0.5 * max(0.0, 1 - error / SHAPING_SCALE_G), 4), "correct": False,
            "reason": "outside tolerance", **base}
