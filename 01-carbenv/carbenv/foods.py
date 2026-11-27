"""The FNDDS 2021-2023 food table: carbs per 100 g, household portions, and BM25 search over descriptions.

This is both what the agent's tools read and what the gold labels are computed from, so a task's
answer is always reachable through the tools.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
CARB_NUTRIENT_NUMBER = 205  # FNDDS survey foods use legacy nutrient numbers; 205 = carbohydrate, by difference


@dataclass(frozen=True)
class Portion:
    description: str
    grams: float


@dataclass(frozen=True)
class Food:
    fdc_id: int
    food_code: int
    description: str
    carbs_per_100g: float
    portions: tuple[Portion, ...]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class FoodTable:
    """Foods keyed by fdc_id (and food code for FNDDS), with a BM25 index over descriptions.

    `kind="fndds"`: FNDDS 2021-2023 survey foods (carbs = legacy nutrient number 205).
    `kind="sr"`: SR Legacy ingredients (carbs = nutrient id 1005), used for home-recipe tasks.
    """

    def __init__(self, kind: str = "fndds", root: Path | None = None):
        sub, link, carb_id = {"fndds": ("fndds", "survey_fndds_food.csv", CARB_NUTRIENT_NUMBER),
                              "sr": ("srlegacy", "sr_legacy_food.csv", 1005)}[kind]
        root = root or next((DATA / "raw" / sub).rglob("food.csv")).parent
        food = pd.read_csv(root / "food.csv")
        link_table = pd.read_csv(root / link)
        nutrients = pd.read_csv(root / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
        carbs = nutrients[nutrients.nutrient_id == carb_id].set_index("fdc_id").amount
        portions = pd.read_csv(root / "food_portion.csv")
        if kind == "sr":
            portions["portion_description"] = [f"{a:g} {m}".strip() if isinstance(m, str) else ""
                                               for a, m in zip(portions.amount.fillna(1), portions.modifier)]
        portions = portions[(portions.gram_weight > 0) & (portions.portion_description.str.len() > 0)
                            & ~portions.portion_description.str.contains("not specified", case=False)]
        by_food = {fdc: tuple(Portion(d, float(g)) for d, g in zip(group.portion_description, group.gram_weight))
                   for fdc, group in portions.groupby("fdc_id")}
        codes = link_table.set_index("fdc_id")["food_code" if kind == "fndds" else "NDB_number"]
        self.foods: dict[int, Food] = {}
        for fdc, description in zip(food.fdc_id, food.description):
            if fdc in carbs.index and fdc in codes.index:
                self.foods[int(fdc)] = Food(int(fdc), int(codes[fdc]), description, float(carbs[fdc]),
                                            by_food.get(fdc, ()))
        self.by_code = {f.food_code: f for f in self.foods.values()}
        self._index()

    def _index(self) -> None:
        self._ids = list(self.foods)
        self._docs = [Counter(_tokens(self.foods[i].description)) for i in self._ids]
        self._avg_len = sum(sum(d.values()) for d in self._docs) / len(self._docs)
        df = Counter(t for d in self._docs for t in d)
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 8) -> list[tuple[Food, float]]:
        """BM25 (k1=1.2, b=0.75) over descriptions; best matches first."""
        terms = _tokens(query)
        scored = []
        for fdc, doc in zip(self._ids, self._docs):
            length = sum(doc.values())
            score = sum(self._idf.get(t, 0.0) * doc[t] * 2.2 / (doc[t] + 1.2 * (0.25 + 0.75 * length / self._avg_len))
                        for t in terms if t in doc)
            if score > 0:
                scored.append((score, fdc))
        scored.sort(reverse=True)
        return [(self.foods[fdc], score) for score, fdc in scored[:k]]



@cache
def food_table() -> FoodTable:
    return FoodTable("fndds")


@cache
def ingredient_table() -> FoodTable:
    return FoodTable("sr")


def any_food(fdc_id: int) -> Food | None:
    """A food from either table (FNDDS foods and SR Legacy ingredients have disjoint fdc_ids)."""
    return food_table().foods.get(fdc_id) or ingredient_table().foods.get(fdc_id)


def carbs(food: Food, grams: float) -> float:
    return food.carbs_per_100g * grams / 100
