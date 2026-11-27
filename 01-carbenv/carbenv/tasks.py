"""Build CarbEnv tasks from real NHANES eating occasions, labelled from FNDDS.

Tiers: 1 weighed (1-2 items in grams), 2 household portions (1-3 items), 3 real meals (3-6 items
with context). Household quantities are snapped to the nearest half portion of an FNDDS portion,
and the gold label uses the snapped grams, so every label is an exact sum over the food table.
Splits are by respondent, the held-out core is drawn first, and training tasks whose description
overlaps a core description by text are removed.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from fractions import Fraction
from pathlib import Path

import pandas as pd

from carbenv.foods import DATA, Food, food_table

OCCASIONS = {1: "Breakfast", 2: "Lunch", 3: "Dinner", 4: "Supper", 5: "Brunch", 6: "Snack", 7: "Drink",
             10: "Breakfast", 11: "Lunch", 12: "Lunch", 13: "Snack", 14: "Dinner", 15: "Snack", 16: "Snack",
             17: "Snack", 18: "Snack", 19: "Drink"}  # 10-19 are the Spanish-language names
MULTIPLES = (0.5, 1, 1.5, 2, 2.5, 3, 4)
MIN_CARBS_G, MAX_CARBS_G = 15.0, 250.0  # meals that need a dose; below 15 g "submit 0" would pass
MAX_SNAP_ERROR = 0.30
INDIAN = re.compile(r"\b(dal|chappatti|roti|naan|paratha|idli|dosa|samosa|biryani|upma|sambar|paneer|curry|pakora|chutney)\b", re.I)
SOURCES = [("2021-2023", "DR1IFF_L", "DR1", 1), ("2021-2023", "DR2IFF_L", "DR2", 2),
           ("2017-2020", "P_DR1IFF", "DR1", 1), ("2017-2020", "P_DR2IFF", "DR2", 2)]


def split_of(cycle: str, seqn: int) -> str:
    bucket = int(hashlib.sha1(f"{cycle}:{seqn}".encode()).hexdigest(), 16) % 100
    return "train" if bucket < 80 else "dev" if bucket < 90 else "core"


QUALIFIERS = re.compile(r",?\s*\b(nfs|ns as to [a-z ]+?)(?=,|$)", re.I)


def food_name(food: Food) -> str:
    """The FNDDS description, lower-cased, without USDA's "NFS"/"NS as to ..." qualifiers or doubled spaces."""
    name = QUALIFIERS.sub("", food.description.lower())
    return re.sub(r"\s+", " ", re.sub(r"\s+,", ",", name)).strip(" ,")


def usable_portion(description: str) -> bool:
    """Household portions a person would say, not guideline or conditional entries."""
    return not re.search(r"guideline|if from|as ingredient|quantity not", description, re.I)


def quantity(multiple: float) -> str:
    whole, part = int(multiple), Fraction(multiple - int(multiple)).limit_denominator(2)
    return (f"{whole} {part}" if whole and part else str(part) if part else str(whole))


def snap(food: Food, grams: float) -> tuple[str, float] | None:
    """Nearest (multiple x portion) to the eaten grams, if within 30%; returns (text, grams)."""
    best = None
    for portion in (p for p in food.portions if usable_portion(p.description)):
        for multiple in MULTIPLES:
            snapped = multiple * portion.grams
            error = abs(snapped - grams) / grams
            if best is None or error < best[0]:
                best = (error, multiple, portion, snapped)
    if best is None or best[0] > MAX_SNAP_ERROR:
        return None
    _, multiple, portion, snapped = best
    description = re.sub(r"\s+", " ", QUALIFIERS.sub("", portion.description)).strip(" ,")
    text = re.sub(r"^1(?=\s)", quantity(multiple), description) if description.startswith("1 ") \
        else f"{quantity(multiple)} x {description}"
    return text, snapped


def ambiguity_g(phrase: str, gold: Food, grams: float, k: int = 5) -> float:
    """Largest carb difference, at the stated grams, between the gold food and any top-k search hit for the
    phrase that scores at least 80% of the best hit. For rephrased or localized tasks: if this exceeds the
    7.5 g tolerance, the phrase does not determine the answer and the task is dropped."""
    hits = food_table().search(phrase, k=k)
    if not hits:
        return float("inf")
    best = hits[0][1]
    return max(abs(f.carbs_per_100g - gold.carbs_per_100g) * grams / 100 for f, s in hits if s >= 0.8 * best)


def unambiguous(food: Food) -> bool:
    """The food's own name must retrieve it first, so the description determines the answer."""
    hits = food_table().search(food_name(food), k=1)  # the cleaned name must still retrieve the food first
    return bool(hits) and hits[0][0].fdc_id == food.fdc_id


def load_items() -> pd.DataFrame:
    frames = []
    for cycle, name, prefix, day in SOURCES:
        path = DATA / "raw" / f"{name}.xpt"
        if not path.exists():
            continue
        cols = ["SEQN", f"{prefix}_020", f"{prefix}_030Z", f"{prefix}_040Z", f"{prefix}IFDCD", f"{prefix}IGRMS", f"{prefix}ICARB"]
        frame = pd.read_sas(path)[cols]
        frame.columns = ["seqn", "time", "occasion", "at_home", "food_code", "grams", "nhanes_carbs"]
        frames.append(frame.assign(cycle=cycle, day=day))
    items = pd.concat(frames).dropna(subset=["food_code", "grams", "occasion"])
    items = items[items.grams > 0]
    items["food_code"] = items.food_code.astype(int)
    items["seqn"] = items.seqn.astype(int)
    return items


def build(seed: int = 0) -> dict[str, list[dict]]:
    table = food_table()
    rng = random.Random(seed)
    items = load_items()
    clear = {code: unambiguous(food) for code, food in table.by_code.items()}
    tasks: dict[str, list[dict]] = {"train": [], "dev": [], "core": []}
    for (cycle, seqn, day, occasion, time), meal in items.groupby(["cycle", "seqn", "day", "occasion", "time"]):
        label = OCCASIONS.get(int(occasion))
        # The same food logged twice in one occasion becomes one item with the summed grams (same label).
        meal = meal.groupby("food_code", as_index=False, sort=False).agg(
            grams=("grams", "sum"), nhanes_carbs=("nhanes_carbs", "sum"), at_home=("at_home", "first"))
        foods = [table.by_code.get(code) for code in meal.food_code]
        if label is None or any(f is None or not clear[f.food_code] for f in foods) or not 1 <= len(foods) <= 6:
            continue
        tier = 3 if len(foods) >= 3 else rng.choice((1, 2))
        parts, gold_items = [], []
        for food, grams in zip(foods, meal.grams):
            if tier == 1:
                grams_used, text = max(5.0, round(grams / 5) * 5), None
                text = f"{grams_used:g} g of {food_name(food)}"
            else:
                snapped = snap(food, grams)
                if snapped is None:
                    break
                portion_text, grams_used = snapped
                text = f"{portion_text} of {food_name(food)}"
            parts.append(text)
            gold_items.append({"fdc_id": food.fdc_id, "food_code": food.food_code, "food": food.description,
                               "near_duplicate_gap_g": round(ambiguity_g(food_name(food), food, grams_used), 2),
                               "grams": round(grams_used, 2), "eaten_grams": round(float(grams), 2),
                               "carbs_g": round(food.carbs_per_100g * grams_used / 100, 3)})
        else:
            gold = round(sum(i["carbs_g"] for i in gold_items), 3)
            if not MIN_CARBS_G <= gold <= MAX_CARBS_G:
                continue
            where = "" if tier < 3 else (" (at home)" if meal.at_home.iloc[0] == 1 else " (away from home)")
            description = f"{label}{where}: " + "; ".join(parts) + "."
            split = split_of(cycle, seqn)
            key = f"{cycle}:{seqn}:{day}:{int(occasion)}:{time}"
            tasks[split].append({
                "id": "carb_" + hashlib.sha1(key.encode()).hexdigest()[:16], "split": split, "tier": tier,
                "description": description, "gold_carbs_g": gold, "items": gold_items,
                "indian": any(INDIAN.search(i["food"]) for i in gold_items),
                "source": {"survey": "NHANES WWEIA", "cycle": cycle, "day": day, "occasion": label,
                           "nhanes_carbs_g": round(float(meal.nhanes_carbs.sum()), 2)},
            })
    return tasks


def five_grams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + 5]) for i in range(max(1, len(words) - 4))}


def finalize(tasks: dict[str, list[dict]], core_per_tier: int = 50, seed: int = 0) -> dict[str, list[dict]]:
    """Freeze core150 (50 per tier, Indian meals over-sampled in tier 3), then decontaminate train and dev."""
    rng = random.Random(seed)
    core = []
    for tier in (1, 2, 3):
        pool = [t for t in tasks["core"] if t["tier"] == tier]
        indian = [t for t in pool if t["indian"]][: core_per_tier // 5]
        rest = [t for t in pool if not t["indian"]]
        rng.shuffle(rest)
        core += indian + rest[: core_per_tier - len(indian)]
    core_descriptions = {re.sub(r"\s+", " ", t["description"].lower()) for t in core}
    core_grams = set().union(*(five_grams(t["description"]) for t in core))

    def clean(task: dict) -> bool:
        if re.sub(r"\s+", " ", task["description"].lower()) in core_descriptions:
            return False
        grams = five_grams(task["description"])
        return len(grams & core_grams) / len(grams) < 0.8

    return {"core": core, "train": [t for t in tasks["train"] if clean(t)], "dev": [t for t in tasks["dev"] if clean(t)]}


def main() -> None:
    final = finalize(build())
    out = DATA / "tasks"
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in final.items():
        with (out / f"{split}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        tiers = {t: sum(1 for r in rows if r["tier"] == t) for t in (1, 2, 3)}
        print(f"{split}: {len(rows)} tasks, tiers {tiers}, Indian {sum(r['indian'] for r in rows)}")


if __name__ == "__main__":
    main()

