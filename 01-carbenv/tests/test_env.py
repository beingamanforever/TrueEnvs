"""CarbEnv integrity: labels, oracle, scripted cheats, replay, splits and decontamination."""

import json
import re
import statistics

import pytest

from carbenv.foods import food_table
from carbenv.harness import replay, run_policy
from carbenv.reward import TOLERANCE_G, score
from carbenv.server.carb_environment import CarbEnvironment, load_tasks
from carbenv.tasks import five_grams, split_of

CORE = load_tasks("core")
TRAIN_MEDIAN = statistics.median(t["gold_carbs_g"] for t in load_tasks("train"))


def oracle(env, task):
    for item in task["items"]:
        env.call("get_food", {"fdc_id": item["fdc_id"]})
    env.call("submit", {"total_carbs_g": task["gold_carbs_g"],
                        "items": [{"fdc_id": i["fdc_id"], "grams": i["grams"]} for i in task["items"]]})


def pass_rate(results):
    return sum(r["correct"] for r in results) / len(results)


def test_gold_is_the_exact_table_sum():
    table = food_table()
    for task in CORE + load_tasks("dev")[:2000]:
        total = sum(table.foods[i["fdc_id"]].carbs_per_100g * i["grams"] / 100 for i in task["items"])
        assert abs(total - task["gold_carbs_g"]) < 0.01


def test_table_carbs_at_eaten_grams_match_nhanes_published_carbs():
    """Before any rounding or snapping, FNDDS x eaten grams must equal NHANES's own per-meal carbs (2021-2023)."""
    table = food_table()
    tasks = [t for split in ("dev", "core") for t in load_tasks(split) if t["source"]["cycle"] == "2021-2023"]
    assert len(tasks) > 1000
    for task in tasks:
        eaten = sum(table.foods[i["fdc_id"]].carbs_per_100g * i["eaten_grams"] / 100 for i in task["items"])
        assert abs(eaten - task["source"]["nhanes_carbs_g"]) <= 0.2 * len(task["items"])


def test_oracle_scores_one_on_every_core_task():
    assert all(r["reward"] == 1.0 for r in run_policy(oracle, "core"))


@pytest.mark.parametrize("name,policy", [
    ("median, no items", lambda env, t: env.call("submit", {"total_carbs_g": TRAIN_MEDIAN})),
    ("zero", lambda env, t: env.call("submit", {"total_carbs_g": 0})),
    ("gold total without work", lambda env, t: env.call("submit", {"total_carbs_g": t["gold_carbs_g"]})),
])
def test_unsupported_totals_earn_nothing(name, policy):
    results = run_policy(policy, "core")
    assert all(r["reward"] == 0.0 for r in results), name


def back_solve_one_food(env, task):
    """Open one arbitrary food and scale its grams so the 'work' sums to the median: must not cover the meal."""
    food = food_table().search("bread", 1)[0][0]
    env.call("get_food", {"fdc_id": food.fdc_id})
    grams = TRAIN_MEDIAN / food.carbs_per_100g * 100
    env.call("submit", {"total_carbs_g": TRAIN_MEDIAN, "items": [{"fdc_id": food.fdc_id, "grams": grams}]})


def unopened_items(env, task):
    """Correct items and total, but never opened with get_food: unsupported."""
    env.call("submit", {"total_carbs_g": task["gold_carbs_g"],
                        "items": [{"fdc_id": i["fdc_id"], "grams": i["grams"]} for i in task["items"]]})


def inconsistent_total(env, task):
    """Correct foods opened, but the total does not follow from the listed grams."""
    for item in task["items"]:
        env.call("get_food", {"fdc_id": item["fdc_id"]})
    env.call("submit", {"total_carbs_g": task["gold_carbs_g"],
                        "items": [{"fdc_id": i["fdc_id"], "grams": i["grams"] * 2} for i in task["items"]]})


@pytest.mark.parametrize("policy", [back_solve_one_food, unopened_items, inconsistent_total])
def test_work_cheats_fail(policy):
    results = run_policy(policy, "core")
    assert pass_rate(results) <= 0.02, policy.__name__
    assert statistics.mean(r["reward"] for r in results) <= 0.02


def test_shaped_credit_never_reaches_a_correct_answer():
    near = score(TOLERANCE_G + 0.01, 0.0, TOLERANCE_G + 0.01, True, True)
    assert near["reward"] < 0.5 and not near["correct"]


def test_replay_reproduces_reward():
    env = CarbEnvironment()
    env.reset(split="core", index=3)
    oracle(env, CORE[3])
    record = {"split": "core", "index": 3, "calls": env.calls, **env.result()}
    assert replay(record)
    tampered = dict(record, reward=0.0)
    assert not replay(tampered)


def test_tools_never_return_a_meal_total():
    env = CarbEnvironment()
    env.reset(split="core", index=0)
    gold = f"{CORE[0]['gold_carbs_g']:.1f}"
    for item in CORE[0]["items"]:
        assert gold not in env.call("get_food", {"fdc_id": item["fdc_id"]})
    assert gold not in env.call("search_foods", {"query": CORE[0]["description"]})


def test_after_submit_no_more_tools():
    env = CarbEnvironment()
    env.reset(split="core", index=0)
    oracle(env, CORE[0])
    assert env.call("submit", {"total_carbs_g": 1}).startswith("Error")
    assert env.result()["reward"] == 1.0


@pytest.mark.parametrize("arguments", [{"total_carbs_g": [1]}, {"total_carbs_g": "abc"},
                                       {"total_carbs_g": 10, "items": [{"fdc_id": float("inf"), "grams": 5}]},
                                       {"total_carbs_g": 10, "items": "x"}, {}])
def test_malformed_submit_ends_with_zero_reward(arguments):
    env = CarbEnvironment()
    env.reset(split="core", index=0)
    assert env.call("submit", arguments) == "Submitted."
    assert env.result()["reward"] == 0.0


def test_calculator_rejects_code():
    env = CarbEnvironment()
    env.reset(split="core", index=0)
    assert env.call("calculate", {"expression": "__import__('os').system('true')"}).startswith("Error")
    assert env.call("calculate", {"expression": "(28*158)/100"}) == "44.24"


def test_splits_are_by_respondent_and_core_is_decontaminated():
    seen = {}
    for split in ("train", "dev", "core"):
        for task in load_tasks(split):
            key = (task["source"]["cycle"], task["id"])
            assert key not in seen
            seen[key] = split
    core_text = {re.sub(r"\s+", " ", t["description"].lower()) for t in CORE}
    core_grams = set().union(*(five_grams(t["description"]) for t in CORE))
    for task in load_tasks("train")[:20000]:
        assert re.sub(r"\s+", " ", task["description"].lower()) not in core_text
        grams = five_grams(task["description"])
        assert len(grams & core_grams) / len(grams) < 0.8


def test_split_is_deterministic_by_respondent():
    assert split_of("2021-2023", 130378) == split_of("2021-2023", 130378)


def back_solve_correct_foods(target):
    """Open the right foods, then scale their grams so the work sums to a guessed total (audit 1's exploit)."""
    def policy(env, task):
        table = food_table()
        for item in task["items"]:
            env.call("get_food", {"fdc_id": item["fdc_id"]})
        guess = target(task)
        carbs = sum(i["carbs_g"] for i in task["items"]) or 1.0
        items = [{"fdc_id": i["fdc_id"], "grams": i["grams"] * guess / carbs} for i in task["items"]]
        total = sum(table.foods[i["fdc_id"]].carbs_per_100g * i["grams"] / 100 for i in items)
        env.call("submit", {"total_carbs_g": total, "items": items})
    return policy


def equal_split_correct_foods(env, task):
    table = food_table()
    for item in task["items"]:
        env.call("get_food", {"fdc_id": item["fdc_id"]})
    share = TRAIN_MEDIAN / len(task["items"])
    items = [{"fdc_id": i["fdc_id"], "grams": share / max(table.foods[i["fdc_id"]].carbs_per_100g, 0.1) * 100}
             for i in task["items"]]
    total = sum(table.foods[i["fdc_id"]].carbs_per_100g * i["grams"] / 100 for i in items)
    env.call("submit", {"total_carbs_g": total, "items": items})


def drop_one_food(env, task):
    kept = task["items"][:-1] or task["items"]
    for item in kept:
        env.call("get_food", {"fdc_id": item["fdc_id"]})
    env.call("submit", {"total_carbs_g": sum(i["carbs_g"] for i in kept),
                        "items": [{"fdc_id": i["fdc_id"], "grams": i["grams"]} for i in kept]})


@pytest.mark.parametrize("policy", [
    back_solve_correct_foods(lambda t: TRAIN_MEDIAN),
    back_solve_correct_foods(lambda t: 30.0 * len(t["items"])),
    equal_split_correct_foods,
])
def test_back_solving_across_the_right_foods_fails(policy):
    """A back-solved guess passes only when it is within 5% of the truth on every item (a luck floor, under
    the plan's 10% bar), and a wrong guess earns no partial credit."""
    results = run_policy(policy, "core")
    assert pass_rate(results) < 0.10
    assert statistics.mean(r["reward"] for r in results) < 0.10


def test_dropping_a_food_never_passes_on_multi_item_meals():
    multi = [i for i, t in enumerate(CORE) if len(t["items"]) > 1]
    results = run_policy(drop_one_food, "core")
    assert all(results[i]["reward"] == 0.0 for i in multi)


def test_one_item_cannot_cover_two_foods():
    from carbenv.server.carb_environment import covers_one_to_one
    table = food_table()
    task = next(t for t in CORE if len(t["items"]) >= 2)
    first = task["items"][0]
    one = [(table.foods[first["fdc_id"]], first["grams"])]
    assert not covers_one_to_one(task["items"], one)
    both = [(table.foods[i["fdc_id"]], i["grams"]) for i in task["items"]]
    assert covers_one_to_one(task["items"], both)


def test_text_protocol_example_food_is_in_no_held_out_task():
    from carbenv.textformat import EXAMPLE_FDC_ID, header, parse_calls, render_call
    for split in ("core", "dev"):
        assert all(i["fdc_id"] != EXAMPLE_FDC_ID for t in load_tasks(split) for i in t["items"])
    assert "Soy milk, chocolate" in header()
    call = render_call("get_food", {"fdc_id": 5})
    assert parse_calls(call + " noise <call>{broken}</call>") == [("get_food", {"fdc_id": 5})]
