"""SFT rows and DPO pairs from logged trajectories, in the text protocol, verified by the environment.

SFT: every step of an episode the verifier scored correct and that replays exactly (episodes with a
non-tool nudge are skipped). DPO: at the submit step, the verified-correct submit (chosen) against a
verified-wrong one (rejected) that mirrors the base model's observed failures: a dropped item, another
portion of the same food, a near-duplicate food from the episode's own search results, or an
arithmetic slip. A pair is kept only if, on a fresh env replaying the same prefix, chosen scores 1 and
rejected scores 0. Training splits only (train, and the localized trainloc_*).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from carbenv.foods import any_food
from carbenv.harness import replay
from carbenv.server.carb_environment import CarbEnvironment, load_tasks
from carbenv.textformat import render_call, render_prompt, steps_from_messages


def _submit(arguments: dict) -> str:
    return render_call("submit", arguments)


def _total(items: list[dict]) -> float:
    return round(sum(any_food(int(i["fdc_id"])).carbs_per_100g * float(i["grams"]) / 100 for i in items), 2)


def _rejected_variants(submit: dict, steps: list[dict], rng: random.Random) -> list[tuple[str, dict]]:
    items = [dict(i) for i in submit.get("items", [])]
    variants = []
    if len(items) > 1:
        drop = rng.randrange(len(items))  # chosen once; inside the comprehension it would drop a random subset
        dropped = [i for k, i in enumerate(items) if k != drop]
        variants.append(("dropped item", {"total_carbs_g": _total(dropped), "items": dropped}))
    for k, item in enumerate(items):
        food = any_food(int(item["fdc_id"]))
        other = [p.grams for p in food.portions if abs(p.grams - float(item["grams"])) > 0.1 * float(item["grams"])]
        if other:
            changed = [dict(i) for i in items]
            changed[k]["grams"] = round(rng.choice(other) * max(1, round(float(item["grams"]) / food.portions[0].grams)), 2)
            variants.append(("other portion", {"total_carbs_g": _total(changed), "items": changed}))
            break
    searched = [hit["fdc_id"] for step in steps for name, text in step["results"] if name.startswith("search")
                for hit in (json.loads(text) if text.startswith("[") else [])]
    for k, item in enumerate(items):
        near = [f for f in searched if f != int(item["fdc_id"]) and any_food(f)
                and abs(any_food(f).carbs_per_100g - any_food(int(item["fdc_id"])).carbs_per_100g) > 1]
        if near:
            changed = [dict(i) for i in items]
            changed[k]["fdc_id"] = rng.choice(near)
            variants.append(("near-duplicate food", {"total_carbs_g": _total(changed), "items": changed}))
            break
    if items:
        slip = round(float(submit["total_carbs_g"]) * rng.choice((0.7, 0.8, 1.2, 1.3)), 2)
        variants.append(("arithmetic slip", {"total_carbs_g": slip, "items": items}))
    return variants


def _scores(record: dict, prefix_calls: list[tuple[str, dict]], submit: dict) -> float:
    env = CarbEnvironment()
    env.reset(split=record["split"], index=record["index"])
    for name, arguments in prefix_calls:
        env.call(name, arguments)
    env.call("submit", submit)
    return env.result()["reward"]


def excluded_ids() -> set[str]:
    """Localized training tasks that failed the stricter screen (audit 3); their episodes are skipped."""
    path = Path(__file__).resolve().parent.parent / "data" / "tasks" / "excluded_ids.txt"
    return set(path.read_text().split()) if path.exists() else set()


def build(paths: list[str], seed: int = 0, keep=lambda record: record["correct"]) -> tuple[list[dict], list[dict], dict]:
    """`keep` picks which submitted episodes become data; the default is the verifier's verdict."""
    rng = random.Random(seed)
    excluded = excluded_ids()
    sft, dpo, stats = [], [], {"episodes": 0, "correct": 0, "skipped_nudge": 0, "replay_failed": 0,
                               "pairs_rejected_not_zero": 0, "pairs_chosen_not_one": 0}
    for path in paths:
        for line in open(path):
            record = json.loads(line)
            if record.get("status") != "submitted" or not str(record.get("split", "")).startswith("train"):
                continue
            stats["episodes"] += 1
            if record["task_id"] in excluded:
                stats["excluded_task"] = stats.get("excluded_task", 0) + 1
                continue
            if not keep(record):
                continue
            stats["correct"] += 1
            if not replay(record):
                stats["replay_failed"] += 1
                continue
            messages = record["messages"]
            if any(m.get("role") == "user" for m in messages[2:]):
                stats["skipped_nudge"] += 1
                continue
            meal = load_tasks(record["split"])[record["index"]]["description"]
            steps = steps_from_messages(messages)
            for k, step in enumerate(steps):
                sft.append({"task_id": record["task_id"], "model": record["model"], "step": k,
                            "prompt": render_prompt(meal, steps[:k]),
                            "completion": "\n".join(render_call(n, a) for n, a in step["calls"])})
            last = steps[-1]
            submits = [a for n, a in last["calls"] if n == "submit"]
            if not submits or len(last["calls"]) != 1:
                continue
            prefix_calls = [c for step in steps[:-1] for c in step["calls"]]
            if _scores(record, prefix_calls, submits[0]) != 1.0:
                stats["pairs_chosen_not_one"] += 1
                continue
            for kind, rejected in _rejected_variants(submits[0], steps[:-1], rng):
                if _scores(record, prefix_calls, rejected) != 0.0:
                    stats["pairs_rejected_not_zero"] += 1
                    continue
                dpo.append({"task_id": record["task_id"], "model": record["model"], "kind": kind,
                            "prompt": render_prompt(meal, steps[:-1]),
                            "chosen": _submit(submits[0]), "rejected": _submit(rejected)})
    return sft, dpo, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build verified SFT rows and DPO pairs from trajectories.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", default="data/training")
    args = parser.parse_args(argv)
    sft, dpo, stats = build(args.paths)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft.jsonl", sft), ("dpo.jsonl", dpo)):
        with (out / name).open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    print(json.dumps({**stats, "sft_rows": len(sft), "dpo_pairs": len(dpo)}, indent=1))


if __name__ == "__main__":
    main()
