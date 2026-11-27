"""CarbEnv as an OpenEnv MCP environment: count the carbohydrate in a real meal with food-table tools.

Tools (`search_foods`, `get_food`, `calculate`, `submit`) are served over MCP for OpenEnv clients and
called in-process by the rollout harness through `call`, so both paths share one implementation.
The episode ends at `submit`; the reward is `carbenv.reward.score` against the task's gold total.
"""

from __future__ import annotations

import ast
import json
import operator
import random
import re
from functools import cache
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from fastmcp import FastMCP
from openenv.core.env_server import State
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.types import Action, Observation

from carbenv.foods import DATA, any_food, food_table, ingredient_table
from carbenv.reward import _number, score

SPLITS = ("train", "dev", "core")
SYSTEM_PROMPT = (
    "You help a person with diabetes count the carbohydrate in a meal. Look each food up with search_foods (prepared "
    "foods and dishes) or search_ingredients (raw ingredients of a home recipe) and get_food (carbohydrate per 100 g and household portions with their gram weights), work out the grams of each "
    "item (for a recipe, the share of each ingredient the person ate), use calculate for the arithmetic, and call "
    "submit once with the total grams of carbohydrate and the items and grams you used. Use only the food tables, not memory."
)
TOOL_SPECS = [
    {"type": "function", "function": {"name": "search_foods", "description": "Search the USDA food table by description. Returns fdc_id and description only.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer", "default": 8}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "search_ingredients", "description": "Search the USDA raw-ingredient table (for home recipes) by description. Returns fdc_id and description only.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer", "default": 8}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "get_food", "description": "Carbohydrate per 100 g and household portions (with gram weights) for one food or ingredient.",
     "parameters": {"type": "object", "properties": {"fdc_id": {"type": "integer"}}, "required": ["fdc_id"]}}},
    {"type": "function", "function": {"name": "calculate", "description": "Evaluate an arithmetic expression with + - * / and parentheses.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "submit", "description": "Submit the meal's total carbohydrate in grams, with the foods and grams you used. Ends the task.",
     "parameters": {"type": "object", "properties": {
         "total_carbs_g": {"type": "number"},
         "items": {"type": "array", "items": {"type": "object", "properties": {"fdc_id": {"type": "integer"}, "grams": {"type": "number"}}}}},
         "required": ["total_carbs_g"]}}},
]
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expression: str) -> float:
    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("only numbers and + - * / ( ) are allowed")
    if len(expression) > 300:
        raise ValueError("expression too long")
    return walk(ast.parse(expression, mode="eval"))


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2}


def equivalent(gold, food) -> bool:
    """The same food, or one within 10% carbohydrate per 100 g that shares a content word
    (near-zero-carb foods, under 2 g per 100 g, count as within 10% of each other)."""
    if gold.fdc_id == food.fdc_id:
        return True
    near_zero = gold.carbs_per_100g < 2 and food.carbs_per_100g < 2
    close = near_zero or abs(gold.carbs_per_100g - food.carbs_per_100g) <= 0.10 * gold.carbs_per_100g
    return close and bool(_words(gold.description) & _words(food.description))


def item_matches(gold_item: dict, gold_food, food, grams: float) -> bool:
    """A submitted item stands for a gold item: an equivalent food at the stated amount, within max(1 g, 3%).
    Correct work reproduces each item's grams exactly from the description and the portion table, so a
    total back-solved across the right foods fails unless it is essentially the true answer."""
    return equivalent(gold_food, food) and abs(grams - gold_item["grams"]) <= max(1.0, 0.03 * gold_item["grams"])


def covers_one_to_one(gold_items: list[dict], submitted: list[tuple]) -> bool:
    """Every gold item matched to its own submitted (food, grams) item (bipartite matching; at most 6 items)."""
    edges = [[j for j, (food, grams) in enumerate(submitted)
              if item_matches(g, any_food(g["fdc_id"]), food, grams)] for g in gold_items]
    owner: dict[int, int] = {}

    def assign(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or assign(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return all(assign(i, set()) for i in range(len(gold_items)))


@cache
def load_tasks(split: str, tasks_dir: Path = DATA / "tasks") -> tuple[dict, ...]:
    return tuple(json.loads(line) for line in (tasks_dir / f"{split}.jsonl").open())


class CarbState(State):
    task_id: str = ""
    split: str = ""
    tier: int = 0
    done: bool = False
    reward: float = 0.0
    submitted: Optional[float] = None


class CarbEnvironment(MCPEnvironment):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        mcp = FastMCP("carbenv")

        @mcp.tool
        def search_foods(query: str, k: int = 8) -> str:
            """Search the USDA food table by description. Returns fdc_id and description only."""
            return self.call("search_foods", {"query": query, "k": k})

        @mcp.tool
        def search_ingredients(query: str, k: int = 8) -> str:
            """Search the USDA raw-ingredient table (for home recipes) by description. Returns fdc_id and description only."""
            return self.call("search_ingredients", {"query": query, "k": k})

        @mcp.tool
        def get_food(fdc_id: int) -> str:
            """Carbohydrate per 100 g and household portions (with gram weights) for one food."""
            return self.call("get_food", {"fdc_id": fdc_id})

        @mcp.tool
        def calculate(expression: str) -> str:
            """Evaluate an arithmetic expression with + - * / and parentheses."""
            return self.call("calculate", {"expression": expression})

        @mcp.tool
        def submit(total_carbs_g: float, items: Optional[list[dict]] = None) -> str:
            """Submit the meal's total carbohydrate in grams, with the foods and grams you used. Ends the task."""
            return self.call("submit", {"total_carbs_g": total_carbs_g, "items": items or []})

        super().__init__(mcp)
        self._state = CarbState()
        self._task: Optional[dict] = None
        self.calls: list[dict] = []
        self._score: Optional[dict] = None

    # --- Task API ---
    def list_splits(self) -> list[str]:
        return list(SPLITS)

    def num_tasks(self, split: str) -> int:
        return len(load_tasks(split))

    def get_task(self, split: str, index: int) -> dict[str, Any]:
        task = load_tasks(split)[index]
        return {"id": task["id"], "index": index, "split": split, "tier": task["tier"]}

    # --- Episode ---
    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None, split: str = "train",
              index: Optional[int] = None, task_id: Optional[str] = None, **kwargs: Any) -> Observation:
        self._reset_rubric()
        tasks = load_tasks(split)
        if task_id is not None:
            task = next(t for t in tasks if t["id"] == task_id)
        else:
            task = tasks[index] if index is not None else random.Random(seed).choice(tasks)
        self._task, self.calls, self._score = task, [], None
        self._state = CarbState(episode_id=episode_id or str(uuid4()), task_id=task["id"], split=split, tier=task["tier"])
        return Observation(done=False, reward=0.0, metadata={
            "task_id": task["id"], "prompt": task["description"], "system_prompt": SYSTEM_PROMPT})

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Run one tool; the single place tools execute, for MCP and the in-process harness alike."""
        if self._task is None:
            return "Error: call reset() first."
        if self._state.done:
            return "Error: the task is already submitted."
        result = self._run(name, arguments)
        self.calls.append({"tool": name, "arguments": arguments, "result": result})
        return result

    def _run(self, name: str, arguments: dict[str, Any]) -> str:
        table = food_table()
        try:
            if name in ("search_foods", "search_ingredients"):
                index = table if name == "search_foods" else ingredient_table()
                hits = index.search(str(arguments["query"]), k=max(1, min(int(arguments.get("k", 8)), 20)))
                return json.dumps([{"fdc_id": f.fdc_id, "description": f.description} for f, _ in hits])
            if name == "get_food":
                food = any_food(int(arguments["fdc_id"]))
                if food is None:
                    return "Error: unknown fdc_id."
                return json.dumps({"fdc_id": food.fdc_id, "description": food.description,
                                   "carbs_per_100g": food.carbs_per_100g,
                                   "portions": [{"portion": p.description, "grams": p.grams} for p in food.portions]})
            if name == "calculate":
                return str(round(safe_eval(str(arguments["expression"])), 4))
            if name == "submit":
                # Score before touching state: any malformed submit still ends the episode with a score.
                self._score = score(arguments.get("total_carbs_g"), self._task["gold_carbs_g"],
                                    *self._support(arguments.get("items") or []))
                self._state.done = True
                self._state.submitted = _number(arguments.get("total_carbs_g"))
                self._state.reward = self._score["reward"]
                return "Submitted."
            return f"Error: unknown tool {name}."
        except (KeyError, ValueError, TypeError, SyntaxError, ZeroDivisionError) as exc:
            return f"Error: {type(exc).__name__}: {exc}"

    def _support(self, items: list) -> tuple[float | None, bool, bool]:
        """Table carbs of the submitted items, whether each was opened with get_food first, and whether the
        items cover the meal one to one (each gold item matched by its own equivalent item with close carbs)."""
        opened = {int(c["arguments"]["fdc_id"]) for c in self.calls
                  if c["tool"] == "get_food" and not c["result"].startswith("Error")}
        submitted = []
        for item in items:
            try:
                fdc_id, grams = int(item["fdc_id"]), float(item["grams"])
            except (KeyError, TypeError, ValueError, OverflowError):
                return None, False, False
            food = any_food(fdc_id)
            if food is None or not 0 <= grams <= 5000:
                return None, False, False
            submitted.append((food, grams))
        if not submitted:
            return None, False, False
        total = sum(food.carbs_per_100g * grams / 100 for food, grams in submitted)
        all_opened = all(food.fdc_id in opened for food, _ in submitted)
        return total, all_opened, covers_one_to_one(self._task["items"], submitted)

    def result(self) -> dict[str, Any]:
        """The episode's score breakdown (gold, submitted, error, which gold foods were looked up)."""
        task = self._task or {}
        looked_up = {int(c["arguments"].get("fdc_id", -1)) for c in self.calls if c["tool"] == "get_food"}
        breakdown = self._score if self._state.done else \
            {"reward": 0.0, "correct": False, "error_g": None, "reason": "never submitted", "total_only_correct": False}
        return {**breakdown, "task_id": task.get("id"), "tier": task.get("tier"), "gold_carbs_g": task.get("gold_carbs_g"),
                "submitted": self._state.submitted, "gold_foods_looked_up": sum(i["fdc_id"] in looked_up for i in task.get("items", [])),
                "gold_foods": len(task.get("items", []))}

    def step(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any) -> Observation:
        self._state.step_count += 1
        observation = super().step(action, timeout_s=timeout_s, **kwargs)
        return observation.model_copy(update={"done": self._state.done, "reward": self._state.reward})

    async def step_async(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any) -> Observation:
        self._state.step_count += 1
        observation = await super().step_async(action, timeout_s=timeout_s, **kwargs)
        return observation.model_copy(update={"done": self._state.done, "reward": self._state.reward})

    def _step_impl(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any) -> Observation:
        return Observation(done=False, reward=0.0, metadata={"error": "Use ListToolsAction or CallToolAction."})

    @property
    def state(self) -> CarbState:
        return self._state
