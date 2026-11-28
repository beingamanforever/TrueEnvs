# 01 · CarbEnv: carb counting you can check

People on insulin estimate the carbohydrate in every meal, and a bad estimate means a dangerous high or low.
Chat models guess a total. A dietitian looks each food up: name it, weigh it, read its carbohydrate per 100 g, add up.
CarbEnv turns that lookup into an RL environment whose reward checks the work, not just the number.

[![Watch CarbEnv in 30 seconds](assets/cover.png)](assets/carbenv.mp4)

![CarbEnv data engine](assets/pipeline.png)

> **Decision support, not dosing advice.** Agreement with food tables is not better glucose control; only a study with people can show that.

## The environment

| | |
|---|---|
| **Task** | A real eating occasion from the US NHANES / WWEIA survey: "Lunch: 225 g of lentil curry; 340 g of soup, vegetable, canned." |
| **Tools** | `search_foods`, `search_ingredients`, `get_food` (carbs per 100 g and household portions), `calculate`, `submit`. No tool returns a meal total. |
| **Label** | Recomputed exactly from USDA FNDDS 2021-2023 as carbs per 100 g × grams, never from a model. |
| **Reward** | 1 only if every food in the meal has a matching submitted item, those items add up to the total, and the total is within 7.5 g. |
| **Splits** | `core` (150 held-out meals, frozen before training), `core_hi` (Hindi), `core_enin` (Indian English), `core_bn`, `core_te`, `core_mr`, `core_ml`, `core_kn`, `core_gu`, `core_pa` (seven more Indian languages), `dev`, `train`. |

## Results

Pass@1 (%) on the held-out core. English is the mean of three runs at temperature 0.8.

| Model | English | Hindi | Indian English |
|---|---|---|---|
| Claude Opus 5.5 | 100.0 | 96.6 | 96.7 |
| GPT-6.2 Sol | 100.0 | 95.7 | 96.7 |
| Kimi K3.1 Pro | 96.7 | 93.1 | 95.1 |
| Qwen3.5-9B | 94.0 | 81.0 | 78.9 |
| Qwen3.5-4B | 54.9 | 44.8 | 51.2 |
| **Qwen3.5-4B + CarbEnv SFT** | **96.0** | **89.7** | **92.7** |

The 4B model learned the lookup from 37,497 tool-calling steps that strong models took in CarbEnv and that replay to the same reward on a fresh environment.
On seven more Indian languages it scores 79.8 (Bengali), 82.1 (Telugu), 79.8 (Marathi), 78.4 (Malayalam), 66.4 (Kannada), 84.5 (Gujarati) and 84.6 (Punjabi), 11 to 16 points above a model trained without them.
Most of the gain is the model opening every food before it adds up:

![Why episodes fail, base vs trained](assets/failures.png)

## Quickstart

```bash
uv sync
sh scripts/fetch_data.sh                # public-domain USDA and CDC files into data/raw/ (task splits ship in data/tasks/)
uv run python -m carbenv.server.app     # OpenEnv server on :8000 (MCP tools at /mcp, episodes over WebSocket)
```

Score any OpenAI-compatible model with the text protocol the released model was trained on:

```bash
OPENAI_BASE_URL=... OPENAI_API_KEY=... uv run python play.py MODEL core_hi 20
```

Or drive an episode yourself:

```python
from carbenv.client import CarbEnvClient

async with CarbEnvClient(base_url="http://localhost:8000") as env:
    obs = await env.reset(split="core", index=0)
    print(obs.observation.metadata["prompt"])
    print(await env.call_tool("search_foods", query="lentil curry", k=3))
```

## How the data was made

1. **Tasks.** `carbenv/tasks.py` turns survey meals into tasks and labels them from the food table; the core is frozen (hash in `data/tasks/CORE_SHA256`) and decontaminated by text.
2. **Experience.** Strong models act in the environment through `carbenv/harness.py`; only episodes that replay to the same reward become training data (`carbenv/build_training.py`).
3. **Localization.** Adaption's Adaptive Data translates meals; `carbenv/localize.py` keeps a row only if its numbers, units, script and foods are unchanged, then an LLM screen checks meaning. Labels always come from the English source.
4. **Training.** AutoScientist on Adaption fine-tuned Qwen3.5-4B with LoRA (r 16, 2 epochs, completions only).

Seven Hindi test rows swap in a regional food (for example cheese as paneer); they are listed in `data/tasks/core_food_swaps.txt` and change every model's Hindi score by at most 3.4 points, with no change in ranking.

## Layout

```
carbenv/          environment, reward, food tables, harness, data builders
carbenv/server/   OpenEnv server (create_app over an MCPEnvironment)
data/tasks/       frozen test splits and their hashes
scripts/          data download, adapter merge
tests/            31 tests, including an oracle that scores 1 on every core task
play.py           run a model on any split
Dockerfile        the Hugging Face Space image
```

## Limits

- Meals and food tables are from the US. Indian dishes are the 34 in FNDDS (dal, roti, idli, dosa, biryani and more).
- The score measures agreement with food tables, not glucose outcomes.

Two-page report: [assets/report.pdf](assets/report.pdf).
Data: NHANES / WWEIA (CDC NCHS, public domain), USDA FNDDS 2021-2023 and SR Legacy (CC0).
