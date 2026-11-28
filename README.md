# TrueEnvs

**RL environments whose rewards check the work.**

Each environment in TrueEnvs is built on public records with exact answers, and its reward verifies how the agent got there, not only what it said.
Every project is end to end: the environment, the data it produced, a model trained on that data, and honest results.

Code lives here. Environments, datasets and models live on 🤗 [huggingface.co/TrueEnvs](https://huggingface.co/TrueEnvs).

## Projects

| # | Project | What it is | Explore |
|---|---|---|---|
| **01** | **[CarbEnv](01-carbenv)** | Count the carbohydrate in a real meal the way a dietitian does: look each food up, weigh it, add up. A 4B model trained on verified steps goes from 54.9% to 96.0% in English, within four points of the best frontier models, and learns the same lookup in Hindi, Indian English and seven more Indian languages. | [Code](01-carbenv) · [Dataset](https://huggingface.co/datasets/TrueEnvs/carbenv) · [Model](https://huggingface.co/TrueEnvs/carbenv-qwen3.5-4b) · [Video](01-carbenv/assets/carbenv.mp4) |

## What every project follows

- **Exact labels.** Answers are computed from public records, never from a model.
- **Rewards that check the work.** A right number reached the wrong way scores 0.
- **Frozen, decontaminated test sets.** Hashed before any training.
- **Replayable experience.** Training data is only the episodes that reach the same reward again on a fresh environment.
- **Honest limits.** Each project says what its score does not measure.

## Layout

```
TrueEnvs/
├── 01-carbenv/     environment, data builders, tests, Space image, results
└── LICENSE         MIT for code; each project lists its data licences
```

## Citation

```bibtex
@misc{trueenvs,
  author = {Behera, Aman},
  title  = {TrueEnvs: RL Environments Whose Rewards Check the Work},
  year   = {2026},
  url    = {https://github.com/beingamanforever/TrueEnvs}
}
```
