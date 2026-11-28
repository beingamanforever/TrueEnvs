"""Run a model on CarbEnv with the text protocol the released model was trained on.

Usage: python play.py MODEL [SPLIT] [N]   (any OpenAI-compatible server: OPENAI_BASE_URL, OPENAI_API_KEY)
Splits: core (English), core_hi (Hindi), core_enin (Indian English), core_bn, core_te, core_mr, core_ml, core_kn, core_gu, core_pa, dev, train.
"""

import sys

from openai import OpenAI

from carbenv.server.carb_environment import CarbEnvironment, load_tasks
from carbenv.textformat import parse_calls, render_prompt


def episode(client: OpenAI, model: str, split: str, index: int) -> dict:
    env = CarbEnvironment()
    meal = env.reset(split=split, index=index).metadata["prompt"]
    history = []
    for _ in range(12):
        reply = client.chat.completions.create(model=model, messages=[{"role": "user", "content": render_prompt(meal, history)}],
                                               max_tokens=4096, temperature=0.8,
                                               extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        calls = parse_calls(reply.choices[0].message.content)
        results = [(name, env.call(name, arguments)) for name, arguments in calls] or [("error", "No <call> found. Reply only with <call> lines.")]
        history.append({"calls": calls, "results": results})
        if env.state.done:
            break
    return env.result()


if __name__ == "__main__":
    model, split = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "core"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else len(load_tasks(split))
    client = OpenAI()
    results = [episode(client, model, split, i) for i in range(n)]
    print(f"{split}: pass@1 {sum(r['correct'] for r in results) / n:.3f} over {n} meals")
