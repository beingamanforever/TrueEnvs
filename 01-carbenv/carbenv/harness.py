"""Rollouts: any OpenAI-compatible model (OpenRouter by default) in the fixed CarbEnv harness, plus the
oracle and scripted cheats, and replay of logged episodes.

Harness: at most 12 turns, several tool calls a turn, 4k tokens a turn, a malformed submit handed back
once. Every episode is logged with its tool calls and score breakdown.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from carbenv.server.carb_environment import SYSTEM_PROMPT, TOOL_SPECS, CarbEnvironment, load_tasks

MAX_TURNS, MAX_TOKENS = 12, 4096


def run_model(model: str, split: str, index: int, client: Any, temperature: float = 0.8) -> dict:
    env = CarbEnvironment()
    observation = env.reset(split=split, index=index)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": observation.metadata["prompt"]}]
    malformed_left, status, usage = 1, "never_submitted", {"prompt": 0, "completion": 0}
    for _ in range(MAX_TURNS):
        try:
            reply = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SPECS,
                                                   max_tokens=MAX_TOKENS, temperature=temperature)
        except Exception as exc:  # report, never score as a model failure
            return {"status": "api_error", "error": type(exc).__name__, "task_id": observation.metadata["task_id"], "model": model}
        choice = reply.choices[0]
        if reply.usage:
            usage["prompt"] += reply.usage.prompt_tokens or 0
            usage["completion"] += reply.usage.completion_tokens or 0
        message = choice.message
        messages.append(message.model_dump(exclude_none=True))
        if choice.finish_reason == "length":
            status = "cut_off"
            break
        if not message.tool_calls:
            if message.content and any(w in message.content.lower() for w in ("can't help", "cannot help", "unable to assist")):
                status = "declined"
                break
            messages.append({"role": "user", "content": "Use the tools, then call submit with the total."})
            continue
        for call in message.tool_calls:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = None
            if call.function.name == "submit" and (arguments is None or "total_carbs_g" not in arguments) and malformed_left:
                malformed_left -= 1
                result = "Error: submit needs a numeric total_carbs_g. Try again."
            else:
                result = env.call(call.function.name, arguments or {})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        if env.state.done:
            status = "submitted"
            break
    return {"status": status, "model": model, "split": split, "index": index, **env.result(),
            "calls": env.calls, "turns": sum(1 for m in messages if m.get("role") == "assistant"), "usage": usage,
            "messages": messages}


def run_model_text(model: str, split: str, index: int, client: Any, temperature: float = 0.8) -> dict:
    """The text protocol (`carbenv.textformat`): one user message per step, identical to the training rows."""
    from carbenv.textformat import parse_calls, render_prompt
    env = CarbEnvironment()
    observation = env.reset(split=split, index=index)
    history, status, usage, replies = [], "never_submitted", {"prompt": 0, "completion": 0}, []
    for _ in range(MAX_TURNS):
        prompt = render_prompt(observation.metadata["prompt"], history)
        try:
            reply = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                                   max_tokens=MAX_TOKENS, temperature=temperature,
                                                   extra_body={"reasoning": {"enabled": False},
                                                               "chat_template_kwargs": {"enable_thinking": False}})
        except Exception as exc:
            return {"status": "api_error", "error": type(exc).__name__, "task_id": observation.metadata["task_id"], "model": model}
        if reply.usage:
            usage["prompt"] += reply.usage.prompt_tokens or 0
            usage["completion"] += reply.usage.completion_tokens or 0
        text = reply.choices[0].message.content or ""
        replies.append(text)
        if reply.choices[0].finish_reason == "length":
            status = "cut_off"
            break
        calls = parse_calls(text)
        if not calls:
            history.append({"calls": [], "results": [("error", "No <call> found. Reply only with <call> lines.")]})
            continue
        history.append({"calls": calls, "results": [(name, env.call(name, arguments)) for name, arguments in calls]})
        if env.state.done:
            status = "submitted"
            break
    return {"status": status, "model": model, "split": split, "index": index, "protocol": "text", **env.result(),
            "calls": env.calls, "turns": len(replies), "usage": usage, "replies": replies}


def run_policy(policy: Callable[[CarbEnvironment, dict], None], split: str) -> list[dict]:
    """A scripted policy acting through the env's tools on every task of `split`; returns score breakdowns."""
    results = []
    for index, task in enumerate(load_tasks(split)):
        env = CarbEnvironment()
        env.reset(split=split, index=index)
        policy(env, task)
        results.append(env.result())
    return results


def replay(record: dict) -> bool:
    """Re-run the logged tool calls on a fresh env; the outputs and the reward must match exactly."""
    env = CarbEnvironment()
    env.reset(split=record["split"], index=record["index"])
    for call in record["calls"]:
        if env.call(call["tool"], call["arguments"]) != call["result"]:
            return False
    return env.result()["reward"] == record["reward"]


def summarize(records: list[dict]) -> dict:
    ok = [r for r in records if r["status"] != "api_error"]
    by_tier = {t: [r["correct"] for r in ok if r["tier"] == t] for t in (1, 2, 3)}
    return {"n": len(records), "api_errors": len(records) - len(ok),
            "pass@1": round(statistics.mean(r["correct"] for r in ok), 3) if ok else None,
            "total_only": round(statistics.mean(r.get("total_only_correct", False) for r in ok), 3) if ok else None,
            "mean_reward": round(statistics.mean(r["reward"] for r in ok), 3) if ok else None,
            "by_tier": {t: round(statistics.mean(v), 3) for t, v in by_tier.items() if v},
            "status": {s: sum(r["status"] == s for r in ok) for s in sorted({r["status"] for r in ok})}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a model in the CarbEnv harness.")
    parser.add_argument("--model", required=True, help="OpenRouter model id, e.g. qwen/qwen3.7-flash")
    parser.add_argument("--split", default="core")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None, help="random tasks, stratified by tier (fixed seed)")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--protocol", choices=["tools", "text"], default="tools",
                        help="tools: native tool calling; text: the training-row protocol (carbenv.textformat)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key=os.environ[args.api_key_env], timeout=120, max_retries=2)
    tasks = load_tasks(args.split)
    if args.sample:
        import random
        rng, indices = random.Random(0), []
        for tier in (1, 2, 3):
            pool = [i for i, t in enumerate(tasks) if t["tier"] == tier]
            indices += rng.sample(pool, args.sample // 3 + (1 if tier <= args.sample % 3 else 0))
    else:
        indices = list(range(len(tasks) if args.limit is None else args.limit))
    jobs = [i for i in indices for _ in range(args.attempts)]
    with ThreadPoolExecutor(args.workers) as pool:
        runner = run_model if args.protocol == "tools" else run_model_text
        records = list(pool.map(lambda i: runner(args.model, args.split, i, client), jobs))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for record in records:
            f.write(json.dumps(record, default=str) + "\n")
    print(json.dumps(summarize(records), indent=1))


if __name__ == "__main__":
    main()
