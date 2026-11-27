"""A real client round trip: start the server, run the oracle over OpenEnv's WebSocket MCP client."""

import asyncio
import socket
import subprocess
import sys
import time

import httpx
from openenv.core.env_server.mcp_types import CallToolAction

from carbenv.client import CarbEnvClient
from carbenv.server.carb_environment import load_tasks


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_websocket_round_trip_scores_the_oracle():
    port = _free_port()
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "carbenv.server.app:app", "--port", str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        task = load_tasks("core")[0]

        async def episode():
            async with CarbEnvClient(base_url=f"http://127.0.0.1:{port}") as env:
                await env.reset(split="core", index=0)
                tools = {t.name for t in await env.list_tools()}
                assert {"search_foods", "get_food", "calculate", "submit"} <= tools
                for item in task["items"]:
                    await env.call_tool("get_food", fdc_id=item["fdc_id"])
                # A raw step returns the observation the env scored, with its reward and done flag.
                return await env.step(CallToolAction(tool_name="submit", arguments={
                    "total_carbs_g": task["gold_carbs_g"],
                    "items": [{"fdc_id": i["fdc_id"], "grams": i["grams"]} for i in task["items"]]}))

        result = asyncio.run(episode())
        assert result.done and result.reward == 1.0
    finally:
        server.terminate()
        server.wait(timeout=10)
