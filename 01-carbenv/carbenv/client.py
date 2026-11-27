"""Client for a running CarbEnv server over OpenEnv's WebSocket session (state persists across calls).

Plain REST /reset and /step create a fresh environment per request, so use this client (or any
WebSocket session) for an episode:

    >>> from carbenv.client import CarbEnvClient
    >>> async with CarbEnvClient(base_url="http://localhost:8000") as env:
    ...     result = await env.reset(split="core", index=0)
    ...     print(result.observation.metadata["prompt"])
"""

from openenv.core.mcp_client import MCPToolClient


class CarbEnvClient(MCPToolClient):
    """`MCPToolClient` provides reset, list_tools and call_tool over one WebSocket session."""
