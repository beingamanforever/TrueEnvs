"""FastAPI server for CarbEnv (POST /mcp for tools, the OpenEnv HTTP and WebSocket API for episodes)."""

import os

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation

from carbenv.server.carb_environment import CarbEnvironment

app = create_app(CarbEnvironment, CallToolAction, CallToolObservation, env_name="carbenv",
                 max_concurrent_envs=int(os.environ.get("MAX_CONCURRENT_ENVS", "64")))


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
