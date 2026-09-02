"""`hai-context` — run the proxy on :18701."""

from __future__ import annotations

import sys

import uvicorn

from hai_context.app import create_app
from hai_context.config import Config, ConfigError


def main() -> int:
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"hai-context: {exc}", file=sys.stderr)
        return 1
    uvicorn.run(create_app(config), host=config.host, port=config.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
