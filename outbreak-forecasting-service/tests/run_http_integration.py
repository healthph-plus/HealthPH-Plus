"""Start an ephemeral local service, run the real Node checks, then stop it."""

import argparse
from pathlib import Path
import os
import shutil
import socket
import subprocess
import sys
import threading
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from healthph_forecasting.api import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default=shutil.which("node"))
    args = parser.parse_args()
    if not args.node:
        parser.error("Node.js 24 is required; pass --node /path/to/node")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(), log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            service_url = f"http://127.0.0.1:{port}"
            deadline = monotonic() + 30
            while True:
                try:
                    with urlopen(f"{service_url}/health/ready", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    if monotonic() > deadline or not thread.is_alive():
                        raise RuntimeError("Forecast service did not become ready") from None
                    sleep(0.05)
            result = subprocess.run(
                [args.node, "--test", str(Path(__file__).with_name("outbreak-client.test.mjs"))],
                env=dict(os.environ, HEALTHPH_TEST_REAL_SERVICE="1", HEALTHPH_OUTBREAK_URL=service_url),
                timeout=60,
            )
            return result.returncode
        finally:
            server.should_exit = True
            thread.join(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
