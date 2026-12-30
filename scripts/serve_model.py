"""Serve an exported model on this computer, to try the website before publishing.

Usage:  python -m scripts.serve_model --version v1
"""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from utils.config import resolve_path


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")  # as Hugging Face does
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    folder = resolve_path("build/web_model") / args.version
    if not (folder / "model.json").exists():
        raise SystemExit(f"No export in {folder}. Run scripts.export_web_model first.")
    print(f"http://localhost:{args.port} serves {folder}")
    ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=folder)).serve_forever()


if __name__ == "__main__":
    main()
