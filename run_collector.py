"""Run only the gesture data collector (no game and no game camera pipeline)."""
import argparse
import os
import threading
import webbrowser

import uvicorn

parser = argparse.ArgumentParser(description="Elemental Wizard - Data Collector only")
parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
parser.add_argument("--no-browser", action="store_true")
args = parser.parse_args()

if not args.no_browser and args.host in {"127.0.0.1", "localhost"}:
    threading.Timer(1.0, lambda: webbrowser.open(f"http://{args.host}:{args.port}/")).start()

uvicorn.run("collector_app:app", app_dir="server", host=args.host, port=args.port, log_level="info")
