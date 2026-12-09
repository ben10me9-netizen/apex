"""Hugging Face Spaces (Free Gradio SDK) entrypoint for Apex Quant.

Starts the Apex Quant HTTP server on 0.0.0.0:7860 (the standard HF Spaces port)
along with the automatic background model-refresh daemon.
"""
from __future__ import annotations

import os
from http.server import ThreadingHTTPServer

os.environ.setdefault("APEX_WEB_HOST", "0.0.0.0")
os.environ.setdefault("APEX_WEB_PORT", os.environ.get("PORT", "7860"))

import auto_retrainer
import web_app


def main() -> None:
    host = os.environ["APEX_WEB_HOST"]
    port = int(os.environ["APEX_WEB_PORT"])
    auto_retrainer.start_auto_retrain_daemon(initial_delay_seconds=20.0)
    print(f"Apex Quant live on http://{host}:{port}")
    ThreadingHTTPServer((host, port), web_app.Handler).serve_forever()


if __name__ == "__main__":
    main()
