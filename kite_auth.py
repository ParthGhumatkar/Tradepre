"""
Kite Connect OAuth via local callback server (127.0.0.1:17380/callback).
CLI: python kite_auth.py
Code: from kite_auth import get_kite_client
"""

from __future__ import annotations

import errno
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv, set_key

import config
from utils import setup_logger

logger = setup_logger("kite_auth")

_CALLBACK_HOST = config.KITE_CALLBACK_HOST
_CALLBACK_PORT = config.KITE_CALLBACK_PORT
_CALLBACK_PATH = "/callback"
_OAUTH_WAIT_SECONDS = config.KITE_OAUTH_WAIT_SECONDS

_HTML_SUCCESS = (
    b"<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>Kite</title></head>"
    b"<body><p>Login successful. You can close this tab.</p></body></html>"
)


def _port_in_use(exc: OSError) -> bool:
    """Return True if bind failed because the TCP port is already taken."""
    if exc.errno == errno.EADDRINUSE:
        return True
    if getattr(exc, "winerror", None) == 10048:  # WSAEADDRINUSE
        return True
    return False


def _mask_token(token: str) -> str:
    """Return a short masked form of a secret token for safe logging."""
    if not token:
        return "*****"
    prefix = token[:6] if len(token) >= 6 else token
    return f"{prefix}*****"


def run_oauth_login() -> str:
    """
    Full OAuth flow: local server, browser, session exchange, persist token.
    Returns the new access_token.
    """
    load_dotenv(config.ENV_PATH, override=True)
    api_key = os.getenv("KITE_API_KEY", "").strip()
    api_secret = os.getenv("KITE_API_SECRET", "").strip()
    if not api_key or not api_secret:
        logger.error("KITE_API_KEY and KITE_API_SECRET must be set in .env.")
        sys.exit(1)

    try:
        from kiteconnect import KiteConnect
    except ImportError:
        logger.error("Install kiteconnect: pip install kiteconnect")
        raise

    kite = KiteConnect(api_key=api_key)
    login_url = kite.login_url()

    token_holder: dict[str, str | None] = {"request_token": None}
    received = threading.Event()

    class CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != _CALLBACK_PATH:
                self.send_error(404, "Not Found")
                return

            qs = parse_qs(parsed.query)
            rt_list = qs.get("request_token", [])
            rt = rt_list[0] if rt_list else None
            if rt:
                token_holder["request_token"] = rt

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(_HTML_SUCCESS)))
            self.end_headers()
            self.wfile.write(_HTML_SUCCESS)

            received.set()
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    try:
        httpd = HTTPServer((_CALLBACK_HOST, _CALLBACK_PORT), CallbackHandler)
    except OSError as e:
        if _port_in_use(e):
            msg = (
                f"Port {_CALLBACK_PORT} is already in use. Stop the other process "
                "using this port, or change your Kite app redirect URL and this "
                "script to use a free port."
            )
            logger.error(msg)
            sys.exit(1)
        raise

    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    webbrowser.open(login_url)

    if not received.wait(timeout=_OAUTH_WAIT_SECONDS):
        logger.error(
            "No OAuth callback received within %s seconds.", _OAUTH_WAIT_SECONDS
        )
        try:
            httpd.shutdown()
        except Exception:
            pass
        server_thread.join(timeout=5.0)
        sys.exit(1)

    request_token = token_holder["request_token"]
    if not request_token:
        logger.error(
            "Callback reached but request_token was missing from the URL.",
        )
        try:
            httpd.shutdown()
        except Exception:
            pass
        server_thread.join(timeout=5.0)
        sys.exit(1)

    server_thread.join(timeout=10.0)

    data = kite.generate_session(request_token, api_secret=api_secret)
    access_token = data["access_token"]

    set_key(str(config.ENV_PATH), "KITE_ACCESS_TOKEN", access_token, quote_mode="always")
    os.environ["KITE_ACCESS_TOKEN"] = access_token

    logger.info(
        "Success: access token saved to .env (%s)", _mask_token(access_token)
    )
    return access_token


def get_kite_client():
    """
    Return an authenticated KiteConnect client.
    If the token in .env is missing or invalid (profile() fails), runs OAuth first.
    """
    load_dotenv(config.ENV_PATH, override=True)
    api_key = os.getenv("KITE_API_KEY", "").strip()
    api_secret = os.getenv("KITE_API_SECRET", "").strip()
    if not api_key or not api_secret:
        raise ValueError("KITE_API_KEY and KITE_API_SECRET must be set in .env")

    try:
        from kiteconnect import KiteConnect
    except ImportError:
        logger.error("Install kiteconnect: pip install kiteconnect")
        raise

    access_token = os.getenv("KITE_ACCESS_TOKEN", "").strip()
    placeholders = (
        "",
        "your_access_token_here",
        "your_access_token",
    )
    need_login = access_token in placeholders

    kite = KiteConnect(api_key=api_key)

    if not need_login:
        kite.set_access_token(access_token)
        try:
            kite.profile()
        except Exception:
            need_login = True

    if need_login:
        run_oauth_login()
        load_dotenv(config.ENV_PATH, override=True)
        access_token = os.getenv("KITE_ACCESS_TOKEN", "").strip()
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)

    return kite


if __name__ == "__main__":
    run_oauth_login()
