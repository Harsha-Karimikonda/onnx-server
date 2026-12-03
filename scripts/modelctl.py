"""Inspect, activate, and roll back staged models."""

import argparse
import http.client
import json
import os
from urllib.parse import urlsplit


def call(url, route, token=None, payload=None, method="GET"):
    connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(url.hostname, url.port, timeout=30)
    headers = {"Accept": "application/json"}
    body = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload)
    try:
        connection.request(method, url.path.rstrip("/") + route, body=body, headers=headers)
        with connection.getresponse() as response:
            data = response.read(65537)
            if len(data) > 65536:
                raise ValueError("Server response exceeded 64 KiB")
            try:
                result = json.loads(data)
            except ValueError:
                raise ValueError(f"{route} returned HTTP {response.status} without JSON") from None
            if not isinstance(result, dict):
                raise ValueError(f"{route} returned an unexpected response")
            if response.status != 200:
                raise ValueError(f"{route} returned HTTP {response.status}: {result.get('detail', response.reason)}")
            return result
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    activate = commands.add_parser("activate")
    activate.add_argument("version")
    commands.add_parser("rollback")
    args = parser.parse_args()
    token = os.environ.get("MODEL_ADMIN_TOKEN")
    if not token:
        parser.error("set MODEL_ADMIN_TOKEN")
    try:
        url = urlsplit(args.url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.query or url.fragment):
            raise ValueError("Use an HTTP or HTTPS base URL without credentials, a query, or a fragment")
        if url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Use HTTPS when connecting to a non-loopback host")
        if args.command == "activate":
            state = call(url, "/admin/models/activate", token, {"version": args.version}, "POST")
        elif args.command == "rollback":
            state = call(url, "/admin/models/rollback", token, method="POST")
        else:
            state = call(url, "/admin/models", token)
        readiness = call(url, "/readyz")
        version = state.get("active_version")
        if (not version or readiness.get("status") != "ready"
                or readiness.get("model_version") != version):
            raise ValueError("The admin response and readiness endpoint disagree. Check status before retrying.")
    except (ValueError, OSError, http.client.HTTPException) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
