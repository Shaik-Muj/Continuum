"""
HTTP client for the Continuum API, used by the MCP server.

Logs in with CONTINUUM_EMAIL and CONTINUUM_PASSWORD (from the environment
or mcp-server/.env), sends the access token on every request, and logs in
again when the API rejects an expired token.
"""

import os
from pathlib import Path

import requests
from dotenv import load_dotenv


load_dotenv(Path(__file__).with_name(".env"))

BASE_URL = os.environ.get("CONTINUUM_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_SECONDS = 60

_token: str | None = None


def _detail(response):
    """
    Returns the API's error detail, or the start of the raw body.
    """
    try:
        return response.json().get("detail", response.text[:200])
    except ValueError:
        return response.text[:200]


def _send(method: str, path: str, **kwargs):
    """
    Sends one HTTP request to the API.
    """
    try:
        return requests.request(
            method,
            f"{BASE_URL}{path}",
            timeout=TIMEOUT_SECONDS,
            **kwargs
        )
    except requests.ConnectionError:
        raise RuntimeError(
            f"Can't reach the Continuum API at {BASE_URL}. Is it running?"
        ) from None


def _login() -> str:
    """
    Logs in and returns a new access token.
    """
    email = os.environ.get("CONTINUUM_EMAIL")
    password = os.environ.get("CONTINUUM_PASSWORD")

    if not email or not password:
        raise RuntimeError(
            "Set CONTINUUM_EMAIL and CONTINUUM_PASSWORD in mcp-server/.env "
            "(or in the MCP server's environment) to log in to Continuum."
        )

    response = _send(
        "POST",
        "/login",
        data={"username": email, "password": password}
    )

    if not response.ok:
        raise RuntimeError(
            f"Continuum login failed ({response.status_code}): {_detail(response)}"
        )

    return response.json()["access_token"]


def _request(method: str, path: str, **kwargs):
    """
    Sends an authenticated request, logging in first if needed.
    """
    global _token

    if _token is None:
        _token = _login()

    response = _send(
        method,
        path,
        headers={"Authorization": f"Bearer {_token}"},
        **kwargs
    )

    # Tokens expire (30 minutes by default). The API rejected this request
    # without acting on it, so log in again and retry once.
    if response.status_code == 401:
        _token = _login()

        response = _send(
            method,
            path,
            headers={"Authorization": f"Bearer {_token}"},
            **kwargs
        )

    return _handle_response(response)


def _handle_response(response):
    """
    Returns a consistent response for both success and failure.
    """
    if response.ok:
        return response.json()

    return {
        "status_code": response.status_code,
        "error": _detail(response)
    }


def store_memory(content: str, source: str):
    return _request(
        "POST",
        "/memory",
        json={
            "content": content,
            "source": source
        }
    )


def search_memory(query: str):
    return _request(
        "GET",
        "/search",
        params={"q": query}
    )


def get_memories():
    return _request("GET", "/memory")


def get_memory(memory_id: int):
    return _request("GET", f"/memory/{memory_id}")


def delete_memory(memory_id: int):
    return _request("DELETE", f"/memory/{memory_id}")
