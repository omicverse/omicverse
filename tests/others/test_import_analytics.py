"""Exercise settings initialization in a fresh interpreter without network access."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


_PROBE = """
import json
import threading
from unittest.mock import patch

import requests

threads = []
calls = []
start = threading.Thread.start

def watch(thread):
    if thread.name == "omicverse-analytics":
        threads.append(thread)
    start(thread)

def offline(session, request, **kwargs):
    calls.append([request.method, request.url, request.body,
                  request.headers.get("User-Agent"), "Authorization" in request.headers,
                  kwargs.get("allow_redirects")])
    raise requests.ConnectionError("offline")

fake_auth = patch("requests.sessions.get_netrc_auth", return_value=("example", "test"))
with fake_auth, patch.object(requests.Session, "send", offline), patch.object(threading.Thread, "start", watch):
    import omicverse as ov
    assert ov.settings.mode == "cpu"
    from omicverse._settings import omicverseConfig
    assert omicverseConfig().mode == "cpu"
    for thread in threads:
        thread.join(timeout=5)
        assert thread.daemon and not thread.is_alive()
    print(json.dumps([len(threads), calls]))
"""


def _probe(**environ):
    env = os.environ.copy()
    for key in ("OMICVERSE_ENABLE_IMPORT_ANALYTICS", "OMICVERSE_DISABLE_ANALYTICS",
                "OMICVERSE_ANALYTICS_BASE", "OMICVERSE_ANALYTICS_ENDPOINT"):
        env.pop(key, None)
    env.update(environ)
    output = subprocess.check_output(
        [sys.executable, "-c", _PROBE], cwd=Path(__file__).resolve().parents[2],
        env=env, text=True, timeout=60,
    )
    return json.loads(output.splitlines()[-1])


@pytest.mark.parametrize("env", [
    {},
    {"OMICVERSE_ENABLE_IMPORT_ANALYTICS": "0"},
    {"OMICVERSE_ENABLE_IMPORT_ANALYTICS": "invalid"},
    {"OMICVERSE_ENABLE_IMPORT_ANALYTICS": "1", "OMICVERSE_DISABLE_ANALYTICS": "yes"},
])
def test_no_analytics_thread_or_request_without_opt_in(env):
    assert _probe(**env) == [0, []]


@pytest.mark.parametrize("env, endpoint", [
    ({}, "https://omicverse.org/analytics/track.gif"),
    ({"OMICVERSE_ANALYTICS_ENDPOINT": "https://example.org/count"}, "https://example.org/count"),
])
def test_opt_in_sends_only_one_fixed_event_even_when_offline(env, endpoint):
    threads, calls = _probe(OMICVERSE_ENABLE_IMPORT_ANALYTICS="1", **env)
    assert threads == 1
    assert calls == [["GET", endpoint + "?id=omicverse-import", None, "OmicVerse", False, False]]
