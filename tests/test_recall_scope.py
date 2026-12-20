"""Project scoping of recall: a live session never receives a recent turn of a
parallel session from another project, from either the foresight pack or the
per-turn memory_recall. Old history and unknown scope are served as before.
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from iai_mcp import foresight, recall_scope
from iai_mcp.capture import capture_turn
from iai_mcp.store import MemoryStore, flush_record_buffer

_HOOKS = Path(__file__).resolve().parents[1] / "src/iai_mcp/_deploy/hooks"
_HOOK = _HOOKS / "iai-mcp-per-turn-recall.sh"

_TEXT = "The hippocampus consolidates memories during sleep."
_CUE = "How does the hippocampus consolidate memory in sleep?"


@dataclass
class _Rec:
    created_at: datetime
    provenance: list = field(default_factory=list)


def _rec(cwd, sid="other", age_sec=60):
    prov = [{"session_id": sid}]
    if cwd is not None:
        prov.append({"cwd": cwd})
    return _Rec(datetime.now(timezone.utc) - timedelta(seconds=age_sec), prov)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(foresight.FORESIGHT_MIN_COS_ENV, "0.45")
    monkeypatch.setenv(foresight.FORESIGHT_GOAL_WEIGHT_ENV, "0")
    monkeypatch.setenv("IAI_MCP_FORESIGHT_ASSISTANT_TAIL_OFF", "1")
    monkeypatch.delenv(recall_scope.SCOPE_WINDOW_ENV, raising=False)
    from iai_mcp import working_tier

    working_tier._reset()
    yield
    working_tier._reset()


# --- predicate ---------------------------------------------------------------

def test_recent_other_session_other_project_is_parallel():
    assert recall_scope.is_parallel_project_record(
        _rec("/p/other"), session_id="me", cwd="/p/mine",
    )


def test_same_project_is_served():
    assert not recall_scope.is_parallel_project_record(
        _rec("/p/mine"), session_id="me", cwd="/p/mine/",
    )


def test_own_session_is_served():
    assert not recall_scope.is_parallel_project_record(
        _rec("/p/other", sid="me"), session_id="me", cwd="/p/mine",
    )


def test_old_history_is_served():
    assert not recall_scope.is_parallel_project_record(
        _rec("/p/other", age_sec=7 * 3600), session_id="me", cwd="/p/mine",
    )


@pytest.mark.parametrize("asking_cwd", [None, "", "  "])
def test_unknown_asking_cwd_fails_open(asking_cwd):
    assert not recall_scope.is_parallel_project_record(
        _rec("/p/other"), session_id="me", cwd=asking_cwd,
    )


def test_unknown_record_cwd_fails_open():
    assert not recall_scope.is_parallel_project_record(
        _rec(None), session_id="me", cwd="/p/mine",
    )


def test_window_zero_disables(monkeypatch):
    monkeypatch.setenv(recall_scope.SCOPE_WINDOW_ENV, "0")
    assert not recall_scope.is_parallel_project_record(
        _rec("/p/other"), session_id="me", cwd="/p/mine",
    )


def test_garbage_window_falls_back_to_default(monkeypatch):
    monkeypatch.setenv(recall_scope.SCOPE_WINDOW_ENV, "soon")
    assert recall_scope.scope_window_sec() == recall_scope.SCOPE_WINDOW_DEFAULT_SEC


# --- foresight pack ----------------------------------------------------------

def _seed(store, cwd, *, session="past", ts=None):
    capture_turn(
        store, cue="", text=_TEXT, tier="episodic", session_id=session,
        role="user", ts=ts,
        provenance_extra={"cwd": cwd} if cwd else None,
    )
    flush_record_buffer(store)


def _live_turn(store, cwd):
    capture_turn(
        store, cue="", text=_CUE, tier="episodic", session_id="today",
        role="user", live_turn=True,
        provenance_extra={"cwd": cwd} if cwd else None,
    )
    flush_record_buffer(store)
    pack = foresight.pack_path(store, "today")
    return pack.read_text(encoding="utf-8") if pack.exists() else ""


def test_pack_withholds_recent_turn_of_parallel_project(tmp_path):
    store = MemoryStore(path=tmp_path)
    _seed(store, "/p/other")
    assert "hippocampus consolidates" not in _live_turn(store, "/p/mine")


def test_pack_serves_same_project_turn(tmp_path):
    store = MemoryStore(path=tmp_path)
    _seed(store, "/p/mine")
    assert "hippocampus consolidates" in _live_turn(store, "/p/mine")


def test_pack_serves_old_other_project_turn(tmp_path):
    store = MemoryStore(path=tmp_path)
    old = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
    _seed(store, "/p/other", ts=old)
    assert "hippocampus consolidates" in _live_turn(store, "/p/mine")


def test_pack_unscoped_when_cwd_unknown(tmp_path):
    store = MemoryStore(path=tmp_path)
    _seed(store, "/p/other")
    assert "hippocampus consolidates" in _live_turn(store, None)


def test_refresh_report_counts_other_project_skips(tmp_path):
    store = MemoryStore(path=tmp_path)
    _seed(store, "/p/other")
    from iai_mcp.embed import embed_query, embedder_for_store

    report = foresight.refresh_pack(
        store, cue_text=_CUE,
        cue_embedding=embed_query(embedder_for_store(store), _CUE),
        session_id="today", cwd="/p/mine",
    )
    assert report["skipped_other_project"] >= 1
    assert report["packed"] == 0


def test_anchor_carries_cwd_to_the_refresh(tmp_path):
    store = MemoryStore(path=tmp_path)
    _seed(store, "/p/other")
    from iai_mcp.embed import embedder_for_store

    ts = datetime.now(timezone.utc).isoformat()
    store._foresight_anchor = (ts, _CUE, "today", "/p/mine")
    assert foresight.refresh_from_anchor(store, embedder_for_store(store))
    pack = foresight.pack_path(store, "today")
    assert not pack.exists() or "hippocampus consolidates" not in pack.read_text(
        encoding="utf-8"
    )

    store._foresight_anchor = (ts, _CUE, "today")  # legacy 3-tuple still works
    assert foresight.refresh_from_anchor(store, embedder_for_store(store))
    assert "hippocampus consolidates" in foresight.pack_path(store, "today").read_text(
        encoding="utf-8"
    )


# --- memory_recall -----------------------------------------------------------

def _recall(store, **scope):
    from iai_mcp import core

    store._build_exact_index_sync()
    resp = core.dispatch(store, "memory_recall", {
        "cue": _CUE, "session_id": "mcp-agent", "budget_tokens": 2000, **scope,
    })
    return [h["literal_surface"] for h in resp.get("hits", [])]


def test_memory_recall_withholds_parallel_project_turn(tmp_path):
    store = MemoryStore(path=tmp_path)
    _seed(store, "/p/other")
    assert any("hippocampus" in t for t in _recall(store))
    assert not any(
        "hippocampus" in t
        for t in _recall(store, scope_cwd="/p/mine", scope_session_id="me")
    )


def test_memory_recall_serves_same_project_turn(tmp_path):
    store = MemoryStore(path=tmp_path)
    _seed(store, "/p/mine")
    assert any(
        "hippocampus" in t
        for t in _recall(store, scope_cwd="/p/mine", scope_session_id="me")
    )


# --- per-turn hook sends the scope -------------------------------------------

class _Peer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.requests: list[dict] = []

    def __enter__(self):
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.path))
        self.server.listen(1)
        self.server.settimeout(5)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.thread.join(timeout=5)
        self.server.close()

    def _serve(self):
        try:
            conn, _ = self.server.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(5)
            buf = bytearray()
            while b"\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
            if buf:
                self.requests.append(json.loads(buf))
            conn.sendall(b'{"jsonrpc":"2.0","id":1,"result":{"hits":[]}}\n')


def _hook_request(payload: dict) -> dict:
    root = Path(tempfile.mkdtemp(prefix="iai-scope-", dir="/tmp"))
    try:
        (root / "store").mkdir()
        for name in (_HOOK.name, "_recall_render.py"):
            shutil.copyfile(_HOOKS / name, root / name)
        sock = root / "d.sock"
        env = {
            "HOME": str(root), "IAI_MCP_STORE": str(root / "store"),
            "IAI_DAEMON_SOCKET_PATH": str(sock),
            "PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin",
            "TMPDIR": str(root),
        }
        with _Peer(sock) as peer:
            subprocess.run(
                ["/bin/bash", str(root / _HOOK.name)],
                input=json.dumps(payload).encode(), env=env, cwd=str(root),
                capture_output=True, timeout=15,
            )
        assert peer.requests, "hook never reached the daemon socket"
        return peer.requests[0]["params"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_hook_sends_session_and_project_scope():
    params = _hook_request(
        {"session_id": "ses_me", "cwd": "/p/mine", "prompt": "what did we decide?"}
    )
    assert params["scope_session_id"] == "ses_me"
    assert params["scope_cwd"] == "/p/mine"
    assert "session_id" not in params, "must not steer the recall pipeline itself"


def test_hook_without_cwd_sends_no_scope():
    params = _hook_request({"prompt": "what did we decide?"})
    assert "scope_cwd" not in params
