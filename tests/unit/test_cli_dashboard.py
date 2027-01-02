import sys
import os
import json
import tempfile
import urllib.error
import urllib.request
import threading
import time
import asyncio
from pathlib import Path
import pytest
from datetime import datetime, timezone

from kestrion.core.types import Event, EventType, AgentState, Checkpoint, RunStatus, new_id
from kestrion.store.sqlite_store import SQLiteCheckpointStore

# PYTHONPATH setup
ENV_EXTRA = {"PYTHONPATH": str(Path(__file__).parent.parent.parent / "src")}
CLI = [sys.executable, "-m", "kestrion.cli.main"]

def run_cli(*args, env_extra=None):
    import subprocess
    env = {**os.environ, **ENV_EXTRA, **(env_extra or {})}
    return subprocess.run(
        CLI + list(args),
        capture_output=True, text=True, env=env,
    )

def _make_store_with_runs(tmp_path, n_runs: int) -> str:
    """Create a temp SQLite store containing n_runs completed runs."""
    db_path = str(Path(tmp_path) / "many.db")
    store = SQLiteCheckpointStore(path=db_path)

    async def _populate():
        for i in range(n_runs):
            run_id = f"run_{i:03d}"
            state = AgentState(run_id=run_id, total_tokens=i)
            state.status = RunStatus.COMPLETED
            evt = Event.create(run_id=run_id, type=EventType.RUN_STARTED)
            seq = await store.append_event(evt)
            state.last_event_seq = seq
            await store.save(Checkpoint(
                checkpoint_id=new_id("ckpt"),
                run_id=run_id,
                state=state,
                created_at=datetime.now(timezone.utc),
                event_seq=seq,
            ))

    asyncio.run(_populate())
    return db_path


@pytest.fixture
def temp_db_with_run():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "test.db")
        store = SQLiteCheckpointStore(path=db_path)
        
        run_id = "test_run_123"
        state = AgentState(run_id=run_id, total_tokens=100, total_cost_usd=0.005)
        state.status = RunStatus.WAITING_ON_HUMAN
        state.scratch["_pending_approval"] = {
            "tool": "deploy",
            "role": "manager"
        }
        
        # Save start event
        evt_start = Event.create(run_id=run_id, type=EventType.RUN_STARTED)
        # Save message received event
        evt_msg = Event.create(run_id=run_id, type=EventType.MESSAGE_RECEIVED, payload={"content": "hello agent"})
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        loop.run_until_complete(store.append_event(evt_start))
        seq2 = loop.run_until_complete(store.append_event(evt_msg))
        
        state.last_event_seq = seq2
        checkpoint = Checkpoint(
            checkpoint_id=new_id("ckpt"),
            run_id=run_id,
            state=state,
            created_at=datetime.now(timezone.utc),
            event_seq=seq2
        )
        loop.run_until_complete(store.save(checkpoint))
        loop.close()
        
        yield db_path, run_id

def test_trace_command(temp_db_with_run):
    db_path, run_id = temp_db_with_run
    result = run_cli("trace", run_id, "--store", db_path)
    
    assert result.returncode == 0
    assert run_id in result.stdout
    assert "RUN_STARTED" in result.stdout
    assert "hello agent" in result.stdout

def test_dashboard_api(temp_db_with_run):
    db_path, run_id = temp_db_with_run
    
    from kestrion.cli.dashboard import DashboardHTTPHandler
    DashboardHTTPHandler.db_path = db_path
    
    from http.server import HTTPServer
    server = HTTPServer(("127.0.0.1", 0), DashboardHTTPHandler)
    port = server.server_port
    
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()
    
    time.sleep(0.5) # Let the server start
    
    try:
        # Test /api/runs (paginated envelope: {runs, total, limit, offset})
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs") as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert data["total"] == 1
            assert len(data["runs"]) == 1
            assert data["runs"][0]["run_id"] == run_id
            assert data["limit"] == 100
            assert data["offset"] == 0
            
        # Test /api/runs/<run_id>
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}") as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert data["run_id"] == run_id
            assert data["total_tokens"] == 100
            
        # Test /api/runs/<run_id>/events
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}/events") as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert len(data) == 2
            assert data[0]["type"] == "run_started"
            assert data[1]["type"] == "message_received"
            
        # Test POST /api/runs/<run_id>/approve
        req_data = json.dumps({"tool": "deploy", "role": "manager"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/runs/{run_id}/approve",
            data=req_data,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert data["success"] is True
            
        # Verify that state.scratch["_approved_tools"] was updated correctly
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}") as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert data["scratch"]["_approved_tools"]["deploy"] == ["manager"]

        # Verify that a HUMAN_INTERVENTION/approval_granted event was appended
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}/events") as res:
            assert res.status == 200
            events_data = json.loads(res.read().decode())
            assert len(events_data) == 4
            assert events_data[2]["type"] == "human_intervention"
            assert events_data[2]["payload"]["reason"] == "approval_granted"
            assert events_data[2]["payload"]["tool"] == "deploy"
            assert events_data[3]["type"] == "checkpoint_saved"
            
        # Test DELETE /api/runs/<run_id>
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/runs/{run_id}",
            method="DELETE"
        )
        with urllib.request.urlopen(req) as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert data["success"] is True
            
        # Test /api/ws_info
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ws_info") as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert "enabled" in data
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_ws_broadcaster(temp_db_with_run):
    db_path, run_id = temp_db_with_run

    from kestrion.cli.dashboard import DashboardBroadcaster, DashboardHTTPHandler
    from websockets.asyncio.client import connect

    broadcaster = DashboardBroadcaster(db_path=db_path, host="127.0.0.1", port=0)
    # Pick free port for ws
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        ws_port = s.getsockname()[1]

    broadcaster.port = ws_port
    started = broadcaster.start(timeout=3.0)
    assert started is True

    DashboardHTTPHandler.ws_info = {
        "enabled": True,
        "ws_port": ws_port,
        "ws_url": f"ws://127.0.0.1:{ws_port}",
    }

    async def client_receive():
        async with connect(f"ws://127.0.0.1:{ws_port}") as ws:
            m1 = await asyncio.wait_for(ws.recv(), timeout=2.0)
            data1 = json.loads(m1)
            assert data1["type"] == "connected"

            # Add a new event to db
            store = SQLiteCheckpointStore(path=db_path)
            evt = Event.create(run_id=run_id, type=EventType.TOOL_CALL_STARTED, payload={"tool": "calculator", "args": {"a": 1}})
            await store.append_event(evt)

            # Broadcaster should poll and broadcast
            received_event = False
            for _ in range(5):
                m = await asyncio.wait_for(ws.recv(), timeout=3.0)
                data = json.loads(m)
                if data.get("type") == "event":
                    assert data["data"]["run_id"] == run_id
                    assert data["data"]["type"] == "tool_call_started"
                    assert data["data"]["payload"]["tool"] == "calculator"
                    received_event = True
                    break
            assert received_event is True

    try:
        asyncio.run(client_receive())
    finally:
        broadcaster.stop()


def test_dashboard_api_pagination(tmp_path):
    db_path = _make_store_with_runs(tmp_path, n_runs=25)

    from kestrion.cli.dashboard import DashboardHTTPHandler
    DashboardHTTPHandler.db_path = db_path

    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(("127.0.0.1", 0), DashboardHTTPHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()
    time.sleep(0.2)

    try:
        # First page
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs?limit=10&offset=0") as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert data["total"] == 25
            assert len(data["runs"]) == 10
            assert data["limit"] == 10
            assert data["offset"] == 0

        # Last partial page
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs?limit=10&offset=20") as res:
            data = json.loads(res.read().decode())
            assert data["total"] == 25
            assert len(data["runs"]) == 5

        # Oversized limit is clamped server-side, not a 500
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs?limit=9999") as res:
            data = json.loads(res.read().decode())
            assert data["limit"] == 500
            assert len(data["runs"]) == 25

        # Non-integer params are a clean 400, not a 500
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs?limit=abc")
            raise AssertionError("expected HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_concurrent_requests(temp_db_with_run):
    """ThreadingHTTPServer must serve overlapping requests on separate threads."""
    db_path, _run_id = temp_db_with_run

    from kestrion.cli.dashboard import DashboardHTTPHandler
    DashboardHTTPHandler.db_path = db_path

    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(("127.0.0.1", 0), DashboardHTTPHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()
    time.sleep(0.2)

    statuses = []

    def hit():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs?limit=5") as res:
                statuses.append(res.status)
        except Exception as exc:  # noqa: BLE001
            statuses.append(exc)

    try:
        threads = [threading.Thread(target=hit) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert statuses.count(200) == 8
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_state_at_seq_routes(temp_db_with_run):
    """
    Regression test: dashboard.html requests /api/runs/<id>/state?seq=N
    (4 path segments), but the server only routed the legacy
    /state/seq?seq=N shape — the current shape 404'd. Both must route.
    """
    db_path, run_id = temp_db_with_run

    from kestrion.cli.dashboard import DashboardHTTPHandler
    DashboardHTTPHandler.db_path = db_path

    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(("127.0.0.1", 0), DashboardHTTPHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()
    time.sleep(0.2)

    try:
        # Current frontend shape
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}/state?seq=2") as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert data["run_id"] == run_id

        # Legacy shape still routes
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}/state/seq?seq=2") as res:
            assert res.status == 200
            data = json.loads(res.read().decode())
            assert data["run_id"] == run_id

        # events_up_to is inclusive (seq <= N), so a seq past the last
        # event legitimately returns the latest state. The 404 case is
        # "no events at or before seq" — e.g. seq=0.
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}/state?seq=0")
            raise AssertionError("expected HTTP 404")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
    finally:
        server.shutdown()
        server.server_close()

