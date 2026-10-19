"""Telling a running engine's code from the checkout's, and replacing it only while idle."""
import fcntl
import io
import json
import os
import shutil
import subprocess
import urllib.error
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from local_assets_engine import cli
from local_assets_engine.fingerprint import code_fingerprint
from local_assets_engine.jobs import JobStore, now_iso
from local_assets_engine.paths import ROOT
from local_assets_engine.recipes.base import Recipe
from local_assets_engine.runner import Runner
from local_assets_engine.server import create_app


def checkout(root: Path) -> Path:
    package = root / "src/local_assets_engine"
    (package / "recipes").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "recipes/tree.py").write_text("RECIPE = 1\n")
    (root / "config").mkdir()
    (root / "config/presets.json").write_text("{}")
    return root


def test_fingerprint_follows_code_and_presets_but_not_bytecode(tmp_path):
    root = checkout(tmp_path)
    first = code_fingerprint(root)
    assert len(first) == 16 and first == code_fingerprint(root)
    (root / "src/local_assets_engine/__pycache__").mkdir()
    (root / "src/local_assets_engine/__pycache__/x.cpython-313.pyc").write_bytes(b"\0")
    (root / "src/local_assets_engine/recipes/tree.cpython-313.pyc").write_bytes(b"\0")
    (root / "src/local_assets_engine/.DS_Store").write_bytes(b"\0")
    (root / "README.md").write_text("not engine code")
    assert code_fingerprint(root) == first
    (root / "src/local_assets_engine/recipes/tree.py").write_text("RECIPE = 2\n")
    changed = code_fingerprint(root)
    assert changed != first
    (root / "config/presets.json").write_text('{"trees": {}}')
    assert code_fingerprint(root) not in (first, changed)


def test_fingerprint_counts_a_new_recipe_file(tmp_path):
    root = checkout(tmp_path)
    before = code_fingerprint(root)
    (root / "src/local_assets_engine/recipes/terrain.py").write_text("")
    assert code_fingerprint(root) != before


@pytest.mark.skipif(shutil.which("node") is None, reason="node가 없음")
def test_app_computes_the_same_fingerprint(tmp_path):
    root = checkout(tmp_path)
    (root / "src/local_assets_engine/tools").mkdir()
    (root / "src/local_assets_engine/tools/edit_pixels.mjs").write_text("export {};\n")
    (root / "src/local_assets_engine/__pycache__").mkdir()
    (root / "src/local_assets_engine/__pycache__/a.pyc").write_bytes(b"\0")
    module = (ROOT / "electron-app/main/fingerprint.mjs").as_uri()
    script = f"import({json.dumps(module)}).then((m) => console.log(m.codeFingerprint({json.dumps(str(root))})))"
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=True)
    assert result.stdout.strip() == code_fingerprint(root)


@pytest.fixture
def engine(tmp_path):
    def run(ctx):
        (ctx.dir / "a.txt").write_text("x")

    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={"fake": Recipe("fake", "fake", lambda p, _a, _s: ({}, "fake"), run)},
                    presets_loader=dict, machine_lock_path=tmp_path / "machine.lock")
    stops = []
    app = create_app(store=store, runner=runner, start_runner=False, request_stop=lambda: stops.append(True))
    with TestClient(app, base_url="http://127.0.0.1:47831") as client:
        yield client, runner, stops


def test_health_reports_the_code_the_engine_started_with(engine):
    client, _runner, _stops = engine
    health = client.get("/api/health").json()
    assert health["build"] == {"fingerprint": code_fingerprint(), "root": str(ROOT)}
    assert (health["engine"], health["contract"], health["busy"]) == ("assets", 0, False)


def test_shutdown_stops_an_idle_engine_and_refuses_later_jobs(engine):
    client, _runner, stops = engine
    response = client.post("/api/shutdown")
    assert response.status_code == 200 and stops == [True]
    late = client.post("/api/jobs", json={"recipe": "fake", "params": {}})
    assert late.status_code == 400 and "종료" in late.json()["detail"]


def test_shutdown_never_cuts_queued_or_running_work(engine, tmp_path):
    client, runner, stops = engine
    queued = client.post("/api/jobs", json={"recipe": "fake", "params": {}}).json()
    response = client.post("/api/shutdown")
    assert response.status_code == 409 and queued["id"] in response.json()["detail"]
    runner.run_job(queued["id"])
    runner._pending.discard(queued["id"])  # 러너 스레드 없이 돌렸으므로 대기 표시를 직접 지운다.

    # 다른 프로세스(독립 CLI)가 이 저장소에서 돌리는 작업
    other = runner.store.create("fake", {}, "cli")
    runner.store.update(other["id"], lambda job: job.update(state="running",
                                                            owner={"pid": os.getpid(), "heartbeat": now_iso()}))
    assert client.post("/api/shutdown").status_code == 409
    runner.store.update(other["id"], lambda job: job.update(state="done"))

    # 기록 없이 생성 차선을 쥔 프로세스(다른 체크아웃의 엔진)
    with (tmp_path / "machine.lock").open("a") as lane:
        fcntl.flock(lane, fcntl.LOCK_EX)
        assert client.post("/api/shutdown").status_code == 409
    assert stops == []
    assert client.post("/api/shutdown").status_code == 200 and stops == [True]


def test_shutdown_needs_a_server_that_can_stop(tmp_path):
    store = JobStore(tmp_path / "jobs")
    app = create_app(store=store, runner=Runner(store, recipes={}, presets_loader=dict), start_runner=False)
    with TestClient(app, base_url="http://127.0.0.1:47831") as client:
        assert client.post("/api/shutdown").status_code == 503
        assert client.post("/api/shutdown", headers={"origin": "https://evil.example"}).status_code == 403


def test_cli_explains_a_stale_engine_and_how_to_replace_it():
    current = {"ok": True, "busy": False, "build": {"fingerprint": "a" * 16, "root": str(ROOT)}}
    assert cli.stale_notice(current, "a" * 16) is None
    idle = cli.stale_notice(current, "b" * 16)
    assert "a" * 16 in idle and "b" * 16 in idle and "stop-engine" in idle and "엔진 위치" not in idle
    busy = cli.stale_notice({**current, "busy": True, "currentJob": "20261017-000000-abcd"}, "b" * 16)
    assert "20261017-000000-abcd" in busy and "끝난 뒤" in busy
    other = cli.stale_notice({**current, "build": {"fingerprint": "c" * 16, "root": "/elsewhere"}}, "b" * 16)
    assert "엔진 위치 /elsewhere" in other
    legacy = cli.stale_notice({"ok": True, "version": "0.1.0"}, "b" * 16)
    assert "지문 없음" in legacy and "이전 엔진" in legacy


def http_error(code: int, detail: str) -> urllib.error.HTTPError:
    body = io.BytesIO(json.dumps({"detail": detail}).encode())
    return urllib.error.HTTPError("http://127.0.0.1:47831", code, detail, {}, body)


def test_cli_run_reports_the_engine_refusal_and_warns_first(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_server_health", lambda: {"ok": True, "busy": False, "build": {"fingerprint": "old"}})

    def api(method, path, payload=None, timeout=5):
        raise http_error(400, "알 수 없는 레시피입니다: tree")

    monkeypatch.setattr(cli, "_api", api)
    assert cli._run("tree", '{"preset": "oak"}') == 1
    output = capsys.readouterr()
    assert "지금 코드와 다릅니다" in output.err
    assert "알 수 없는 레시피입니다: tree" in output.out


def test_cli_stop_engine_leaves_a_busy_engine_running(monkeypatch, capsys):
    calls = []

    def busy(method, path, payload=None, timeout=5):
        calls.append((method, path))
        raise http_error(409, "진행 중인 작업이 있어 끄지 않습니다: 20261017-000000-abcd")

    monkeypatch.setattr(cli, "_api", busy)
    assert cli.main(["stop-engine"]) == 1
    assert calls == [("POST", "/api/shutdown")] and "20261017-000000-abcd" in capsys.readouterr().out
    monkeypatch.setattr(cli, "_api", lambda *a, **k: {"ok": True})
    assert cli.main(["stop-engine"]) == 0

    def legacy(method, path, payload=None, timeout=5):
        raise http_error(405, "Method Not Allowed")

    monkeypatch.setattr(cli, "_api", legacy)
    assert cli.main(["stop-engine"]) == 1 and "이전 코드" in capsys.readouterr().out
