"""Command line: serve, doctor, run, bench, stop-engine."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from contextlib import contextmanager
from typing import Any

DEFAULT_PORT = 47831


def _port() -> int:
    return int(os.environ.get("LOCAL_ASSETS_PORT", DEFAULT_PORT))


def _api(method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 5) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        f"http://127.0.0.1:{_port()}{path}", data=data, method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _server_health() -> dict[str, Any] | None:
    try:
        health = _api("GET", "/api/health", timeout=1)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return health if isinstance(health, dict) and health.get("ok") else None


STOP_COMMAND = ".venv/bin/python -m local_assets_engine stop-engine"


def stale_notice(health: dict[str, Any], expected: str) -> str | None:
    """What to tell a person when the running engine loaded other code than this checkout has."""
    build = health.get("build") if isinstance(health.get("build"), dict) else {}
    running = build.get("fingerprint")
    if running == expected:
        return None
    from .paths import ROOT

    where = f" · 엔진 위치 {build['root']}" if build.get("root") and build["root"] != str(ROOT) else ""
    lines = [f"엔진 서버(127.0.0.1:{_port()})가 이 저장소의 지금 코드와 다릅니다 "
             f"(엔진 {running or '지문 없음'} · 저장소 {expected}{where}).",
             "새 레시피와 고친 코드가 반영되지 않습니다."]
    if not running:
        lines.append("지문을 내지 않는 이전 엔진입니다. 엔진을 띄운 앱이나 터미널에서 끄고 다시 띄우세요.")
    elif health.get("busy"):
        busy = health.get("currentJob") or health.get("busyBy")
        lines.append(f"작업 {busy}이(가) 끝난 뒤 `{STOP_COMMAND}`로 끄고 다시 띄우세요.")
    else:
        lines.append(f"진행 중인 작업이 없으니 `{STOP_COMMAND}`로 끄고 다시 띄우세요.")
    return "\n".join(lines)


def _error_detail(error: urllib.error.HTTPError) -> str:
    try:
        return str(json.loads(error.read()).get("detail") or error)
    except (ValueError, AttributeError, OSError):
        return str(error)


def _print_progress(load_job) -> dict[str, Any]:
    seen: dict[tuple[int, str], str] = {}
    while True:
        job = load_job()
        for index, stage in enumerate(job["stages"]):
            key = (index, stage["name"])
            text = f"{stage['state']} {round(stage['progress'] * 100)}% {stage.get('detail') or ''}".strip()
            if seen.get(key) != text:
                seen[key] = text
                print(f"[{stage['label']}] {text}", flush=True)
        if job["state"] not in ("queued", "running", "cancelling"):
            return job
        time.sleep(1)


class Terminated(KeyboardInterrupt):
    """SIGTERM: the process is being stopped, which is not a person cancelling the job."""


@contextmanager
def _termination_signals():
    """Route SIGTERM and Ctrl+C through cleanup; repeated signals cannot skip it."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    interrupted = False

    def stop(sig, _frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise Terminated if sig == signal.SIGTERM else KeyboardInterrupt

    try:
        for sig in previous:
            signal.signal(sig, stop)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _run(recipe: str, raw_params: str) -> int:
    with _termination_signals():
        return _run_with_cleanup(recipe, raw_params)


def _run_with_cleanup(recipe: str, raw_params: str) -> int:
    params = json.loads(Path(raw_params[1:]).read_text("utf-8") if raw_params.startswith("@") else raw_params)
    if health := _server_health():
        from .fingerprint import code_fingerprint

        if notice := stale_notice(health, code_fingerprint()):
            print(notice, file=sys.stderr)
        # 서버가 떠 있으면 같은 줄에 세운다. 두 곳에서 동시에 모델을 올리면 메모리가 넘친다.
        try:
            job = _api("POST", "/api/jobs", {"recipe": recipe, "params": params})
        except urllib.error.HTTPError as error:
            print(f"엔진 서버가 작업을 받지 않았습니다: {_error_detail(error)}")
            return 1
        job_id = job["id"]
        print(f"엔진 서버에 작업을 넣었습니다: {job_id}")
        try:
            job = _print_progress(lambda: _api("GET", f"/api/jobs/{job_id}"))
        except KeyboardInterrupt:
            _api("POST", f"/api/jobs/{job_id}/cancel")
            job = _print_progress(lambda: _api("GET", f"/api/jobs/{job_id}"))
        except (urllib.error.URLError, OSError) as error:
            # 앱을 닫으면 그 앱이 띄운 엔진도 함께 사라진다. 역추적 대신 어디를 볼지 알린다.
            print(f"엔진 서버와 연결이 끊겼습니다: {error}")
            print(f"진행 상황은 output/jobs/{job_id}/job.json에 남아 있습니다.")
            return 1
    else:
        from .jobs import JobStore
        from .paths import jobs_dir
        from .runner import Runner

        store = JobStore(jobs_dir())
        runner = Runner(store)
        job = runner.create(recipe, params)
        print(f"작업을 시작합니다: {job['id']} ({store.job_dir(job['id'])})")
        worker = threading.Thread(target=runner.run_job, args=(job["id"],), daemon=False)
        worker.start()
        try:
            job = _print_progress(lambda: store.load(job["id"]))
        except Terminated:
            pass  # 아래 shutdown이 작업을 failed · interrupted로 닫는다.
        except KeyboardInterrupt:
            # Ctrl+C는 터미널 앞의 사람이 낸 취소 요청이다.
            runner.cancel(job["id"])
        finally:
            runner.shutdown()
            worker.join()
            job = store.load(job["id"])
    print(f"결과: {job['state']}" + (f" · {job['error']}" if job.get("error") else ""))
    for asset in job["assets"]:
        print(f"- {asset['id']} {asset['kind']} {asset['file']}")
    return 0 if job["state"] == "done" else 1


def _stop_engine() -> int:
    """Ask the running engine to exit. It refuses while anything is queued or running."""
    try:
        _api("POST", "/api/shutdown")
    except urllib.error.HTTPError as error:
        if error.code == 409:
            print(f"엔진을 끄지 않았습니다. {_error_detail(error)}")
        else:
            print("이 엔진은 원격으로 끌 수 없습니다(이전 코드이거나 serve로 띄우지 않음). 띄운 곳에서 끄세요.")
        return 1
    except (urllib.error.URLError, OSError):
        print("떠 있는 엔진 서버가 없습니다.")
        return 0
    print("진행 중인 작업이 없어 엔진 서버를 끕니다.")
    return 0


def _bench(as_json: bool) -> int:
    from .bench import bench_rows
    from .jobs import JobStore
    from .paths import jobs_dir

    rows = bench_rows(JobStore(jobs_dir()))
    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print("아직 완료된 단계 기록이 없습니다.")
        return 0
    print(bench_table(rows))
    return 0


def _width(text: str) -> int:
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(character) in "WF" else 1 for character in text)


def bench_table(rows: list[dict[str, Any]]) -> str:
    """Stage table for a terminal. Korean headers take two columns per character."""
    def gigabytes(value: int | None) -> str:
        return "-" if value is None else f"{value / 2**30:.2f}"

    def sampled(text: str, row: dict[str, Any], key: str = "systemRuns") -> str:
        # 기기 메모리 표본은 2026-10-16, 열 압력은 2026-12-20 이후 기록에만 있다. 일부 실행만 있으면 표시한다.
        return text if text == "-" or row.get(key, 0) >= row["runs"] else f"{text}*"

    header = ("단계", "조건", "횟수", "중앙값(s)", "최대(s)", "최대 메모리(GB)", "스왑 최대(GB)", "여유 최저(%)",
              "열 높음(%)", "구분")
    table = [header] + [(
        row["stage"], row["variant"] or "-", str(row["runs"]), f"{row['medianSeconds']:.1f}", f"{row['maxSeconds']:.1f}",
        gigabytes(row["maxPeakMemoryBytes"]), sampled(gigabytes(row["maxPeakSwapBytes"]), row),
        sampled("-" if row["minFreePercent"] is None else str(row["minFreePercent"]), row),
        sampled("-" if row.get("heavyThermalPercent") is None else str(row["heavyThermalPercent"]), row, "thermalRuns"),
        row["differs"] or "",
    ) for row in rows]
    widths = [max(_width(line[index]) for line in table) for index in range(len(header))]
    left = {0, 1, len(header) - 1}
    lines = []
    for line in table:
        cells = [cell + " " * (widths[index] - _width(cell)) if index in left
                 else " " * (widths[index] - _width(cell)) + cell for index, cell in enumerate(line)]
        lines.append("  ".join(cells).rstrip())
    if any(row["systemRuns"] < row["runs"] and row["maxPeakSwapBytes"] is not None for row in rows):
        lines.append("* 기기 메모리(스왑·여유)는 표본이 있는 실행만의 값이다. 2026-10-16 이전 기록에는 없다.")
    if any(row.get("thermalRuns", 0) < row["runs"] and row.get("heavyThermalPercent") is not None for row in rows):
        lines.append("* 열 높음은 macOS 열 압력이 높음(Heavy) 이상이던 표본 비율이며, 2026-12-20 이전 기록에는 없다.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from .recipes import RECIPES

    parser = argparse.ArgumentParser(prog="local-assets", description="로컬 2D/3D 게임 에셋 엔진")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="API와 앱 화면을 127.0.0.1에서 제공")
    serve.add_argument("--port", type=int, default=_port())
    doctor_cmd = commands.add_parser("doctor", help="환경 진단")
    doctor_cmd.add_argument("--json", action="store_true")
    doctor_cmd.add_argument("--strict", action="store_true", help="준비 안 된 기능이 하나라도 있으면 실패")
    doctor_cmd.add_argument("--quick", action="store_true", help="하위 프로세스 검사 생략")
    run = commands.add_parser("run", help="작업 하나를 실행 (서버가 떠 있으면 서버에 넣음)")
    run.add_argument("recipe", choices=sorted(RECIPES))
    run.add_argument("--params", required=True, help="JSON 문자열 또는 @파일경로")
    bench = commands.add_parser("bench", help="단계별 소요 시간·최대 메모리 요약")
    bench.add_argument("--json", action="store_true")
    commands.add_parser("stop-engine", help="진행·대기 작업이 없을 때만 떠 있는 엔진 서버를 끔")
    args = parser.parse_args(argv)

    if args.command == "serve":
        from .server import serve as serve_app

        serve_app(args.port)
        return 0
    if args.command == "doctor":
        from . import doctor

        report = doctor.build_report(deep=not args.quick)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            doctor.print_report(report)
        ready = report["capabilities"].values()
        return 1 if (args.strict and not all(ready)) or not any(ready) else 0
    if args.command == "run":
        return _run(args.recipe, args.params)
    if args.command == "stop-engine":
        return _stop_engine()
    return _bench(args.json)


if __name__ == "__main__":
    sys.exit(main())
