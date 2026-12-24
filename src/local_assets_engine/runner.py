"""Single-lane job runner.

Heavy models share 36GB of unified memory, so exactly one job runs at a time.
Each stage records wall time and the peak memory footprint of its processes.
"""

from __future__ import annotations

import collections
import fcntl
import os
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Sequence

from .jobs import STOPPED_ERROR, STOPPED_QUEUED_ERROR, JobNotFound, JobStore, now_iso
from .measure import (
    StageCancelled, StageFailed, StageResult, is_gpu_busy, is_out_of_memory, parse_progress, run_measured,
)
from .paths import child_env, generation_lock_path
from .presets import PresetError, load_presets

FLUSH_INTERVAL_S = 0.5
LOG_TAIL_LINES = 40
RETRY_PAUSE_S = 10.0
# 조용한 단계(UV 펼치기 등)는 수백 초 동안 아무 줄도 내지 않는다. 그동안에도 살아 있음을
# 남겨야 다른 엔진이 시작할 때 이 작업을 죽은 것으로 보고 닫지 않는다.
HEARTBEAT_INTERVAL_S = 30.0
# Hugging Face also prints "Fetching" when every file is already cached.
_DOWNLOAD_MARKERS = ("downloading", "내려받", "다운로드")
_MODEL_FILE_PROGRESS_MARKERS = (*_DOWNLOAD_MARKERS, "fetching")
FINDING_SEVERITIES = frozenset({"fail", "warn"})


def error_code(exc: BaseException) -> str:
    """Classify a job failure for ``errorCode``. Anything unrecognized is ``engine_error``."""
    # 레시피는 단계 실패를 사람이 읽을 문장으로 감싸 다시 던진다. 원인 사슬에서 근거를 찾는다.
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, PresetError):
            return "invalid_input"
        if isinstance(exc, StageFailed):
            return "out_of_memory" if is_out_of_memory(exc) else "engine_error"
        exc = exc.__cause__
    return "engine_error"


class UnitTracker:
    """Turns repeated 0→100% bars (one per image or sampler) into one fraction."""

    def __init__(self, units: int):
        self.units = max(1, units)
        self.index = 0
        self.last = 0.0

    def update(self, fraction: float) -> float:
        if fraction + 0.5 < self.last and self.index < self.units - 1:
            self.index += 1
        self.last = fraction
        return min(1.0, (self.index + fraction) / self.units)


class Stage:
    def __init__(self, ctx: "JobContext", name: str, label: str):
        self.ctx = ctx
        self.name = name
        self.label = label
        self.fraction = 0.0
        self.detail: str | None = None
        self.processes: list[dict[str, Any]] = []
        self._started = 0.0
        self._last_flush = 0.0
        self._index = -1

    def __enter__(self) -> "Stage":
        self.ctx.check_cancel()
        self._started = time.monotonic()

        def add(job: dict[str, Any]) -> None:
            job["stages"].append({
                "name": self.name, "label": self.label, "state": "running",
                "startedAt": now_iso(), "progress": 0.0, "detail": None,
                "seconds": None, "peakMemoryBytes": None, "processes": [],
            })

        self._index = len(self.ctx.mutate(add)["stages"]) - 1
        return self

    def progress(self, fraction: float, detail: str | None = None, *, force: bool = False) -> None:
        self.fraction = max(self.fraction, min(1.0, max(0.0, fraction)))
        if detail:
            self.detail = detail
        now = time.monotonic()
        if force or now - self._last_flush >= FLUSH_INTERVAL_S:
            self._last_flush = now
            self._write(state="running")

    def run(
        self,
        args: Sequence[str | Path],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        units: int = 1,
        span: tuple[float, float] = (0.0, 1.0),
        interpret: Callable[[str], tuple[float | None, str | None] | None] | None = None,
        capture_stdout: bool = False,
        retries: int = 0,
    ) -> StageResult:
        tracker = UnitTracker(units)
        downloading = {"active": False, "label": "모델 파일 확인 중"}

        def scaled(fraction: float) -> float:
            return span[0] + (span[1] - span[0]) * fraction

        def on_line(_stream: str, line: str) -> None:
            self.ctx.log_line(line)
            downloading["active"] = any(marker in line.lower() for marker in _MODEL_FILE_PROGRESS_MARKERS)
            downloading["label"] = ("모델 파일 내려받는 중" if any(marker in line.lower() for marker in _DOWNLOAD_MARKERS)
                                    else "모델 파일 확인 중")
            if interpret is None:
                return
            result = interpret(line)
            if result is not None:
                fraction, detail = result
                self.progress(scaled(fraction) if fraction is not None else self.fraction, detail)

        def on_progress(fraction: float, detail: str | None) -> None:
            if downloading["active"]:
                self.progress(self.fraction, f"{downloading['label']} {round(fraction * 100)}%")
            elif interpret is None:
                self.progress(scaled(tracker.update(fraction)), detail)

        command = Path(str(args[0])).name if len(args) < 3 or str(args[1]) != "-m" else str(args[2])
        for attempt in range(retries + 1):
            tracker = UnitTracker(units)
            started = time.monotonic()
            try:
                result = run_measured(
                    args, cwd=cwd, env=env or child_env(), cancel=self.ctx.cancel,
                    on_line=on_line, on_progress=on_progress, capture_stdout=capture_stdout,
                    lease_fds=self.ctx.lease_fds,
                )
            except (StageFailed, StageCancelled) as failure:
                if failure.launched:
                    self.processes.append({
                        "command": command,
                        "state": "cancelled" if isinstance(failure, StageCancelled) else "failed",
                        "seconds": failure.seconds if failure.seconds is not None else round(time.monotonic() - started, 2),
                        "peakMemoryBytes": failure.peak_memory_bytes,
                        "maxRssBytes": failure.max_rss_bytes, "returnCode": failure.code,
                        "measurementUnavailableReason": failure.measurement_unavailable_reason,
                        "system": failure.system,
                    })
                if isinstance(failure, StageCancelled):
                    raise
                if attempt >= retries or not is_gpu_busy(failure):
                    raise
                self.ctx.log_line(f"[재시도 {attempt + 1}/{retries}] {failure}")
                self.progress(self.fraction, f"GPU가 바빠 다시 시도합니다 ({attempt + 1}/{retries})", force=True)
                for _ in range(int(RETRY_PAUSE_S * 5)):
                    self.ctx.check_cancel()
                    time.sleep(0.2)
                continue
            self.processes.append({
                "command": command, "seconds": result.seconds, "peakMemoryBytes": result.peak_memory_bytes,
                "maxRssBytes": result.max_rss_bytes, "state": "done", "returnCode": 0,
                "measurementUnavailableReason": result.measurement_unavailable_reason,
                "system": result.system,
            })
            return result
        raise AssertionError("unreachable")

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            state = "done"
            self.fraction = 1.0
        elif issubclass(exc_type, StageCancelled):
            state = "cancelled"
        else:
            state = "failed"
        self._write(state=state, final=True)
        self.ctx.flush_log()
        return False

    def _write(self, *, state: str, final: bool = False) -> None:
        def apply(job: dict[str, Any]) -> None:
            stage = job["stages"][self._index]
            stage.update(state=state, progress=round(self.fraction, 4), detail=self.detail)
            if final:
                peaks = [p["peakMemoryBytes"] for p in self.processes if p["peakMemoryBytes"]]
                systems = [p["system"] for p in self.processes if p.get("system")]
                stage.update(
                    seconds=round(time.monotonic() - self._started, 2),
                    peakMemoryBytes=max(peaks) if peaks else None,
                    processes=self.processes,
                    # 기기 전체 메모리와 열 압력. 메모리는 단계 footprint와 더하지 않는다.
                    system={key: pick(s[key] for s in systems if key in s)
                            for key, pick in (("peakSwapBytes", max), ("minFreePercent", min), ("peakTreeRssBytes", max),
                                              ("peakThermalPressure", max), ("thermalSamples", sum),
                                              ("heavyThermalSamples", sum))
                            if any(key in s for s in systems)} or None,
                )

        self.ctx.mutate(apply)


class JobContext:
    def __init__(self, store: JobStore, job_id: str, presets: dict[str, Any], cancel: threading.Event,
                 *, lease_fds: Sequence[int] = ()):
        self.store = store
        self.job_id = job_id
        self.presets = presets
        self.cancel = cancel
        self.lease_fds = tuple(lease_fds)
        self.dir = store.job_dir(job_id)
        self.params: dict[str, Any] = store.load(job_id)["params"]
        self._tail: collections.deque[str] = collections.deque(maxlen=LOG_TAIL_LINES)
        self._log_lock = threading.Lock()
        self._had_downloads = bool(store.load(job_id).get("hadDownloads"))
        # An explicit false distinguishes this collector from legacy loggers
        # that discarded download progress bars before recording evidence.
        self.mutate(lambda job: job.setdefault("hadDownloads", False))

    def stage(self, name: str, label: str) -> Stage:
        return Stage(self, name, label)

    def skip_stage(self, name: str, label: str, reason: str) -> None:
        def add(job: dict[str, Any]) -> None:
            job["stages"].append({
                "name": name, "label": label, "state": "skipped", "startedAt": now_iso(),
                "progress": 1.0, "detail": reason, "seconds": 0, "peakMemoryBytes": None, "processes": [],
            })

        self.mutate(add)

    def mutate(self, fn: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        def apply(job: dict[str, Any]) -> None:
            fn(job)
            # 기록을 쓸 때마다 살아 있음을 남긴다. 다른 엔진이 시작해도 닫히지 않는다.
            if job.get("state") in {"running", "cancelling"} and isinstance(job.get("owner"), dict):
                job["owner"]["heartbeat"] = now_iso()

        return self.store.update(self.job_id, apply)

    def check_cancel(self) -> None:
        if self.cancel.is_set() or self.store.load(self.job_id)["state"] in {"cancelled", "cancelling"}:
            self.cancel.set()
            raise StageCancelled()

    def log_line(self, line: str) -> None:
        if not self._had_downloads and any(marker in line.lower() for marker in _DOWNLOAD_MARKERS):
            self.mutate(lambda job: job.__setitem__("hadDownloads", True))
            self._had_downloads = True
        # 진행 막대는 초당 수십 번 다시 그려진다. 기록에는 막대가 아닌 줄만 남긴다.
        if parse_progress(line) is not None and "|" in line:
            return
        with self._log_lock:
            self._tail.append(line[-500:])
            with (self.dir / "job.log").open("a", encoding="utf-8") as handle:
                handle.write(line.rstrip("\n") + "\n")

    def flush_log(self) -> None:
        with self._log_lock:
            tail = list(self._tail)
        self.mutate(lambda job: job.__setitem__("logTail", tail))

    def rel(self, path: str | Path) -> str:
        return Path(path).resolve().relative_to(self.dir.resolve()).as_posix()

    def add_asset(
        self, *, kind: str, role: str, file: str | Path,
        preview: str | Path | None = None, meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {}

        def add(job: dict[str, Any]) -> None:
            record.update({
                "id": f"a{len(job['assets']) + 1:02d}", "kind": kind, "role": role,
                "file": self.rel(file), "preview": self.rel(preview) if preview else None,
                "meta": meta or {}, "review": "pending", "createdAt": now_iso(),
            })
            job["assets"].append(dict(record))

        self.mutate(add)
        return record

    def add_finding(
        self, *, severity: str, code: str, where: str, params: dict[str, Any] | None = None,
        asset_id: str | None = None, evidence: Sequence[str | Path] = (),
    ) -> dict[str, Any]:
        """One place a person should look. It never changes an asset's review."""
        if severity not in FINDING_SEVERITIES:
            raise ValueError(f"finding severity는 {sorted(FINDING_SEVERITIES)} 중 하나여야 합니다.")
        record: dict[str, Any] = {}

        def add(job: dict[str, Any]) -> None:
            record.update({
                "id": f"f{len(job['findings']) + 1:02d}", "severity": severity, "code": code,
                "params": params or {}, "where": where, "assetId": asset_id,
                "evidence": [self.rel(path) for path in evidence], "review": "pending",
            })
            job["findings"].append(dict(record))

        self.mutate(add)
        return record


class Runner:
    def __init__(self, store: JobStore, *, recipes: dict[str, Any] | None = None,
                 presets_loader: Callable[[], dict[str, Any]] = load_presets,
                 machine_lock_path: Path | None = None):
        if recipes is None:
            from .recipes import RECIPES
            recipes = RECIPES
        self.store = store
        self.recipes = recipes
        self.presets_loader = presets_loader
        self.machine_lock_path = Path(machine_lock_path) if machine_lock_path is not None else generation_lock_path()
        self.current_job_id: str | None = None
        # 이 러너가 생성 차선 잠금을 모두 잡고 있는 동안 참. health가 남의 점유와 구별한다.
        self._holding_lane = False
        self._queue: queue.Queue[str] = queue.Queue()
        self._cancels: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pending: set[str] = set()
        self._stopping = threading.Event()

    def start(self) -> None:
        self.store.recover_interrupted()
        # 점검 작업은 결과물이 아니다. 계약 검사가 남긴 기록과 폴더를 시작할 때 지운다.
        self.store.discard_finished(frozenset(
            recipe_id for recipe_id, recipe in self.recipes.items() if getattr(recipe, "diagnostic", False)))
        threading.Thread(target=self._beat_pending, name="queued-heartbeat", daemon=True).start()
        self._thread = threading.Thread(target=self._loop, name="asset-runner", daemon=True)
        self._thread.start()

    def shutdown(self, timeout: float = 8.0) -> None:
        """Stop the running job so its model processes do not outlive the engine.

        Jobs left unfinished end ``failed`` · ``interrupted``, not ``cancelled``: nobody asked
        to cancel them, and a client resubmits only the jobs the engine cut off.
        """
        self._stopping.set()
        with self._lock:
            events = list(self._cancels.values())
            pending = list(self._pending)
        for job_id in pending:
            self._interrupt_queued(job_id)
        for event in events:
            event.set()
        deadline = time.monotonic() + timeout
        while self.current_job_id and time.monotonic() < deadline:
            time.sleep(0.1)

    def busy_with(self) -> tuple[str | None, str | None]:
        """(job, lane holder): the job a live process runs in this store (a CLI run included), or else
        whoever holds the machine's lane without a record here."""
        current = self.current_job_id or self.store.running_job_id()
        return current, None if current else self.lane_holder()

    def close_if_idle(self) -> str | None:
        """Stop taking jobs when nothing is queued or running anywhere on this lane.

        Returns what keeps it busy instead. Submissions check the same lock, so a job cannot
        slip in between this check and the engine exiting.
        """
        with self._lock:
            if self._pending:
                return sorted(self._pending)[0]
            current, holder = self.busy_with()
            if current or holder:
                return current or holder
            self._stopping.set()
        return None

    def create(self, recipe_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
        recipe = self.recipes.get(recipe_id)
        if recipe is None:
            raise PresetError(f"알 수 없는 레시피입니다: {recipe_id}")
        with self.store.namespace():
            self.store.assert_sources_available(params)
            normalized, title = recipe.prepare(dict(params or {}), self.presets_loader(), self.store)
            self.store.assert_sources_available(normalized)
            return self.store.create(recipe_id, normalized, title,
                                     owner={"pid": os.getpid(), "heartbeat": now_iso()})

    def submit(self, recipe_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
        with self._lock:
            if self._stopping.is_set():
                raise PresetError("엔진이 종료 중입니다.")
            job = self.create(recipe_id, params)
            self._pending.add(job["id"])
        self._queue.put(job["id"])
        return job

    def _beat_pending(self) -> None:
        while not self._stopping.wait(HEARTBEAT_INTERVAL_S):
            with self._lock:
                pending = list(self._pending)
            for job_id in pending:
                def touch(record):
                    if record["state"] == "queued" and record.get("owner", {}).get("pid") == os.getpid():
                        record["owner"]["heartbeat"] = now_iso()
                try:
                    self.store.update(job_id, touch)
                except (JobNotFound, OSError):
                    continue

    def _interrupt_queued(self, job_id: str) -> dict[str, Any] | None:
        def close(job: dict[str, Any]) -> None:
            if job["state"] == "queued":
                job.update(state="failed", error=STOPPED_QUEUED_ERROR, errorCode="interrupted", finishedAt=now_iso())

        try:
            return self.store.update(job_id, close)
        except JobNotFound:
            return None

    def lane_holder(self) -> str | None:
        """Who holds this machine's generation lane, when it is not this runner.

        A CLI run, another checkout's engine, or a stage process whose controller
        died all keep the lane locked while they use memory.
        """
        if self._holding_lane:
            return None
        try:
            fd = os.open(self.machine_lock_path, os.O_RDWR | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        except OSError:
            return f"lane:{self.machine_lock_path.name}"  # 확인할 수 없는 잠금은 쓰는 중으로 본다.
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return f"lane:{self.machine_lock_path.name}"
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            return None
        finally:
            os.close(fd)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            def mark(job: dict[str, Any]) -> None:
                if job["state"] == "queued":
                    job.update(state="cancelled", finishedAt=now_iso())
                elif job["state"] == "running":
                    job["state"] = "cancelling"

            job = self.store.update(job_id, mark)
            if event := self._cancels.get(job_id):
                event.set()
            return job

    def _beat(self, job_id: str, stop: threading.Event, cancel: threading.Event) -> None:
        def touch(job: dict[str, Any]) -> None:
            if job.get("state") in {"running", "cancelling"} and isinstance(job.get("owner"), dict):
                job["owner"]["heartbeat"] = now_iso()

        last_beat = time.monotonic()
        while not stop.wait(min(0.5, HEARTBEAT_INTERVAL_S)):
            try:
                if self.store.load(job_id)["state"] in {"cancelling", "cancelled"}:
                    cancel.set()
                if time.monotonic() - last_beat >= HEARTBEAT_INTERVAL_S:
                    self.store.update(job_id, touch)
                    last_beat = time.monotonic()
            except (JobNotFound, OSError):
                return

    def run_job(self, job_id: str) -> dict[str, Any]:
        # Store ownership and the machine lane serve different purposes. A
        # second checkout/output directory still shares this machine's memory.
        paths = (self.store.root / ".engine.lock", self.machine_lock_path,
                 self.store.job_dir(job_id) / ".process.lock")
        lanes = []
        try:
            self.machine_lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            for path in paths:
                fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                lanes.append(fd)
            last_queued_beat = 0.0
            while True:
                job = self.store.load(job_id)
                if job["state"] != "queued":
                    return job
                if self._stopping.is_set():
                    return self._interrupt_queued(job_id) or self.store.load(job_id)
                if time.monotonic() - last_queued_beat >= HEARTBEAT_INTERVAL_S:
                    def queued_owner(record):
                        if record["state"] == "queued":
                            record["owner"] = {"pid": os.getpid(), "heartbeat": now_iso()}
                    self.store.update(job_id, queued_owner)
                    last_queued_beat = time.monotonic()
                acquired = []
                try:
                    for lane in lanes:
                        fcntl.flock(lane, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired.append(lane)
                    self._holding_lane = True
                    # Children retain these same flock descriptions on abrupt
                    # controller death; another engine cannot overlap them.
                    return self._run_in_lane(job_id, lease_fds=acquired)
                except BlockingIOError:
                    pass
                finally:
                    for lane in reversed(acquired):
                        fcntl.flock(lane, fcntl.LOCK_UN)
                    self._holding_lane = False
                time.sleep(0.2)
        except JobNotFound:
            raise
        except Exception as exc:  # noqa: BLE001 - failures before claim also terminate
            def fail(record):
                if record["state"] in {"queued", "running", "cancelling"}:
                    record.update(state="failed", error=str(exc) or exc.__class__.__name__,
                                  errorCode="engine_error", finishedAt=now_iso())
            return self.store.update(job_id, fail)
        finally:
            for lane in lanes:
                os.close(lane)

    def _run_in_lane(self, job_id: str, *, lease_fds: Sequence[int] = ()) -> dict[str, Any]:
        job = self.store.load(job_id)
        if job["state"] != "queued":
            return job
        cancel = threading.Event()
        def claim(record):
            if record["state"] == "queued":
                record.update(state="running", startedAt=now_iso(),
                              owner={"pid": os.getpid(), "heartbeat": now_iso()})
        claimed = self.store.update(job_id, claim)
        if claimed["state"] != "running":
            return claimed
        with self._lock:
            self._cancels[job_id] = cancel
            self.current_job_id = job_id
            if self._stopping.is_set():
                cancel.set()
        ctx = None
        stop_beat = threading.Event()
        beat = None
        state, error, code = "done", None, None
        in_recipe = False
        try:
            # Initialization failures also pass through terminal-state cleanup.
            ctx = JobContext(self.store, job_id, self.presets_loader(), cancel, lease_fds=lease_fds)
            beat = threading.Thread(target=self._beat, args=(job_id, stop_beat, cancel), daemon=True)
            beat.start()
            ctx.check_cancel()
            in_recipe = True
            self.recipes[job["recipe"]].run(ctx)
            ctx.check_cancel()
        except StageCancelled:
            state = "cancelled"
            # 엔진이 멈추며 끊은 실행은 취소가 아니다. 그 전에 취소 요청이 왔으면 취소로 둔다.
            if self._stopping.is_set() and self.store.load(job_id)["state"] != "cancelling":
                state, error, code = "failed", STOPPED_ERROR, "interrupted"
        except Exception as exc:  # noqa: BLE001 - every failure must land in job.json
            state, error = "failed", str(exc) or exc.__class__.__name__
            # 레시피가 돌기 전의 실패(설정 파일 읽기 등)는 요청의 잘못이 아니다.
            code = error_code(exc) if in_recipe else "engine_error"
            if ctx is not None:
                try:
                    ctx.log_line(traceback.format_exc())
                except Exception:  # noqa: BLE001 - logging must not bypass cleanup
                    pass
        finally:
            stop_beat.set()
            if beat is not None:
                beat.join()
            try:
                if ctx is not None:
                    ctx.flush_log()
            except Exception as exc:  # noqa: BLE001 - still clear ownership state
                state, error, code = "failed", error or str(exc) or exc.__class__.__name__, code or "engine_error"
            finally:
                with self._lock:
                    self._cancels.pop(job_id, None)
                    if self.current_job_id == job_id:
                        self.current_job_id = None
        return self.store.update(job_id, lambda record: record.update(
            state=state, error=error, errorCode=code, finishedAt=now_iso()))

    def _loop(self) -> None:
        while not self._stopping.is_set():
            try:
                job_id = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.run_job(job_id)
            except JobNotFound:
                continue
            except Exception:  # noqa: BLE001 - keep the lane alive
                traceback.print_exc()
            finally:
                with self._lock:
                    self._pending.discard(job_id)
