"""Local HTTP API and app screen, bound to 127.0.0.1.

The Electron app loads its screen from here, and javis or scripts can call the
same API. One runner lane serves every client.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Callable
from urllib.parse import urlsplit
import secrets
import re

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from . import __version__, doctor
from .bench import bench_rows
from .estimates import estimate_jobs
from .fingerprint import build_info
from .jobs import ACTIVE_STATES, FINDING_REVIEW_STATES, REVIEW_STATES, JobBusy, JobNotFound, JobStore, now_iso
from .library import job_dependents, job_storage, lineage, storage_report, update_library
from .paths import MODEL_VIEWER_JS, RENDERER_DIR, SHARED_DIR, jobs_dir
from .presets import PresetError, load_presets
from .recipes import DIAGNOSTIC_RECIPES, describe_recipes
from .runner import Runner
from .uploads import MAX_UPLOAD, save_upload, resolve_upload

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
# arkAgent의 엔진 계약(docs/ENGINE-CONTRACT.md)에서 이 엔진의 이름과 지키는 계약 버전.
ENGINE_NAME = "assets"
CONTRACT_VERSION = 0


def _hostname(value: str) -> str:
    try:
        parsed = urlsplit(f"http://{value}")
        parsed.port
        if parsed.username is not None or parsed.password is not None or parsed.path or parsed.query or parsed.fragment:
            return ""
        return parsed.hostname or ""
    except ValueError:
        return ""


def same_origin(origin: str, url: str) -> bool:
    if any(character.isspace() for character in origin):
        return False
    try:
        given, expected = urlsplit(origin), urlsplit(url)
        return (given.scheme in ("http", "https") and given.scheme == expected.scheme
                and given.hostname in LOCAL_HOSTS and given.hostname == expected.hostname
                and (given.port or (443 if given.scheme == "https" else 80))
                == (expected.port or (443 if expected.scheme == "https" else 80))
                and given.username is None and given.password is None
                and not given.path and not given.query and not given.fragment)
    except ValueError:
        return False


def create_app(*, store: JobStore | None = None, runner: Runner | None = None, start_runner: bool = True,
               request_stop: Callable[[], None] | None = None) -> FastAPI:
    """``request_stop`` ends the server process; without it ``/api/shutdown`` answers 503."""
    store = store or JobStore(jobs_dir())
    runner = runner or Runner(store)
    # 시작할 때 불러온 코드의 지문. 앱·CLI가 저장소의 지금 파일과 비교해 낡은 엔진을 가려낸다.
    build = build_info()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_runner:
            runner.start()
        yield
        if start_runner:
            runner.shutdown()

    app = FastAPI(title="Local Assets Engine", version=__version__, lifespan=lifespan)
    app.state.store = store
    app.state.runner = runner

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # 다른 호스트 이름으로 들어온 요청(DNS 리바인딩)과 다른 사이트에서 보낸 요청을 막는다.
        host = _hostname(request.headers.get("host", ""))
        origin = request.headers.get("origin")
        if host not in LOCAL_HOSTS:
            return JSONResponse({"detail": "로컬 요청만 받습니다."}, status_code=403)
        if origin is not None and not same_origin(origin, str(request.url)):
            return JSONResponse({"detail": "다른 출처의 요청은 받지 않습니다."}, status_code=403)
        if request.headers.get("sec-fetch-site") not in (None, "same-origin", "none"):
            return JSONResponse({"detail": "다른 사이트의 요청은 받지 않습니다."}, status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def fresh_screen(request: Request, call_next):
        response = await call_next(request)
        # 화면은 저장소의 파일 그대로여야 한다. 앱 창이 예전 화면을 캐시에서 꺼내 쓰면
        # 고친 화면이 나오지 않는다. 작업 결과 파일과 벤더 스크립트는 변하지 않으므로 둔다.
        if not request.url.path.startswith(("/files/", "/vendor/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        # CLI가 돌리는 작업도 화면에 보여야 한다. 이 엔진이 시작하지 않은 작업이라도
        # 프로세스가 살아 있으면 진행 중으로 읽는다. 기록에 없는 점유는 생성 차선 잠금으로 안다.
        current, holder = runner.busy_with()
        return {"ok": True, "engine": ENGINE_NAME, "version": __version__, "contract": CONTRACT_VERSION,
                "busy": bool(current or holder), **({"busyBy": holder} if holder else {}),
                "currentJob": current, "outputDir": str(store.root.parent), "build": build}

    @app.post("/api/shutdown")
    def shutdown() -> JSONResponse:
        """한가할 때만 엔진을 끈다. 앱·CLI가 낡은 엔진을 새 코드로 바꿀 때 쓴다. 작업은 끊지 않는다."""
        if request_stop is None:
            raise HTTPException(status_code=503, detail="이 실행 방식에서는 엔진을 끌 수 없습니다.")
        busy = runner.close_if_idle()
        if busy:
            raise HTTPException(status_code=409, detail=f"진행 중인 작업이 있어 끄지 않습니다: {busy}")
        # 응답을 보낸 뒤에 서버를 멈춘다.
        return JSONResponse({"ok": True}, background=BackgroundTask(request_stop))

    @app.get("/api/recipes")
    def get_recipes() -> dict[str, Any]:
        return {"recipes": describe_recipes(runner.recipes, runner.presets_loader())}

    @app.get("/api/doctor")
    def get_doctor(deep: bool = False) -> dict[str, Any]:
        try:
            return doctor.report_in_subprocess(deep=deep)
        except RuntimeError as error:
            raise HTTPException(status_code=500, detail=str(error)) from error

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        return load_presets()

    @app.post("/api/uploads", status_code=201)
    async def upload_image(request: Request):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_UPLOAD:
                raise HTTPException(status_code=413, detail="20MB 이하의 이미지를 골라 주세요.")
            data.extend(chunk)
        try:
            return save_upload(store, data)
        except PresetError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/uploads/{upload_id}")
    def uploaded_image(upload_id: str):
        try:
            return FileResponse(resolve_upload(store, upload_id), media_type="image/png")
        except PresetError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    @app.get("/api/bench")
    def get_bench() -> dict[str, Any]:
        return {"rows": bench_rows(store)}

    @app.get("/api/jobs")
    def list_jobs(limit: int = 100) -> dict[str, Any]:
        return {"jobs": store.list(limit=max(1, min(limit, 500)))}

    @app.get("/api/estimates")
    def get_estimates() -> dict[str, Any]:
        return {"jobs": estimate_jobs(store.list(limit=10_000), store=store)}

    @app.post("/api/jobs", status_code=201)
    def create_job(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if "params" in payload and not isinstance(payload["params"], dict):
            raise HTTPException(status_code=400, detail="params는 설정 객체여야 합니다.")
        try:
            return runner.submit(str(payload.get("recipe") or ""), payload.get("params") or {})
        except PresetError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except JobBusy as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except JobNotFound as error:
            raise HTTPException(status_code=400, detail="요청의 원본 작업이나 파일을 찾을 수 없습니다.") from error

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        try:
            return store.load(job_id)
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.") from error

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return runner.cancel(job_id)
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.") from error

    @app.post("/api/jobs/{job_id}/assets/{asset_id}/review")
    def review_asset(job_id: str, asset_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        status = payload.get("status")
        if not isinstance(status, str) or status not in REVIEW_STATES:
            raise HTTPException(status_code=400, detail=f"status는 {sorted(REVIEW_STATES)} 중 하나여야 합니다.")

        def apply(job: dict[str, Any]) -> None:
            asset = next((item for item in job["assets"] if item["id"] == asset_id), None)
            if asset is None:
                raise JobNotFound(asset_id)
            asset.update(review=status, reviewedAt=now_iso())

        try:
            return store.update(job_id, apply)
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="에셋을 찾을 수 없습니다.") from error

    @app.post("/api/jobs/{job_id}/findings/{finding_id}/review")
    def review_finding(job_id: str, finding_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """사람이 그 자리를 확인했는지. 자동 검사는 이 값을 바꾸지 않는다."""
        status = payload.get("status")
        if not isinstance(status, str) or status not in FINDING_REVIEW_STATES:
            raise HTTPException(status_code=400, detail=f"status는 {sorted(FINDING_REVIEW_STATES)} 중 하나여야 합니다.")

        def apply(job: dict[str, Any]) -> None:
            finding = next((item for item in job["findings"] if item["id"] == finding_id), None)
            if finding is None:
                raise JobNotFound(finding_id)
            finding.update(review=status, reviewedAt=now_iso())

        try:
            return store.update(job_id, apply)
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="확인할 항목을 찾을 수 없습니다.") from error

    @app.post("/api/jobs/{job_id}/assets/{asset_id}/library")
    def organize_asset(job_id: str, asset_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """즐겨찾기·태그·컬렉션·메모. 파일과 승인 상태는 바꾸지 않는다."""
        def apply(job: dict[str, Any]) -> None:
            asset = next((item for item in job["assets"] if item["id"] == asset_id), None)
            if asset is None:
                raise JobNotFound(asset_id)
            update_library(asset, payload)

        try:
            return store.update(job_id, apply)
        except PresetError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="에셋을 찾을 수 없습니다.") from error

    @app.get("/api/jobs/{job_id}/assets/{asset_id}/versions")
    def asset_versions(job_id: str, asset_id: str) -> dict[str, Any]:
        try:
            return lineage(store.list(limit=10_000), job_id, asset_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail="에셋을 찾을 수 없습니다.") from error

    @app.get("/api/assets")
    def list_assets(review: str | None = None, kind: str | None = None, favorite: bool | None = None,
                    collection: str | None = None, tag: str | None = None, limit: int = 500) -> dict[str, Any]:
        assets = []
        for job in store.list(limit=2000):
            # 점검 작업이 남긴 파일은 보관함의 에셋이 아니다.
            if job["recipe"] in DIAGNOSTIC_RECIPES:
                continue
            for asset in job["assets"]:
                if (review and asset["review"] != review) or (kind and asset["kind"] != kind):
                    continue
                if (favorite is not None and bool(asset.get("favorite")) != favorite) or (
                        collection is not None and (asset.get("collection") or "") != collection) or (
                        tag and tag not in (asset.get("tags") or [])):
                    continue
                assets.append({**asset, "jobId": job["id"], "jobTitle": job["title"], "recipe": job["recipe"]})
        return {"assets": assets[: max(1, min(limit, 2000))]}

    @app.get("/api/storage")
    def get_storage() -> dict[str, Any]:
        return storage_report(store, store.list(limit=10_000))

    @app.get("/api/jobs/{job_id}/storage")
    def get_job_storage(job_id: str) -> dict[str, Any]:
        """작업 폴더의 파일 분류. 앱이 중간 파일을 휴지통으로 보내기 전에 여기서 다시 확인한다."""
        try:
            job = store.load(job_id)
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.") from error
        referenced, active_referenced = job_dependents(store, store.list(limit=None))
        return {**job_storage(store.job_dir(job_id), job),
                "active": job["state"] in ACTIVE_STATES or store.process_in_use(job_id),
                "usedBy": sorted(referenced.get(job_id, set())),
                "activeUsedBy": sorted(active_referenced.get(job_id, set())),
                "trashReserved": bool(job.get("trashReservation"))}

    @app.post("/api/jobs/{job_id}/trash/reserve")
    def reserve_trash(job_id: str, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        token = payload.get("token", secrets.token_hex(16))
        owner_pid = payload.get("ownerPid")
        if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token):
            raise HTTPException(status_code=400, detail="정리 예약 값을 확인해 주세요.")
        if owner_pid is not None and (isinstance(owner_pid, bool) or not isinstance(owner_pid, int) or owner_pid <= 0):
            raise HTTPException(status_code=400, detail="정리 요청 소유자를 확인해 주세요.")
        paths = payload.get("paths")
        if paths is not None and (not isinstance(paths, list) or not paths
                                  or not all(isinstance(path, str) for path in paths)):
            raise HTTPException(status_code=400, detail="정리할 파일은 경로 목록이어야 합니다.")

        def validate(job):
            _, active_referenced = job_dependents(store, store.list(limit=None))
            if active_referenced.get(job_id):
                raise JobBusy("대기 또는 진행 중인 작업이 이 원본을 사용합니다. 완료 후 정리해 주세요.")
            if paths is not None:
                allowed = {item["path"] for item in job_storage(store.job_dir(job_id), job)["files"]
                           if item["category"] == "intermediate"}
                if not set(paths) <= allowed:
                    raise PresetError("생성 중간 파일만 정리할 수 있습니다.")

        try:
            store.reserve_trash(job_id, token, validate=validate, paths=paths, owner_pid=owner_pid)
            return {"token": token, "paths": paths}
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.") from error
        except JobBusy as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except PresetError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.post("/api/jobs/{job_id}/trash/finish")
    def finish_trash(job_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, bool]:
        token = payload.get("token")
        failed = payload.get("failed", False)
        if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token) or not isinstance(failed, bool):
            raise HTTPException(status_code=400, detail="정리 예약 값을 확인해 주세요.")
        try:
            store.finish_trash(job_id, token, failed=failed)
            return {"ok": True}
        except JobBusy as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.") from error

    @app.get("/files/{job_id}/{relative:path}")
    def job_file(job_id: str, relative: str) -> FileResponse:
        try:
            return FileResponse(store.resolve_file(job_id, relative))
        except JobNotFound as error:
            raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다.") from error

    @app.get("/vendor/model-viewer.min.js")
    def model_viewer() -> FileResponse:
        if not MODEL_VIEWER_JS.exists():
            raise HTTPException(status_code=404, detail="npm install 후 3D 미리보기를 쓸 수 있습니다.")
        return FileResponse(MODEL_VIEWER_JS, media_type="text/javascript")

    # 화면의 `../shared/x.mjs` import는 URL 루트에서 `/shared/x.mjs`가 된다.
    if SHARED_DIR.is_dir():
        app.mount("/shared", StaticFiles(directory=SHARED_DIR), name="shared")
    if RENDERER_DIR.is_dir():
        app.mount("/", StaticFiles(directory=RENDERER_DIR, html=True), name="renderer")
    return app


def serve(port: int) -> None:
    import uvicorn

    server: uvicorn.Server | None = None

    def request_stop() -> None:
        if server is not None:
            server.should_exit = True  # SIGTERM과 같은 정상 종료 경로(lifespan → runner.shutdown)

    server = uvicorn.Server(uvicorn.Config(create_app(request_stop=request_stop), host="127.0.0.1", port=port,
                                           log_level="warning"))
    server.run()
