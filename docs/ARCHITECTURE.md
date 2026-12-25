# 아키텍처와 데이터 계약

## 책임과 코드 위치

실행법은 [README](../README.md)에 있다.

| 위치 | 책임 |
| --- | --- |
| `src/local_assets_engine/server.py` | 127.0.0.1 HTTP API, 화면·작업 파일 제공, 호스트·출처 검사 |
| `src/local_assets_engine/runner.py` | 한 줄 작업 실행, 단계 기록(`Stage`), 중지·종료 처리 |
| `src/local_assets_engine/measure.py` | 단계 프로세스 실행, 출력 스트리밍, 진행률 해석, `/usr/bin/time -l` 측정 |
| `src/local_assets_engine/jobs.py` | `job.json` 원자적 기록, 재시작 복구, 파일 경로 검증 |
| `src/local_assets_engine/recipes/` | 레시피별 입력 검증(`prepare`)과 단계 조립(`run`), 요청 스키마(`schemas.py`), 점검 레시피(`selftest.py`) |
| `src/local_assets_engine/tools/` | 엔진 환경에서 도는 단계 프로세스: BiRefNet, Blender 정리, 프리비즈 렌더, 지형 타일 합성(`terrain_tile`), 스캔 원본 준비(`scan_prepare`), 나무 텍스처(`tree_textures`)·나무 만들기(`tree_build`) |
| `src/local_assets_engine/materials.py` | `presets.json`에 URL·md5로 고정한 CC0 스캔(건축 키트 재질, `scanLibrary`의 질감·모델·잎)의 내려받기와 확인 |
| `src/local_assets_engine/workers/trellis_runner.py` | TRELLIS 환경에서 generate.py를 감싸 실행 |
| `src/local_assets_engine/workers/trellis_infer.py`, `mesh_extract.py` | 감축 전 형상·복셀 PBR 저장, 동일 결과의 벡터화 연결 추출 |
| `src/local_assets_engine/workers/quality_*.py` | 원본 표면 재구성, 형상 오차 제한 감축, 최종 UV·PBR 굽기 |
| `src/local_assets_engine/workers/gltf_export.py` | 좌표·UV·PBR GLB 계약, 이전 KDTree 원본 복구 |
| `src/local_assets_engine/workers/video_runner.py` | 영상 환경에서 선택 모델 Wan2.2 TI2V(원본 일정, 타일 복원 옵션)를 diffusers(MPS)로 실행, 파이프라인에 보낸 값 기록 |
| `src/local_assets_engine/workers/ltx_runner.py` | LTX 환경에서 기본 모델 LTX-2.5를 Lightricks 공식 DFR 파이프라인(MPS)으로 실행(미리보기·최종 2배), 파이프라인에 보낸 값 기록 |
| `src/local_assets_engine/workers/h3_runner.py` | H3 환경에서 선택 모델 MiniMax H3(영상·소리)를 diffusers Modular 파이프라인(MPS)으로 세 단계에 나눠 실행, 파이프라인에 보낸 값 기록 |
| `src/local_assets_engine/uploads.py` | 20MB·1,677만 픽셀 이하 로컬 이미지 가져오기, 경로 없는 ID |
| `tools/asset_edit.py`, `tools/edit_pixels.mjs` | 측정 프로세스에서 표면 편집 적용, 원본 형상 버퍼 보존 |
| `electron-app/shared/editing.mjs`, `glb.mjs` | 미리보기·최종 저장이 공유하는 레이어 합성(`renderEdit`)·영역 마스크·표면 투영과 GLB 읽기 |
| `electron-app/renderer/editor.js`, `edit-preview.js`, `drafts.js` | 편집 공간(레이어·손잡이·브러시·작업 내역), 미리보기 Worker, 로컬 임시 편집 보관 |
| `src/local_assets_engine/library.py` | 즐겨찾기·태그·컬렉션 검증, 버전 계보, 작업 폴더 파일 분류(보관 용량) |
| `src/local_assets_engine/imaging.py` | 모델 없는 이미지 후처리: 캔버스 맞춤, 영상 첫 프레임 자르기, 픽셀화, 자동 검사 |
| `presets.py`, `config/presets.json` | 이미지·영상 모델, 종류 프리셋, 3D 기본값, 영상 카메라 선택지 |
| `doctor.py`, `bench.py`, `cli.py` | 진단, 측정 요약, 명령줄 |
| `fingerprint.py`, `electron-app/main/fingerprint.mjs` | 엔진 코드 지문(`health.build`). 두 구현이 같은 값을 낸다 |
| `estimates.py` | 같은 생성 조건의 성공 기록 중앙값과 대기열 완료 예상 |
| `electron-app/renderer/library-batch.js` | 에셋 다중 선택, 일괄 정리, 작업 단위 휴지통 확인 |
| `electron-app/main/` | 엔진 수명(`engine.mjs`), 창, IPC, 서비스 조립 |
| `electron-app/renderer/` | 화면. 엔진이 `/`로 제공한다 |
| `electron-app/shared/` | 요청 조립·표시 형식 같은 공통 계산. 엔진이 `/shared`로 제공한다 |

## 프로세스 구조

```text
Electron main ──spawn──▶ 엔진 서버 (.venv, Python 3.13, 127.0.0.1:47831)
BrowserWindow ──HTTP───▶   화면 · API · /files
javis · CLI   ──HTTP───▶        │
                           러너 스레드 (한 번에 한 작업)
                                │  단계마다 /usr/bin/time -l 아래 별도 프로세스
     ┌──────────────┬───────────┴────────┬─────────────────────────┬─────────────────┐
  mflux 이미지   tools.remove_bg     workers/trellis_runner     tools.blender_post   gltfpack
  (.venv)        (.venv, torch MPS)  (trellis-mac/.venv 3.11)   (.venv, bpy)
     ├─ workers/video_runner (engines/video/.venv 3.13, diffusers · torch MPS)
     ├─ workers/ltx_runner (engines/ltx-2/.venv 3.13, 공식 LTX-2 코드 · torch MPS)
     └─ workers/h3_runner (engines/minimax-h3/.venv 3.13, diffusers Modular · torch MPS)
```

- 앱은 이미 응답하는 엔진이 있으면 그대로 쓰고, 직접 띄운 엔진만 앱이 끝날 때 끈다.
- 엔진은 시작할 때 `src/local_assets_engine` 아래 파일과 `config/presets.json`의 내용 지문(경로 순서로 파일별
  SHA-256을 이어 해시한 앞 16자리, `__pycache__`·`.pyc`·점 파일 제외)을 `health.build`에 낸다. `version`은 고정 값이라
  코드가 바뀐 엔진을 가려내지 못하기 때문이다. 앱(`main/fingerprint.mjs`)과 CLI(`fingerprint.py`)는 같은 계산으로
  저장소의 지금 지문을 구한다. 앱은 연결할 때, CLI의 `run`은 작업을 넣기 전에 비교한다.
- 지문이 다르거나 없으면(이전 엔진) 앱은 그 엔진이 한가할 때(`busy` 거짓)만 다시 시작을 묻는다. 바쁘면 묻지 않고
  기다렸다가 작업이 끝난 뒤 5초 감시에서 한 번 묻는다. 동의하면 `POST /api/shutdown`으로 엔진이 스스로 끝나게 하고
  `health`가 끊긴 뒤 저장소 코드로 새로 띄운다. 앱이 띄우지 않은 엔진도 같다. 엔진은 작업 제출과 같은 잠금 안에서
  진행·대기 작업이 없는지 보고 새 작업을 닫는다. 그사이 들어온 작업이 있으면 409로 거절하고 계속 돌며, 끄기로 한 뒤의
  제출은 400으로 받지 않는다(기록이 생기지 않는다). 그대로 쓰기를 고르면 환경
  화면에 다른 코드의 엔진이라고 표시한다. CLI는 경고하고 `stop-engine`(같은 API)을 알려 줄 뿐 엔진을 바꾸지 않는다.
  앱을 연 동안 코드를 고친 것은 다음 연결에서 가려낸다.
- 화면(HTML·JS·CSS)은 엔진이 저장소에서 바로 내보내며 `Cache-Control: no-store`를 붙이고, 앱도
  화면을 띄울 때마다 창 캐시를 비운다. 작업 결과(`/files/`)와 벤더 스크립트는 캐시를 허용한다.
- 창의 기본 앱 열기는 작업 폴더 안의 `.blend`만 받는다(`assets:open-blend`).
- 휴지통 보내기(`assets:trash-intermediate`, `assets:trash-job`)는 main이 엔진의
  `GET /api/jobs/{id}/storage`를 다시 읽어 진행 중이 아닌지, 요청한 경로가 `intermediate`로
  분류됐는지 확인하고 이동 직전 예약한다. 새 작업 등록과 이동 예약은 같은 namespace 잠금에서
  처리하므로 대기·진행 작업이 사용하는 원본을 옮길 수 없다. main이 `shell.trashItem`을 호출하고
  완료·실패를 알려 예약을 해제한다. 앱이 요청 전에 token을 만들어 같은 token으로 재시도하고,
  응답을 잃어도 완료 요청을 보존해 재연결 때 재전송한다. 엔진은 `.trash-finished/`에 완료 token을
  남겨 늦게 도착한 예약이 다시 잠금을 만들지 못하게 한다. IPC는 실제 mainFrame의 studio와 제한된 시작 화면만
  받으며 실제 파일 경로도 다시 검사한다. 지우지 않으므로 Finder 휴지통에서 되살린다.
- 창에는 제목 막대가 없다(`hiddenInset`). 맨 위 28px 띠와 화면 머리글이 `-webkit-app-region: drag`이고
  단추·입력·팝업은 `no-drag`다. 끌기 띠는 문서 맨 앞에 있어 뒤에 오는 `no-drag` 요소가 영역을 뚫는다.
- 엔진과 독립 CLI의 SIGTERM·SIGINT는 진행 작업을 중지한다. 엔진이 멈추며 끝낸 실행·대기 작업은 `failed` ·
  `interrupted`로 닫고, `cancelled`는 취소 요청(API의 `cancel`, 앱의 중지 단추, 독립 CLI의 Ctrl+C)에만 쓴다.
  멈추기 전에 취소 요청이 온 작업은 `cancelled`로 둔다. `/usr/bin/time -l`의 자식은 작은
  exec shim에서 별도 세션을 만든 뒤 실제 단계 명령으로 교체된다. 단계 그룹에만 SIGTERM을,
  3초 뒤에도 남으면 SIGKILL을 보낸다. time은 자식을 수거하고 측정을 출력할 때까지 유지한다.
  부모가 먼저 끝나도 남은 자식을 정리한 뒤 다음 작업을 허용한다. 작업별 `.process.lock`도
  자식에게 상속하여 부모 급사 후 기록이 실패로 닫혀도 살아 있는 단계와 그 입력의 이동을 막는다.
- 엔진이 시작할 때 `queued`·`running`으로 남은 작업은 `failed` · `interrupted`로 닫는다. 어느 쪽도 다시
  실행하지 않는다. 끝난 `selftest` 작업의 기록과 폴더도 이때 지운다.
- 단, 다른 프로세스가 지금 돌리고 있는 작업은 닫지 않는다. 작업을 시작할 때 `owner`에
  프로세스 번호를 적고 기록을 쓸 때마다 `heartbeat`를 갱신하므로, 그 프로세스가 살아
  있고 하트비트가 3분 안쪽이면 남의 작업으로 보고 건너뛴다. 앱과 CLI가 각자 엔진을
  띄울 수 있어서, 이 검사가 없으면 앱을 여는 것만으로 CLI가 돌리던 생성이 끊긴다.
- 같은 출력 저장소의 `.engine.lock`을 프로세스 사이에서 공유한다. 독립 CLI와 앱도 생성·후처리를
  동시에 실행하지 않는다. 사용자·기기의 `~/Library/Caches/local-assets-engine/generation.lock`(Mac)을
  함께 잡아 다른 출력 저장소·체크아웃도 직렬화한다. 잠금 FD는 단계에 상속해 제어 프로세스가
  강제 종료돼도 단계 종료까지 유지한다. 제출 시 queued와 owner를 함께 기록하며 대기열도
  하트비트를 유지하고 다른 엔진의 중지 요청을 읽는다.
- 모델은 서버 프로세스에 올리지 않는다. 레시피는 torch·bpy를 import하지 않고, 모델은
  단계 프로세스 안에서만 불러온다.

## 의존성 규칙

- Electron은 `electron-app/main.mjs`에서만 import해 서비스에 주입한다.
- `main`과 `renderer`는 서로의 구현을 import하지 않는다. `shared`는 상위 계층을 참조하지 않는다.
- renderer의 의존성 전체에 Node·Electron이 없어야 한다. 파일 고르기, Finder 열기,
  끌어다 놓은 파일 경로는 preload의 `window.assetsStudio`로만 쓴다.
- 화면의 `../shared/x.mjs` import는 URL에서 `/shared/x.mjs`가 된다. model-viewer는
  `/vendor/model-viewer.min.js`로 제공하며 없으면 3D 미리보기만 빠진다.
- `workers/`는 TRELLIS·영상 환경에서 실행되므로 `local_assets_engine`을 import하지 않는다. 엔진의 doctor는
  `video_runner`·`ltx_runner`·`h3_runner`의 표준 라이브러리 함수(`missing_weight_files`, `missing_files`)만 가져다 쓰고, torch·diffusers·LTX
  패키지는 함수 안에서만 import한다.
- `npm run check:architecture`가 경로 단절·계층 역참조·순환·화면 의존성을 검사한다.

## HTTP API

| 메서드·경로 | 내용 |
| --- | --- |
| `GET /api/health` | `{ok, engine: "assets", version, contract: 0, busy, busyBy?, currentJob, outputDir, build: {fingerprint, root}}`. `contract`는 지키는 엔진 계약 버전. `build`는 엔진이 시작할 때 불러온 코드의 지문과 그 체크아웃 경로(위 프로세스 구조). `currentJob`은 이 출력 저장소에서 살아 있는 프로세스가 돌리는 작업(독립 CLI 포함)의 ID. `busy`는 그 작업이 있거나, 기록에 없는 누군가가 기기의 생성 차선 잠금(`generation.lock`)을 쥐고 있으면 참이다. 다른 체크아웃의 엔진, 제어 프로세스를 잃고 남은 단계가 여기에 걸리며 그때 `busyBy`가 `lane:generation.lock`이다 |
| `GET /api/recipes` | 받는 일의 목록: `{recipes: [{name, label, paramsSchema, needsReview}]}` |
| `POST /api/shutdown` | 진행·대기 작업이 없고 `busy`가 거짓일 때만 새 작업을 닫고 응답 뒤 엔진을 끝낸다(`{ok: true}`). 바쁘면 409와 그 작업, `serve`로 띄우지 않은 앱 객체는 503 |
| `GET /api/doctor?deep=true` | 진단. `deep`은 하위 프로세스 검사(MPS, TRELLIS Metal)를 포함. 별도 프로세스(`doctor --json`)에서 돌려 결과만 받는다. 엔진 안에서 돌리면 가중치 파일 검사의 메모리(약 50MB → 400MB)가 재시작 전까지 남았다 |
| `POST /api/uploads` | PNG/JPG/WEBP 바이트를 검증·정규화하고 로컬 이미지 ID 반환 |
| `GET /uploads/{id}` | 해당 이미지 PNG. ID로만 조회, 경로 입력 불가 |
| `GET /api/presets` | `config/presets.json` |
| `GET /api/bench` | 단계·조건별 줄: `{rows: [{stage, label, variant, differs, runs, medianSeconds, maxSeconds, maxPeakMemoryBytes, maxPeakSwapBytes, minFreePercent, systemRuns, maxThermalPressure, heavyThermalPercent, thermalRuns}]}`. 아래 단계와 측정 참고 |
| `GET /api/estimates` | 진행·대기 작업별 표본 수·처리 중앙값·남은 시간·대기 시간·완료 예상(초), 추정 불가는 null |
| `GET /api/jobs?limit=100` | 최근 작업 |
| `POST /api/jobs` | `{recipe, params}`를 검증해 대기열에 넣는다. 입력 오류는 400 |
| `GET /api/jobs/{id}` | 작업 기록 |
| `POST /api/jobs/{id}/cancel` | 대기 작업은 바로 취소, 진행 작업은 중지 요청 |
| `POST /api/jobs/{id}/assets/{assetId}/review` | `{status}`: `pending`, `approved`, `rejected`. 앱은 프리비즈 컷에만 쓴다 |
| `POST /api/jobs/{id}/findings/{findingId}/review` | `{status}`: `pending`, `cleared`. 사람이 그 자리를 확인했음을 기록한다. 모르는 값은 400, 없는 항목은 404 |
| `POST /api/jobs/{id}/assets/{assetId}/library` | `{favorite?, tags?, addTags?, removeTags?, collection?, note?}`. 태그 교체·추가·제거 중 하나만 받는다. 태그 20개·40자, 컬렉션 60자, 메모 500자. 빈 값은 필드를 지운다 |
| `GET /api/jobs/{id}/assets/{assetId}/versions` | 이 이미지·메시의 원본부터 모든 파생 버전: `{current, root, versions[{key, parent, depth, relation, summary, ...}]}` |
| `GET /api/assets?review=&kind=&favorite=&collection=&tag=` | 작업을 가로지른 에셋 목록 |
| `GET /api/storage` | 분류별 합계와 작업별 크기, 다른 작업이 원본으로 쓰는지(`usedBy`), 중간 파일 목록 |
| `GET /api/jobs/{id}/storage` | 작업 폴더의 파일별 크기·분류와 `active` |
| `POST /api/jobs/{id}/trash/reserve` | `{token?, paths?, ownerPid?}`. 32자리 hex token으로 전체 작업 또는 중간 파일 이동 예약. 같은 요청의 재전송은 멱등 처리. 사용 중 원본·완료 token은 409 |
| `POST /api/jobs/{id}/trash/finish` | `{token, failed?}`. 이동 완료·실패·응답 유실 후 예약 해제와 완료 token 기록. 다른 token의 예약은 유지 |
| `GET /files/{id}/{path}` | 해당 작업 폴더 안의 파일만 제공 |

`health`의 `engine`·`contract`, `/api/recipes`, 작업 API(`/api/jobs`와 그 아래 `cancel`·`review`), 작업 기록의
`dir`·`findings`·`errorCode`, `selftest` 레시피는 arkAgent가 tts·music·assets 엔진에 똑같이 요구하는 계약이다.
원문은 `arkAgent/docs/ENGINE-CONTRACT.md`이고, 엔진을 띄운 뒤 `uv run --project <arkAgent 경로> ark-engine-check
http://127.0.0.1:47831`로 확인한다. 검사는 `selftest`만 쓰므로 모델을 올리지 않는다. 나머지 API와 `health`의 `build`
같은 추가 필드는 이 엔진 고유다.

Host가 `127.0.0.1`·`localhost`가 아니거나 Origin의 scheme·host·port가 요청과 다르면 403으로
거절한다. `Origin: null`과 다른 사이트의 Fetch Metadata도 거절한다. Origin 없는 로컬 CLI는 지원한다.

### 레시피 입력

| 레시피 | 입력 | 기본값 |
| --- | --- | --- |
| `image` | `subject`(필수), `preset`, `style`, `imageModel`(등록된 모델 id), `count` 1~8, `seed`, `width`·`height` 256~2048(16의 배수로 내림), `removeBackground` | `item-icon`, 4장, 프리셋 크기 |
| `text-to-3d` | `image` 입력과 3D 입력. 자동 검사를 통과한 첫 컨셉 이미지로 3D를 만든다 | `prop-3d`, 1장 |
| `image-to-3d` | `imagePath`(절대 경로), `uploadId`, 또는 `source: {jobId, assetId}`, 3D 입력, `removeBackground` | 배경 제거 켬 |
| `repair-mesh` | `source: {jobId, assetId}`(완료된 이전 KDTree 메시) | 원본의 시드·해상도·면 수·크기 유지 |
| `refine-mesh` | `source: {jobId, assetId}`(감축 전 원본이 있는 완료된 메시), 3D 출력 설정 | 원래 시드·형상 해상도, 현재 품질 기본값 |
| `game-asset` | `source: {jobId, assetId}`(완료된 품질본 메시), `targetFaces` 100~200,000, `textureSize` 512·1024·2048·4096, `ao`, `lods` 1~3, `flatten`, `matchInput`, `sizeMeters` 0.01~1,000(가장 긴 변), `upright`, `name`(영문 소문자·숫자·`_`, 40자 이하) | `presets.json`의 `mesh.gameAsset`(3,000, 1024, AO 켬, 1단계, 형상 그대로, 입력 그림이 있으면 색을 맞춤, `asset`), 크기는 품질본의 `sizeMeters`, 세우지 않음 |
| `building-kit` | `name`(영문 소문자·숫자·`_`, 24자 이하), `pieces`(아래 부품 중 고름), `seed`, `atlasWidth` 1024·2048·4096, `cellMeters`, `storyMeters`, `wallThickness`, `referenceImage`(검수판용 경로) | `presets.json`의 `buildingKit`(`wood`, 10종 전부, 7, 2048, 4m, 3m, 0.25m) |
| `terrain-texture` | `preset`(필수, `terrain.presets`), `name`, `layer`(질감 스캔 id), `roughness` [낮음, 높음], `patch` `{scan, coverage 0.02~0.9, noiseMeters, roughness}` 또는 null, `tileMeters` 0.25~32, `size` 1024·2048·4096, `seed`, `patchMeters`, `flatten` 0~1, `flattenMeters`, `grade` `{hueShift, saturation, value, maxSaturation}` | 프리셋 값, 2048, 시드 1, 조각 0.5m, 얼룩 0.5·0.6m |
| `scan-mesh` | `scan`(필수, 모델 스캔 id), `heightMeters`(필수, 땅 위 높이) 0.02~50, `widthMeters`(가장 긴 가로), `bury` 0~0.6, `yaw`, `saturation` 0~2, `value` 0.5~1.5, `name` | 바닥 5% 자름, 돌리지 않음, 색 그대로 |
| `tree` | `preset`(필수, `trees.presets`), `name`(영문 소문자·숫자·`_`, 24자 이하), `seed`, `heightMeters` 2~40, `dbhMeters` 0.05~2.5, `triangles`(LOD0 목표) 1,000~20,000 | 프리셋 값(참나무 13m·0.7m·5,200, 밝은 수피 11.7m·0.4m·3,800, 전나무 11.5m·0.6m·4,800) |
| 3D 입력 | `pipelineType` `512`·`1024`·`1024_cascade`, `textureSize` 512·1024·2048·4096, `targetFaces` 0~1,000,000(0은 줄이지 않음), `gameFaces` 0~1,000,000(0은 게임용 생략), `gameTextureSize`, `sizeMeters`, `meshSeed` | `1024`, 4096, 1,000,000, 게임용 생략(`gameFaces: 0`), 1.0m |
| `import-image` | `uploadId`, `name` | 이미지를 새 에셋으로 등록 |
| `edit-asset` | `source`, `name`, `plan`(아래 편집 계약), `replaceEdits` | 원본 보존, 새 버전 생성. 컬렉션·태그는 원본에서 이어받는다 |
| `previz` | `preset`(샷 프리셋), `assets` 1~8개 배치, `shots`(앱에서 고친 컷 목록, 없으면 프리셋 그대로), `renderer`, `width`·`height`, `fps` 6~30, `samples`, `aux`, `animatic`, `ground`, `clay` | `game-trailer`, `eevee`, 960×540, 12fps, 16, `keys`, 모두 켬 |
| 컷 항목 | `id`(영문·숫자·-·_ 32자), `label`, `purpose`, `move`, `focus`(`hero`·`scene`·에셋 id), `lens`·`lensEnd` 8~300, `seconds` 0.2~60, `ease`, `framing`(`distance`·`azimuth`·`height`·`targetHeight`·`roll`와 각 `...End`, `targetOffset`) | 프리셋 값 |
| 배치 항목 | `source: {jobId, assetId}`(완성된 메시), `path`(GLB·glTF 절대 경로), `standin`(대역 id) 중 하나, `id`, `position` [x, y, z] 미터, `yaw` 도, `scale`. 대역은 `size` [가로, 깊이, 높이] 미터 0.05~500 | 원점, 0도, 1.0, 카탈로그 치수 |
| `text-to-video` | `subject`(필수), `motion`, `camera`, `style`, `preset`(`kind: "video"` 프리셋), `imageModel`, `seed`, `concept`, `videoPrompt`, `negativePrompt`, 영상 입력 | `video-cinematic`, 컨셉 이미지 1장, `concept: true` |
| `image-to-video` | `uploadId`, `imagePath`(절대 경로), `source: {jobId, assetId}`(이미지) 중 하나, `subject`(없으면 원본의 설명·파일 이름), `motion`, `camera`, `style`, `seed`, `videoPrompt`, `negativePrompt`, 영상 입력 | 원본이 세로면 세로 크기 |
| `selftest` | `steps` 1~10, `stepSeconds` 0~30, `failAt`(1부터 세는 단계 번호, `steps` 이하) | 2단계, 단계당 0.5초, 실패 없음 |
| 영상 입력 | `videoModel`(등록된 id), `videoQuality`(모델의 `qualities` id, LTX만: `previz`·`final`), `width`·`height` 256~2048은 장면 크기(모델의 `sizeMultiple` — Wan·H3 32, LTX 64 — 의 배수로 내림, 곱이 `maxPixels` 이하), `frames`는 모델의 프레임 격자 `frameMultiple`·n + `frameOffset`(기본 1)으로 내린다: Wan 4k+1, LTX 8k+1, H3 17n+5. 범위는 `minFrames`(기본 `frameMultiple`+`frameOffset`, H3 124)~`maxFrames`(Wan 121, LTX 481, H3 345). `steps` 1~100, `guidance` 1~20. LTX DFR은 `steps`·`guidance`가 모델 값과 같아야 하고 `negativePrompt`를 받지 않는다(다르면 400). H3(CFG 증류)는 `guidance` 1.0만, `negativePrompt` 없이, `steps` 2 이상을 받는다(HyperFlow는 9만). Wan에 `videoQuality`를 주면 400. `camera`는 `{shot, angle, move}`에 `video.camera`의 id | 모델 설정: 기본 LTX 1920×1088(세로 1088×1920)·`previz`·8 + 3스텝·1.0·없음·121프레임, Wan 1280×704·50스텝·5.0·공식 부정 프롬프트·121프레임, H3 1344×768·50스텝·1.0·없음·124프레임. 모두 24fps |

후보 시드는 시작 시드부터 1씩 늘린다. 시드를 비우면 엔진이 무작위로 정하고 기록한다.

`paramsSchema`(JSON Schema)는 `recipes/schemas.py`가 위 표의 검증과 같은 상수·프리셋 목록으로 만든다. 값은 JSON의
제 타입으로 적는다. 검증(`prepare`)이 기준이라, 문자열로 쓴 숫자·불리언과 모르는 키는 스키마와 달리 계속 받는다.
다른 입력에 따라 달라지는 한계(영상 가로×세로, 후보 수만큼의 시드 여유, 자르기 영역의 합)와 있어야 하는 파일은
`description`에만 적는다. `tests/test_recipe_schemas.py`가 스키마의 범위·선택지·길이·기본값·필수 키를 실제 검증에
넣어 본다. `needsReview`는 결과 에셋을 사람이 보고 판단해야 하는지다. 고른 파일을 그대로 등록하는 `import-image`와
`selftest`만 거짓이다.

`selftest`는 모델 없이 대기열·측정·취소·실패 기록을 확인하는 점검 레시피다. 단계마다
`python -m local_assets_engine.tools.selftest_step`을 생성 단계와 같은 측정 경로로 돌리고, `selftest/report.txt`
에셋 하나와 표본 `findings` 하나를 남긴다. `failAt` 단계에서는 프로세스가 실패로 끝난다. 점검 작업은 결과물이 아니라
보관함(`/api/assets`)·측정 집계(`bench`)·앱의 작업 목록과 완료 알림에서 빼고, 엔진이 시작할 때 끝난 것을 지운다.

2D 카테고리는 `imageCategories`(게임·실사·애니), 종류는 `presets[].category`다. 카테고리 없는 기존 2D
프리셋은 게임으로 표시한다. `imageModel`은 기존 기본 모델 객체, `imageModels`는 추가 선택지 목록이다.
모델 선택 우선순위는 요청의 `imageModel` → 프리셋의 `imageModel` → 공통 기본이다. 요청 준비 단계가
서버 설정에서 `imageModelConfig`를 복사해 저장하고 실행은 그 스냅샷을 쓴다. 클라이언트가 보낸 모델 설정은
받지 않는다. `modelArg`는 mflux의 `--model`에 명시적으로 전달한다. 새 실사·애니 프리셋은 배경 제거를
기본으로 끄며, 기존 게임·3D의 모델·스텝·해상도는 유지한다. 이미지 메타에 `category`도 기록한다.

프리셋의 `canvas.anchor`가 `bottom`이면 식생 카드로 마감한다(`foliage-card`). `decontaminate`는 원본 테두리의 중앙값을
배경색으로 보고 반투명 가장자리에서 걷어 낸다(색 = (관측 − (1 − α)·배경) / α). 투명도 24 넘는 픽셀의 아래 4% 줄에서 무게
중심을 밑동으로 잡아 아래 가장자리 가운데에 두고, 식물 높이가 캔버스의 `fill`(0.9)이 되게 맞춘다. 밑동을 가운데에 둔 채
옆으로 넘치면 더 작게 줄이고 실제 높이 비율을 `checks.card.fill`에 남긴다. `grade`는 선형 빛에서 밑동 쪽을 `baseGain`배로
어둡게, 끝 쪽을 `tipWarmth`만큼 밝고 노랗게 바꾼다. 마지막으로 완전 투명 픽셀의 색을 가장 가까운 불투명 색으로 채워(push-pull)
필터링·밉맵에서 테두리가 검거나 희게 번지지 않게 한다. 알파는 바꾸지 않는다.

## 작업 기록

`output/jobs/<작업 ID>/job.json`이 작업의 단일 기록이다.

```json
{
  "id": "20260916-013000-ab12",
  "recipe": "image",
  "title": "아이템 아이콘 · red potion",
  "params": { "preset": "item-icon", "subject": "red potion", "prompt": "red potion, game item icon, ...", "seeds": [7, 8, 9, 10] },
  "dir": "/Users/me/local-assets-engine/output/jobs/20260916-013000-ab12",
  "state": "done",
  "createdAt": "2026-09-16T01:30:00+09:00",
  "startedAt": "2026-09-16T01:30:00+09:00",
  "finishedAt": "2026-09-16T01:31:12+09:00",
  "stages": [
    {
      "name": "generate", "label": "이미지 생성", "state": "done", "progress": 1.0, "detail": null,
      "seconds": 58.4, "peakMemoryBytes": 20000000000,
      "processes": [{ "command": "mflux-generate-z-image-turbo", "seconds": 58.1, "peakMemoryBytes": 20000000000 }]
    }
  ],
  "assets": [
    {
      "id": "a01", "kind": "image", "role": "candidate", "file": "final/seed-7.png",
      "preview": "final/seed-7.png", "meta": { "seed": 7 }, "review": "pending"
    }
  ],
  "findings": [
    {
      "id": "f01", "severity": "warn", "code": "image.touches_edge", "params": { "coverage": 0.41 },
      "where": "후보 1 · 시드 7", "assetId": "a01", "evidence": ["cutout/candidate_seed_7.png"]
    }
  ],
  "error": null,
  "errorCode": null,
  "logTail": []
}
```

| 필드 | 값 |
| --- | --- |
| `dir` | 작업 폴더의 절대 경로. 읽을 때 붙이고 `job.json`에는 적지 않는다. 출력 폴더를 옮겨도 틀려지지 않는다 |
| `state` | `queued`, `running`, `cancelling`, `done`, `failed`, `cancelled` |
| `stages[].state` | `running`, `done`, `failed`, `cancelled`, `skipped` |
| `findings[]` | 자동 검사가 사람에게 보라고 올린 곳: `{id, severity, code, params, where, assetId, evidence, review}`. `severity`는 `fail`(다시 만들어야 함)·`warn`(사람이 확인), `evidence`는 작업 폴더 기준 경로. 에셋의 `review`를 바꾸지 않는다 |
| `findings[].review`·`reviewedAt` | `pending`(새 항목), `cleared`(사람이 그 자리를 확인함). 사람만 바꾼다. 필드 없는 이전 기록은 `pending`으로 읽는다 |
| `errorCode` | `failed`일 때 `invalid_input`, `out_of_memory`, `interrupted`, `engine_error` 중 하나. 그 밖의 상태는 `null` |
| `owner` | 실행·대기를 맡은 `{pid, heartbeat}`. 시작 복구가 살아 있는 다른 엔진의 작업을 닫지 않게 한다 |
| `hadDownloads` | 실행 시작 때 false, 다운로드 로그를 발견하면 true로 영속 기록. true 또는 필드 없는 과거 기록은 예상 시간 표본에서 제외 |
| `trashReservation` | `{token, createdAt, ownerPid, paths}`. 이동 중 새 원본 사용을 막고 종료된 이동 소유자의 예약은 다음 검사 때 해제 |
| `assets[].kind` / `role` | `image`·`mesh`·`shot`·`video`, 점검 작업의 `text` / `candidate`(2D 후보·프리비즈 샷), `concept`(3D·영상용 컨셉), `final`(메시·영상) |
| `assets[].favorite`·`tags`·`collection`·`note` | 사람이 정리한 값(없으면 필드 자체가 없다). `review`와 따로다. 자동 검사는 이 값을 바꾸지 않는다 |
| 이미지 `meta` | `seed`, `preset`, `prompt`, `model`, `width`, `height`, `checks`(`objectFound`, `coverage`, `touchesEdge`), `error`, `raw` |
| 메시 `meta` | `seed`, `meshModel`, `fovDegrees`·`fovSource`(Pixal3D가 실제로 쓴 화각과 `manual`·`moge-1`), `upright`(카메라 좌표계 모델을 세운 회전·판단 근거), `pipelineType`, `textureSize`, `targetFaces`, `sizeMeters`, `stats`, `variant`(`master`·`game`·`game-asset`·`building-kit`·`tree`), `label`, `name`·`files`·`compareFile`(`game-asset`), `sourceStateFile`, `inspectionFile`, `processingVersion`, `rawFile`, `optimizedFile`, `optimizedBytes`, `source`, `conceptAsset` |
| 샷 `meta` | 아래 프리비즈 계약 참고 |
| 영상 `meta` | 아래 영상 계약 참고 |

`findings`의 `code`와 `params`는 이미 있던 자동 검사의 값이다. 표시 문구가 아니라 판정 근거다.

| `code` | 올리는 때 | `params` |
| --- | --- | --- |
| `image.subject_missing` (`fail`) | 배경을 지운 뒤 남은 물체가 없다(`checks.objectFound`가 거짓) | `coverage` |
| `image.finish_failed` (`fail`) | 캔버스 맞춤·픽셀화가 실패해 정리 전 그림이 결과로 남았다(`meta.error`) | `error` |
| `image.touches_edge` (`warn`) | 배경을 지운 그림에서 물체가 가장자리에 닿았다(`checks.touchesEdge`) | `coverage` |
| `image.final_empty` (`fail`) | 원본 컷에는 물체가 있었지만 정리(캔버스·픽셀화) 뒤 최종 파일(`checks.final`)에 물체가 없다 | `coverage` |
| `image.subject_tiny` (`warn`) | 남은 물체가 64픽셀 또는 면적의 0.05%보다 작거나 짧은 변이 8픽셀 미만이다(`checks.tiny`) | `pixels`, `coverage` |
| `image.overscaled` (`warn`) | 캔버스에 맞추며 8배보다 크게 키웠다(`checks.canvasScale`) | `scale` |
| `image.alpha_not_cutout` (`warn`) | 3D 입력의 알파가 누끼가 아니다(투명 1% 미만 또는 테두리 절반 미만이 투명). 알파를 버리고 배경 제거를 다시 한다 | `removeBackground` |
| `mesh.open_boundary`·`mesh.non_manifold_edges`·`mesh.inconsistent_winding`·`mesh.duplicate_faces` (`warn`) | `stats.topology`의 해당 개수가 0이 아니다 | `count` |
| `mesh.faces_over_target` (`warn`) | 형상을 지키느라 게임용이 목표 면 수를 넘었다(이전 복구 경로는 감축 뒤에도 넘었을 때) | `targetFaces`, `triangles` |
| `mesh.floating_parts`·`mesh.inward_parts`·`mesh.intersecting_parts` (`warn`) | 본체에서 가장 긴 변의 1%보다 떨어진 조각, 어디에도 들지 않았는데 안쪽을 향한 닫힌 부품, 서로 파고들거나 안에 든 바깥 향함 부품이 있다 | `count` |
| `mesh.parts_merged` (`warn`) | 원본에서 떨어져 있던 의미 있는 부품(면적 0.2%·200면 이상) 둘 이상이 재구성의 같은 바깥 면에 대응한다. 좁은 틈이 메워졌을 수 있다 | `merged`, `source`, `reconstructed` |
| `mesh.game_shape_error` (`warn`) | `game-asset`의 저면 메시와 품질본의 보이는 면 사이 95% 표면 거리가 가장 긴 변의 2%를 넘었다 | `p95Meters`, `p95Relative` |
| `mesh.game_geometry_lost` (`warn`) | 품질본에서 보이던 면 표본의 0.1% 이상이 게임용에서 메워지거나 사라졌다(홈·틈·얇은 부분) | `lostFraction`, `lostMaxMeters` |
| `mesh.game_colour_unmatched` (`warn`) | 색을 맞추려 했지만 품질본과 입력 그림의 실루엣이 85%보다 적게 겹쳐 색을 그대로 두었다 | `silhouetteIoU` |
| `mesh.game_lod_torn` (`warn`) | 먼 거리용 단계의 열린 모서리가 1단계의 1.5배와 가장 긴 변의 절반을 더한 길이를 넘었다(이음새가 갈라짐) | `levels`, `openEdgeMeters` |
| `mesh.game_bake_misses` (`warn`) | UV가 덮는 텍셀의 1%보다 많은 곳에서 굽기 광선이 품질본에 닿지 않았다(`game/bake-misses.png`) | `missFraction` |
| `mesh.inward_normals` (`warn`) | `creature-kit`에서 노멀맵이 메시 안쪽을 향하는 표면이 0.1%를 넘었다(텍셀이 엉뚱한 표면으로 옮겨졌거나 기복이 너무 가파름) | `share` |
| `mesh.camp_triangles` (`warn`) | `camp-kit` 부품의 LOD0(빛나는 곳·잎·열매 포함)이 maxmax 가구 예산 2,000 삼각형을 넘었다 | `triangles`, `budget` |
| `mesh.game_export_mismatch` (`fail`) | 내보낸 GLB·FBX를 다시 불러오니 면 수·크기·텍스처 수가 굽은 결과와 다르다 | `problems` |
| `mesh.scan_stretched` (`warn`) | 스캔 원본의 높이:폭을 맞추느라 가로를 20%보다 더 늘리거나 줄였다 | `stretchXY` |
| `mesh.tree_budget` (`warn`) | 나무가 `trees.budget`을 벗어났다: LOD0 삼각형, LOD0 줄기·가지 삼각형, LOD1·2 비율(±0.05), 그루터기 삼각형 | `outside`, `budget` |
| `texture.wrap_seam` (`warn`) | 지형 타일 가장자리를 넘는 밝기·높이 변화가 이웃 픽셀 사이 평균 변화의 1.5배를 넘는다 | `ratio` |
| `texture.neon_green` (`warn`) | 지형 색이나 나무 잎 아틀라스에서 형광 연두(색상 75~140°, 채도 0.55·밝기 0.45 초과) 픽셀이 2%를 넘는다 | `fraction` |

이미지는 `image`·`text-to-3d`·`text-to-video`가 만든 후보·컨셉에, 메시는 생성·재구성·복구 결과와 스캔 원본·나무에, `texture.*`는
지형 레이어와 나무 잎 아틀라스에 올린다. 사람이 직접 고른 편집본·가져온 이미지와 영상·프리비즈에는 올리지 않는다(영상·프리비즈에는 자동 검사가 없다).

`errorCode`는 실패 원인의 분류다.

- `out_of_memory`: 단계 프로세스가 SIGKILL로 끝났거나(`/usr/bin/time`의 `time: signal:` 줄, 이 기기에서는 메모리
  압박) Metal의 `Insufficient Memory`, MPS의 `out of memory`를 남겼다. 엔진이 직접 멈춘 실행은 넣지 않는다.
  Activity Monitor 등에서 사람이 강제 종료한 것과는 구분하지 못한다.
- `interrupted`: 엔진이 멈추거나 다시 시작하며 닫은 작업. 실행 중이던 것과 대기 중이던 것 모두다.
- `invalid_input`: 레시피 실행 중 요청이 설정과 맞지 않게 된 경우(대기하는 사이 프리셋이 사라짐 등). 제출할 때의
  입력 오류는 400으로 끝나 작업 기록이 생기지 않는다.
- `engine_error`: 나머지 전부. 단계 프로세스 안에서 드러난 입력 문제(편집을 지원하지 않는 메시 등)도 여기다.

`findings`·`errorCode`가 생기기 전의 기록은 읽을 때 `findings: []`를 채우고, 실패 기록의 `errorCode`는 저장된
`error` 문구로 정한다(재시작 문구는 `interrupted`, 메모리 부족 진단은 `out_of_memory`, 그 밖은 `engine_error`).
읽기만으로 파일을 고쳐 쓰지 않으며, 다음 수정 때 함께 저장된다.

- 러너와 API가 같은 기록을 고치므로 모든 수정은 `JobStore.update`에서 작업별 파일 잠금과
  스레드 잠금을 잡고 다시 읽은 뒤 임시 파일에 쓰고 교체한다.
- 파일 경로는 작업 폴더 기준 상대 경로다. `resolve_file`이 폴더 밖 경로를 막는다.
- 작업 폴더 자체와 기록 파일의 symlink도 거절한다. 기록 읽기·교체는 검증한 디렉터리 FD를 기준으로 한다.
- 진행률은 최대 0.5초 간격으로 기록한다. 진행 막대 줄은 `job.log`에 남기지 않는다.

## 단계와 측정

| 단계 | 프로세스 | 진행률 출처 |
| --- | --- | --- |
| `generate` | `.venv/bin/<mflux 명령>`, 모든 시드를 한 번에 | 이미지마다 다시 도는 tqdm 막대를 장수로 합산 |
| `cutout` | `python -m local_assets_engine.tools.remove_bg` | `@@progress` JSON 줄 |
| `finish` | 엔진 안(PIL) | 처리한 후보 수 |
| `mesh` | `engines/trellis-mac/.venv/bin/python workers/pixal3d_infer.py`(Pixal3D) 또는 `workers/trellis_runner.py`(TRELLIS.2) | 출력 표식과 샘플러 막대(Pixal3D 4개, TRELLIS.2 3개) |
| `surface` | TRELLIS 환경 `quality_surface.py` | unsigned distance 재구성·형상 보존 감축 |
| `lod` | TRELLIS 환경 `quality_lod.py` + gltfpack | 형상 오차 제한과 위상 회귀 검사, UV 이전 실행 |
| `texture-master`·`texture-game` | TRELLIS 환경 `quality_texture.py` | UV → 원본 표면 질의 → native PBR |
| `post-master`·`post-game` | `python -m local_assets_engine.tools.blender_post` | 크기·원점만 정리, 추가 감축 없음 |
| `optimize-master`·`optimize-game` | `gltfpack ... -noq` | 추가 감축·양자화 없는 전송용 사본 |
| `inspect` | `python -m local_assets_engine.tools.mesh_inspect` | 실제 GLB의 네 측면·위·아래 렌더 |
| `review` | `python -m local_assets_engine.tools.mesh_review` | 입력 실루엣에 맞춘 시점(누끼가 없으면 고정 3/4)의 점토·무조명 색·왼쪽/오른쪽 조명 렌더 → `review.png`·`review.json` |
| `distance` | `python -m local_assets_engine.tools.mesh_review --distance 256,96,48` | 품질본·게임용을 화면 속 물체 높이가 정확히 그 픽셀이 되게 렌더해 확대 → `distance.png` |
| `flatten` | `python -m local_assets_engine.tools.flatten` | `flatten`일 때만. 판의 굴곡을 뺀 정점 위치를 뒤 두 단계에 넘긴다 |
| `game-reduce` | `python -m local_assets_engine.tools.game_bake reduce` | 복셀 바깥 껍데기 → Collapse 감축 → 날카로운 모서리 → Smart UV·패킹 → 보이는 면 표면 거리 |
| `colour-match` | `python -m local_assets_engine.tools.colour_match` | `matchInput`일 때만. 입력 시점의 무조명 렌더와 입력 그림을 겹쳐 색 표를 만든다 |
| `game-bake` | `python -m local_assets_engine.tools.game_bake bake` | Cycles(가능하면 Metal) 맵별 굽기 → 머티리얼 → GLB·FBX·PNG |
| `compare` | `python -m local_assets_engine.tools.game_bake compare` | 품질본·게임용 렌더를 나란히 붙인다 |
| `terrain-tile` | `python -m local_assets_engine.tools.terrain_tile --spec terrain/spec.json` | `@@progress` JSON 줄(스캔 불러오기·조각 줄·색 보정·저장) |
| `scan-prepare` | `python -m local_assets_engine.tools.scan_prepare` | `@@progress` JSON 줄(불러오기·자르기·크기·색·저장) |
| `post`·`optimize` | Blender·gltfpack | 이전 `repair-mesh` 전용 |
| `edit`·`import` | `python -m local_assets_engine.tools.asset_edit` + Node.js 픽셀 계산 | 원본을 새 작업에 복사하고 새 버전 저장 |
| `step-<n>` | `python -m local_assets_engine.tools.selftest_step` | `@@progress` JSON 줄. `selftest` 전용, 모델 없음 |
| `repair` | `python workers/gltf_export.py --input ... --output ...` | 없음. 기존 KDTree 원본을 새 작업으로 복구 |
| `previz` | `python -m local_assets_engine.tools.previz_render` | `@@progress` JSON 줄, 렌더 호출 수 기준 |
| `video` | `engines/video/.venv/bin/python workers/video_runner.py --request video/request.json --phase denoise` | `@@progress` JSON 줄만(가중치 확인·문장 해석·적재·잡음 제거 스텝). 모델 적재의 tqdm 막대는 무시 |
| `video-decode` | 같은 worker `--phase decode` | `@@progress` JSON 줄(VAE 적재·복원·저장) |
| `video` (LTX) | `engines/ltx-2/.venv/bin/python workers/ltx_runner.py --request video/request.json` | `@@progress` JSON 줄(가중치 확인·문장 해석과 적재·1단계·2단계 스텝·복원 묶음). 한 단계로 끝난다 |
| `video-encode` (H3) | `engines/minimax-h3/.venv/bin/python workers/h3_runner.py --request video/request.json --phase encode` | `@@progress` JSON 줄(가중치 확인·문장 해석·첫 프레임 VAE) |
| `video` (H3) | 같은 worker `--phase denoise` | `@@progress` JSON 줄(적재·잡음 제거 스텝) |
| `video-decode` (H3) | 같은 worker `--phase decode` | `@@progress` JSON 줄(VAE 적재·영상과 소리 복원·저장) |

- 이미지·3D·영상 생성은 GPU 혼잡 신호(`kIOGPUCommandBufferCallbackErrorTimeout`,
  `Command buffer execution failed`, `Insufficient Memory`)로 끊기면 10초 뒤 한 번 다시
  시도한다. 다른 원인의 실패는 바로 멈춘다. 실패한 시도의 측정도 `processes`에 남으므로
  한 단계에 기록이 여러 개일 수 있고, `seconds`와 `peakMemoryBytes`는 단계 전체 기준이다.
- `peakMemoryBytes`는 `/usr/bin/time -l`의 peak memory footprint다. Metal 할당이 포함되는지는
  확인하지 않았다(포함으로 추정). 같은 측정 방식의 기록끼리만 비교한다.
- 모델을 처음 내려받은 실행은 시간 비교에서 빼고 본다.
- 단계가 도는 동안 5초마다 기기 전체 메모리를 따로 본다. 시스템 스왑 사용량 최대, 남은 메모리 비율 최저
  (`kern.memorystatus_level`, macOS `memory_pressure`의 free percentage), 단계 프로세스 그룹의 RSS 합 최대를
  프로세스·단계 기록의 `system`에 남긴다. 단계 footprint와 겹치는 값이므로 더하지 않고, 36GB 안에서 버텼는지는
  이 값으로 본다. 표본 스레드를 띄우지 못해도 단계는 그대로 돈다.
- 같은 표본에서 macOS 열 압력(`com.apple.system.thermalpressurelevel`, 0 정상·1 보통·2 높음·3 위험·4 절전)도 읽어
  `system`에 최고 단계(`peakThermalPressure`), 읽은 표본 수(`thermalSamples`), 높음 이상이던 표본 수
  (`heavyThermalSamples`)를 남긴다. 단계 기록은 시도들의 최고값과 표본 수 합이다. 높음부터 macOS가 칩 성능을 낮출 수
  있으므로, 이 비율이 큰 기록의 시간은 장비의 온전한 속도가 아니다.
- 실행된 모든 성공·실패·취소 시도에 초·최대 footprint·RSS·상태·종료 코드를 남긴다. 측정이 없으면
  `measurementUnavailableReason`을 기록하며 time이 없을 때 미계측 실행은 하지 않는다. 로그 콜백 실패는
  제어 스레드로 전달하고 출력 파이프를 계속 비운 뒤 단계를 정리한다.
- 측정 집계는 영상 모델·리비전·크기·프레임·스텝·CFG와 3D 면 수·텍스처·크기 조건을 나눈다.
  과거 수집기는 다운로드 진행 줄을 숨겼으므로 필드 없는 이전 기록은 예상 시간 표본에서 제외한다.
- 집계 줄(`bench`)은 단계 footprint 최대와 따로 단계 `system`의 스왑 최대(`maxPeakSwapBytes`)·남은 비율 최저
  (`minFreePercent`)와 그 표본이 있는 실행 수(`systemRuns`)를 낸다. 열 압력은 최고 단계(`maxThermalPressure`), 모든
  실행의 열 압력 표본 중 높음 이상의 비율(`heavyThermalPercent`), 그 표본이 있는 실행 수(`thermalRuns`)로 낸다. 메모리
  표본은 2026-10-16, 열 압력은 2026-12-20 이후 기록에만 있어 일부 실행의 값일 수 있고, 표·화면은 그때 `*`를 붙인다. 줄은 레시피와 실행 조건 스냅샷(모델 설정·리비전 포함)까지 나누므로 같은
  단계·라벨이 여러 줄이면 `differs`에 줄마다 다른 값을 짧게 적는다(레시피 먼저, 설정은 `키.하위키 값`, 없는 값은
  `없음`, 커밋 해시는 8자리, 객체·목록은 짧은 해시, 셋까지). 라벨이 하나뿐인 줄은 `null`이다.

## 3D 계약

생성기는 요청의 `meshModel`, 비우면 프리셋의 `defaultMeshModel`(Pixal3D)이다. `mesh`는 TRELLIS.2 설정과 모든 생성기가
같이 쓰는 출력 기본값(텍스처·면 수·크기·게임용)을, `meshModels`는 다른 생성기를 담는다.

1. `mesh/input.png`를 생성기(TRELLIS.2 또는 같은 환경의 Pixal3D)에 넣는다. 알파가 누끼가 아니면(투명 1% 미만이거나 테두리 절반 미만이 투명) 알파를 버리고
   먼저 BiRefNet으로 배경을 지운다.
   래퍼는 파이프라인 내부 RMBG-2.0 로드도 고정 커밋의 BiRefNet으로 바꾼다.
2. 고정된 TRELLIS 모델 스냅샷에서 요청한 해상도의 모델만 올린다. 512 기본값과 학습된
   샘플러 설정은 유지한다. `mesh_extract.py`는 면의 순서·연결·분할을 바꾸지 않고 CPU
   정수 키 탐색을 벡터화한다. 원본 엔진 클론은 수정하지 않는다.
3. 감축 전 **전체 메시·복셀 PBR**을 `mesh/source.npz`에 원자적으로 저장하고 모델 프로세스를
   끝낸다. `source.json`에는 모델 리비전·시드·입력 해시·샘플러 설정·적재/추론 시간을 남긴다.
   `models`에는 주 모델·외부 decoder·DINOv3·BiRefNet의 고정 커밋과 실제 사용 파일의 크기,
   캐시 blob SHA-256(있는 경우), 설정 SHA-256을 기록한다. 작업 준비 시 `meshModelConfig`와
   `backgroundRemovalConfig`를 복사한다. TRELLIS의 HF 호출은 고정 커밋의 로컬 캐시만 읽고,
   직접 로컬 checkpoint로 읽는 파일도 기록한다. upstream fallback이 원래 로드 오류를 가리지 않는다.
   입력 카메라 좌표계로 재구성하는 Pixal3D는 `source.json`의 `upright`에 세우는 회전(바닥면·발자국 판단과 건너뛴 보정)을
   남긴다. 원본 자체는 생성 좌표계 그대로 둔다(텍스처 샘플링이 그 복셀 격자를 읽는다). Pixal3D의 `fovDegrees` 0은 같은
   프로세스 안에서 전처리한 정사각 크롭의 수평 화각을 MoGe-1로 재고(`cameraEstimator`의 고정 코드 사본·가중치), 쓴 값과
   출처를 `source.json`의 `camera`에 남긴다. 메시 `meta.fovDegrees`는 요청값이 아니라 이 값이라 다시 구성해도 같은 카메라다.
4. CPU에서 원본 표면까지의 unsigned distance를 계산해 좁은 두께의 일관된 표면으로 재구성한다.
   물체 내부를 통째로 채우지 않아 고리 구멍과 열린 얇은 면을 보존한다. 그래서 닫힌 물체마다 바깥 껍질과
   그 안쪽 1~2복셀에 숨은 안쪽 껍질이 생긴다(`stats.topology.innerShellFaceShare`). 마칭 큐브 출력은 이미 이어져
   있으므로 좌표만 같은 정점을 합치지 않는다(합치면 비다양체가 생겨 감축이 빈 결과를 낸다). 등위면에서 1/256칸 안의
   거리 표본은 같은 쪽으로 1/256칸 떨어뜨린다(꼭짓점에 몰린 정점을 float32가 합쳐 비다양체가 되는 것을 막는다). 열린 경계나 비다양체가
   남으면 감축하지 않고 실패한다. 원본의 의미 있는 부품마다 가장 가까운 재구성 바깥 면을 찾아, 둘 이상이 같은 면에
   대응하면 알린다(부품 수는 안쪽 껍질 때문에 오히려 늘 수 있어 비교 기준이 아니다). 가장 짧은 모서리부터
   위상을 보존하며 품질본 면 수로 감축하고, 뒤집힘을 막으며 원본 표면에 가깝게 투영한다. 감축·투영 뒤에도
   좌표 병합은 하지 않는다.
5. 게임용은 기본 생성에서 생략한다. API에 `gameFaces > 0`을 명시한 경우에만 **품질본에서 UV를 펴기 전에** 형상 오차를 제한하며 감축한다. 위상이 나빠지면
   오차를 더 엄격히 하여 재시도하고 끝내 통과하지 못하면 품질본 형상을 유지한다. 목표 면 수를
   맞추려고 형상을 망가뜨리지 않으며, 초과한 실제 면 수와 이유를 경고에 기록한다.
6. 각 최종 형상에 UV를 펴고 텍셀 중심을 원본 표면으로 투영하여 원본 복셀의 PBR을 삼선형
   보간한다. 없는 복셀은 검은색과 섞지 않는다. 별도 감마를 추가하지 않고 금속성·거칠기
   계수는 1이다. 패딩을 채워 필터링의 검은 경계도 막는다. Z-up→Y-up과 UV 행 규약을
   위치·부드러운 노멀·텍스처에 함께 적용한다.
7. Blender는 **추가 감축 없이** 바닥 중심과 미터 크기만 맞춘다. `upright`가 있으면 그 전에 같은 회전으로 세우고
   (`--rotation`), 검수판의 원본 줄도 같은 회전으로 그린다. 품질본과 게임용은 동일한
   변환을 공유한다. gltfpack 사본도 감축·정밀도 양자화를 하지 않는다.
8. 실제 최종 GLB를 여섯 방향으로 렌더하고, TRELLIS 원본(`source.npz`, 점토만)과 최종 GLB를 같은 시점에서
   점토·무조명 색·왼쪽/오른쪽 조명으로 렌더해 `review/review.png`를 만든다. 시점은 생성기가 입력 카메라를 알면
   그 카메라다(Pixal3D: 생성 좌표계의 −Y를 `upright` 회전으로 옮긴 방향, `reviewView.source: "input-camera"`).
   모르면(TRELLIS.2) 품질본의 실루엣을 방위 20°·고도 6단계로 훑은 뒤 10°·5°로 좁혀 입력 누끼와 가장 많이 겹치는
   곳이다(6만 면 대역으로 렌더). 상자처럼 앞뒤 실루엣이 같은 물체는 이 탐색이 뒷면이나 아래를 고를 수 있다. 어느 쪽이든
   그 시점의 겹침(IoU)을 `meta.reviewView.silhouetteIoU`에 남긴다. 사진의 원근은 맞추지 않는다(정사영). 원본부터 틀렸는지 후처리에서 상했는지,
   색으로만 그린 홈인지, 입력 사진의 그림자가 색에 남았는지를 사람이 본다. 조명 렌더는 AO 맵을 쓰지 않는다(Blender는
   glTF occlusion을 셰이딩에 쓰지 않는다). 품질본을 `pending` 에셋으로 등록한다.
   게임용을 요청한 경우에도 별도 `pending` 에셋이다.
   카드의 그림은 생성 입력이 아니라 해당 GLB의 렌더다.

파일은 `mesh/asset.glb`(품질본), `asset.game.glb`(게임용), 각각의 `.raw.glb`·`.opt.glb`·
`.stats.json`·`.raw.bake.json`, `surface/*.npz`·진단 JSON, `inspection/*-contact.png`다.
`raw`는 현재 계약에서는 최종 재질 굽기 직후, 크기·원점 정리 전 파일을 뜻한다.
`.raw.bake.json`의 `uvSeconds`는 원본·형상 불러오기부터 UV 펼치기 끝까지다(`loadSeconds`가 그중 불러오기·노멀).
`uv`에는 xatlas의 메시 추가·차트 계산·패킹·출력 복사(`steps`)마다 벽시계·프로세스 CPU 초와 차트 수·차트별 면 수·
아틀라스 크기·활용률·`texelsPerUnit`을 남긴다. `uv.method`가 펼친 xatlas다.
`engines/xatlas/libxatlas-f700c779-merge-fast.dylib`(`scripts/setup_xatlas.sh`, 휠과 같은 소스 f700c779에
`scripts/xatlas-f700c779-merge-fast.patch`)가 있으면 레시피가 `--xatlas`로 넘기고 `xatlas-f700c779-merge-fast`를,
`uv.build`에 그 빌드의 `build.json`(소스 커밋·패치 SHA-256·컴파일러·옵션·내보낸 함수)을 남긴다. 이때 그 프로세스는
휠을 불러오지 않는다. 빌드는 xatlas.h의 함수 7개만 내보낸다. 빌드가 없으면 휠 xatlas-python 0.0.11로
`xatlas-0.0.11-staged`다. 휠은 `generate`만 내보내므로 `quality_uv.py`가 같은 확장 모듈의 `ComputeCharts`·`PackCharts`를
바인딩과 같은 순서·옵션으로 부르고 `get_mesh`처럼 복사한다(결과 바이트 동일). 다른 바인딩 판은 `generate`로 돌아가
합계만 남긴다. 같은 소스라도 컴파일러가 다르면 UV 바이트가 다르므로 두 경로의 결과는 같지 않다.
`source.npz`가 유일한 감축 전 모델 원본이다. 텍스처 해상도는 아틀라스 출력 크기이며 모델이
예측한 복셀 이상의 새 디테일을 만들어내는 값은 아니다.

`meta.processingVersion`은 **2**다. `stats.sourceTriangles`는 생성 원본,
`facesIn`·`facesOut`은 정규화 전후의 면 수다. `stats.topology`는 열린 경계·비다양체 모서리·
이웃 면 방향·중복 면과 부품(떠 있는 조각, 뒤집힌 닫힌 부품, 서로 파고든 부품, 숨은 안쪽 껍질과 그 면 비율,
`partDetails`의 위치·크기)을 검사하고, `stats.surface`에 재구성의 부품 수 비교를, `stats.lod`에는 게임용의 감축 시도와 실제 오차 제한을 남긴다.
UV 경계의 동일 위치 정점은 검사할 때만 합친다. 검사는 경고이며 승인·거절은 사람이 한다.

`game-asset`은 완료된 품질본을 바꾸지 않고 **새 작업**에 게임용 에셋을 만든다. `sizeMeters`를 주면 두 단계 모두
품질본을 바닥 중심 기준으로 가장 긴 변이 그 길이가 되게 균일하게 늘리거나 줄여 불러온다. 복셀·광선 거리·텍셀이 모두
가장 긴 변을 따르므로 같은 굽기를 그 크기로 옮긴 결과이고, 품질본을 다시 만들지 않는다. `upright`는 그보다 먼저
점들의 주축으로 가장 긴 축을 세로(+Z)로 세우고 넓은 끝을 위로, 가장 얇은 축을 Y로 둔다(입력 사진에서 보이던 면은 −Y,
GLB +Z). 사진처럼 비스듬히 누운 도구·무기에 쓴다. 세운 뒤에도 바닥 가운데가 원점이다.

0. `flatten`을 켜면 품질본에서 평평해야 할 판의 굴곡을 먼저 편다. Pixal3D는 판자를 저폴리 메시처럼 몇 개의 큰
   삼각면이 1 m당 5~15 mm씩 드나드는 형상으로 만든다(시드를 바꾸면 무늬만 달라진다). 큰 평면마다 높이 지도를 만들어 단차에서 판을
   나누고, 판마다 자기 평면에서 천천히 벗어난 만큼만 뺀다. 판 사이 단차·볼트·모서리는 옆 판을 따라 움직이고, 휘어진 면은 두 번 굽은
   식으로 설명되면 건드리지 않는다. 품질본 파일은 그대로다. 옮긴 거리는 `stats.flatten`에 있다.
1. 품질본은 겉면 안쪽에 또 한 겹이 있는 얇은 이중 껍질이라 그대로 줄이면 두 겹이 서로 뚫는다. 그래서 먼저 바깥 껍데기를
   만든다. 가장 긴 변을 192칸(`--voxels`)으로 나눈 복셀에 표면을 찍고, 바깥에서 닿지 않는 곳을 채운다. 바닥 아래를 벽으로
   쳐서 땅을 향한 구멍도 채운다(`--seal-ground`). 큰 삼각형도 반 칸보다 촘촘하게 찍는다. 채운 뒤 한 칸 깎아
   부풀린 만큼 되돌리되, 깎으면 사라질 얇은 부분(날·판·지느러미)은 남긴다. 깎을 때 땅은 막힌 면으로 쳐서 바닥이 품질본
   바닥과 같은 높이에 남는다(`stats.bottomOffsetMeters`). 가우시안(σ 0.8칸) 뒤 scikit-image 마칭 큐브(Lewiner)로
   닫힌 면을 만든다. 껍데기가 비면 실패한다.
2. 껍데기를 Blender Collapse로 `targetFaces`까지 줄이고 삼각형으로 나눈다. 60°보다 꺾인 모서리는 날카롭게 두고
   Smart UV(66°)로 펴서 맵 크기 기준 8px 간격으로 다시 패킹한다.
3. 품질본 점과 저면 정점에서 서로의 표면까지 거리를 재어 `stats.surfaceError`(평균·95%·최대, 가장 긴 변 대비와 m)에
   남긴다. 껍데기에서 2칸보다 먼 품질본 점은 바깥쪽 반구로 광선 64개를 쏴서 5% 이상이 품질본 밖으로 빠져나가면
   보이던 면이 메워지거나 사라진 것(`lostFraction`, `lostMaxMeters`, 오차에 포함)으로, 아니면 숨은 면
   (`hiddenFraction`, 닫힌 상자 속처럼 틈으로만 보이는 벽)으로 본다. 껍데기 속에 들었는지로는 메운 홈과 숨은 벽을
   가를 수 없다. 거르지 않은 품질본→저면 거리도 `unfiltered`에 둔다. 깊은 홈의 바닥처럼 거의 보이지 않는 손실은
   경고 대신 `unfiltered`에 드러난다.
4. Cycles selected-to-active로 품질본을 저면 UV에 굽는다. 광선은 95% 오차의 1.5배(가장 긴 변의 0.2~3%) 밖에서 출발해
   가장 긴 변의 5%를 더 들어간다.
   노멀은 탄젠트 공간·OpenGL(+Y)이다. 색·거칠기·금속성은 품질본 머티리얼의 Principled 입력을 잠시 Emission으로 이어
   조명 없이 굽는다. AO는 저면 메시가 광선을 가리지 않게 하고 굽는다(`ao`를 꺼도 노멀 판단용으로 굽고 저장하지 않는다).
   금속성이 전부 0.02 미만이면 맵을 저장하지 않고 0으로 둔다.
   저면 UV가 덮는 텍셀과 광선이 품질본에 닿은 텍셀을 따로 구워 비교해 `missFraction`과 `game/bake-misses.png`(빨강)를 남긴다.
   굽기 여백은 쓰지 않는다. 광선이 닿은 텍셀 밖(섬 사이와 섬 안의 누락)은 모든 맵에서 가장 가까운 닿은 텍셀 값으로 맵
   끝까지 채운다. 그다음 노멀맵에서 AO가 0.45 아래이고 탄젠트 z가 0.8 아래인 텍셀을 둘이 낮을수록 더 저면 노멀(0,0,1)
   쪽으로 섞고(smoothstep), 모든 텍셀의 z를 0.3 이상(저면 대비 72.5° 이내)으로 둔다. 광선이 닿은 텍셀 중 바뀐
   비율은 `bake.softenedNormalFraction`이다.
   `matchInput`이면(입력 그림이 있으면 기본) 굽기 전에 `colour-match`가 품질본을 입력 그림의 시점에서 조명 없이 렌더해 그림과 겹치고, 같은 자리의 색 비율을
   재질 색(Lab)마다 따로 배운 17³ 표(`game/colour-table.npy`)로 색 맵을 고친다. 생성 모델은 나무 같은 재질을 그림보다 1.5배쯤 어둡게,
   쇠는 거의 그대로 추정해서 한 배율로는 맞지 않는다. 그림과 모델은 조금씩 어긋나므로 색조가 6° 넘게 다른 자리는 다른 재질로 보고
   배우지 않으며, 배울 자리가 없는 색은 밝기만 전체 비율로 고친다. 실루엣이 85%보다 적게 겹치면 고치지 않고 알린다. 전후 차이는 `stats.colour`에 있다.
5. 저면 메시에 맵을 연결해 `SM_<name>.glb`(AO는 glTF occlusion)와 `SM_<name>.fbx`(미터·Y-up, PNG는 옆에 둔다)를 쓴다.
   `T_<name>_metallicsmoothness.png`는 Unity URP Lit용으로 R에 금속성, G에 AO(끄면 1), A에 1−거칠기를 담는다. G는
   Occlusion Map 슬롯이 읽는 채널이라 같은 텍스처를 Metallic Map과 Occlusion Map에 함께 쓸 수 있다. `lods`가 2 이상이면 FBX에
   `SM_<name>_LOD0`·`_LOD1`…을 함께 넣는다. 단계마다 앞 단계 면의 40%로 줄이고 UV를 지켜 같은 맵을 쓰며, 면 수와 LOD0과의 거리를
   `bake.lods`에 남긴다. GLB에는 LOD0만 있다. 쓴 GLB·FBX를 빈 장면에 다시 불러와 면 수·크기·텍스처 수를 비교해 `bake.exportCheck`에 남긴다.
   좌표: 품질본의 피벗·축을 그대로 쓰고 바닥이 원점 높이다. GLB는 glTF 좌표(+Y 위)다. 엔진의 FBX는 모두 Unity 기본
   가져오기(Bake Axis Conversion 끔)를 기준으로 하며, 이때 Unity 좌표 = GLB (−x, y, z) = Blender (−X, Z, −Y)다. 켜면 Blender
   FBX가 Y축으로 반 바퀴 더 돈다(Unity 6000.7.0f1 측정, 2026-12-12). glTFast 같은 GLB 직접 가져오기는 측정하지 않았다. 엔진은 무엇이 앞인지
   정하지 않는다. 넘길 때는 "자물쇠가 GLB +X 쪽"처럼 축으로 적고 엔진 회전값은 추측하지 않는다.
6. 게임용 GLB를 여섯 방향으로 렌더하고, 품질본의 같은 각도 렌더와 나란히 `game/compare.png`를 만든다. 품질본의
   렌더가 원본 작업에 있으면 다시 그리지 않고 복사한다. TRELLIS 원본·품질본·게임용의 검수판(`game/review/review.png`)과,
   품질본·게임용을 화면 속 물체 높이 256·96·48px(1080p에서 0.5m 소품의 가까이·중간·멀리)로 렌더해 확대한
   `game/review/distance.png`를 만든다. 결과는
   `variant: game-asset`인 `pending` 에셋이다. 면 수·텍스처 기본값은 이 비교와 사용자 승인으로 정한다.

`refine-mesh`는 완료된 원본 NPZ와 입력 이미지를 **새 작업**으로 복사한 뒤 4~8단계를 실행한다.
원본의 시드·형상 해상도는 유지하고 면 수·텍스처는 현재 요청/기본값을 따른다. 모델 추론을
반복하지 않고 다른 출력 설정을 비교할 수 있다. 기존 작업·승인·프리비즈 참조는 바꾸지 않는다.

이전 계약(버전 1)의 `repair-mesh`는 기존 KDTree raw GLB의 UV·위쪽 축·양면 표시만 복구한다.
이미 손실된 형상은 되살리지 못한다. 이전 `audit: true` 작업의 `mesh/audit/decoded.npz`는
`refine-mesh`의 원본으로 사용할 수 있다. 새 생성은 `audit` 여부와 관계없이 원본을 항상 남긴다.
진단용 `trellis_audit.py`는 이전 경로 재현용이며 일반 생성 기본 경로는 아니다.

## 건축 키트 계약

### maxmax 크리처 키트 (`creature-kit`)

`recipes/creature_kit.py`가 `pieces`(크리처 8종과 `player`의 비어 있지 않은 부분집합)와 `seed`를 검증한다.
`tools/creature_shapes.py`(numpy만, Blender 없이 테스트)가 종마다 SDF 부품·재질 역할·칠·눈을 정의하고,
`tools/creature_build.py`가 같은 단일 생성 차선의 측정 프로세스 안에서 Blender로 만든다:
표면 근처만 촘촘히 재는 격자(`sparse_grid`)의 마칭 큐브 메시(중간 크기 기복) → 감축·UV → AO만 Cycles로 굽기 → 맵 그리기 →
몸 칸 0, 발광 칸 1(플레이어는 눈 칸 1)로 합치기 → LOD1(45%).
크리처의 눈은 몸과 따로 표정마다 메시 하나다: `SM_creature_<id>_eyes_open`·`_shut`·`_happy`·`_hurt`. 두 LOD가 같이 쓰고, 재질은
두 칸짜리 `T_creature_eyes.png`(왼쪽 눈동자, 오른쪽 반짝임)다. 선으로 그린 눈은 얼굴 표면에 광선을 쏘아 붙인다. 눈이 감길 수 있으므로
AO를 구울 때 눈을 숨긴다. GLB에는 LOD0과 뜬 눈만 있고, 표정은 `expressions.png`로 본다.
맵은 `tools/creature_texels.py`(numpy만)가 게임 메시의 텍셀마다 그린다. 텍셀을 SDF 표면으로 옮겨 그 자리의 역할·색을 읽고,
털은 3차원 노이즈를 결 방향으로 번지게 해 가닥을, 깃털은 몸 중심 둘레의 줄로 겹친 깃을, 이끼·돌·연기·천·가죽은 역할별 무늬를 만든다.
높이의 기울기를 게임이 보간하는 접선 틀(mikktspace)로 풀어 노멀을 쓴다. 색을 정점에 두면 세부가 점토 격자(3~5 mm)보다
고울 수 없어서 텍셀에서 그린다. `Spec`의 `flow`가 결 방향, `coat`가 가닥 크기, `folds`가 천 주름, `marks`가 솔기·바늘땀·주머니다.
플레이어 형상은 `tools/player_shapes.py`에 있다. 오른손은 게임이 도구 자루를 놓는 선(x −0.77, z 1.40, Y 방향)을 감아 쥔다.
어깨는 팔 가중치가 x 0.115~0.235에서 서서히 넘어간다(`soften_shoulders`).
맵은 maxmax 계약 `T_<이름>_basecolor`·`_normal`(OpenGL)·`_metallicsmoothness`(R 금속, G AO, A 매끄러움)다.
플레이어는 Unity Humanoid 이름의 T자세 뼈대 22개에 SDF 부품별 거리로 가중치를 주고 `Idle`·`Walk`·`Run`·`Swing`·
`CrouchIdle`·`CrouchWalk`와 이름순 첫 테이크 `0_TPose`를 굽는다(Unity는 첫 테이크로 기본 자세를 정한다).
Unity 자동 매핑은 가중치 없는 뼈를 건너뛰고, 가슴 뼈가 하나면 Chest·UpperChest를 같은 관절에 놓아 둘 다 버린다.
그래서 가슴 뼈는 `Chest`·`UpperChest` 둘이고, 부품이 없는 `UpperChest`·어깨·발가락은 부모 가중치의 일부를 받는다
(`split_player_weights`: 정점당 4개 이하, 부모와 자식이 함께 움직이는 지금 테이크의 변형은 그대로).
작업복은 회색으로 둔 색 맵 한 장(`T_player_basecolor`, A가 물들일 자리)과 색마다 4×4 맵 `T_player_tint_<a~d>`(곱할 색의 절반)로
나온다. URP Lit의 디테일 칸(`_DetailMask` A, `_DetailAlbedoMap` ×2)에 그대로 맞아 게임이 셰이더를 더 만들지 않는다. 크리처는 Blender −Y를 보고 만들어
Unity 기본 가져오기에서 +Z가 앞이다(눈 위치로 확인). 원점은 바닥 가운데다. 산출물은
`creatures/<id>/`의 FBX·GLB·PNG·`preview.png`·`piece.json`·`piece.blend`와 `creatures.json`·`lineup*.png`이다.
AO 굽기 광선은 저면 메시에서 키의 0.5%만 띄워 쏜다(`CAGE`). 더 띄우면 다리 사이 같은 좁은 틈에서 광선이
맞은편 표면을 지나 출발한다. 노멀맵이 메시 안쪽을 향하는 표면은 없어야 하며, `piece.json`의 `inwardNormalShare`가 그런 표면의 비율이다.
삼각형이 maxmax 예산(크리처 3천~8천, 플레이어 1만~1.5만)을 벗어나면 findings로 알린다.

### maxmax 야영 키트 (`camp-kit`)

`recipes/camp_kit.py`가 `pieces`(21종의 비어 있지 않은 부분집합)·`seed`·`atlasSize`를 검증하고 측정 단계 `camp-build` 하나를 돌린다.
형상은 numpy만 쓰는 `tools/camp_craft.py`(가구·꾸미기·덤불 15종과 크리처가 드는 도끼·곡괭이·망치·통나무, 나무 벽의 문짝), `camp_leaf.py`(잔가지 잎 아틀라스와 카드), `camp_stone.py`(돌벽),
재질 역할은 `camp_maps.py`가 소유한다. 나무·돌은 `buildingKit`·바위와 같은 고정 CC0 스캔을 쓰고 나머지는 그린다.
`tools/camp_build.py`는 어디서도 보이지 않는 면을 지우고(면마다 광선 220개) 색·노멀·거칠기·금속성·AO를 아틀라스 한 장에 굽는다.
UV는 `tools/uv_charts.py`가 검사한다. Smart UV는 겹쳐 보이는 두 면(팔과 몸통, 엄니와 주둥이)을 한 섬에 포개 같은 텍셀을 쓰게 하므로
`separate_charts`가 포개진 면을 새 섬으로 떼고(`creature-kit`·`game-asset`도 같다), 패킹 뒤 겹친 텍셀이 남으면 다시 놓는다.
UV 섬 사이는 굽기 여백 0으로 두고 끝에 한 번만 넓힌다(부품마다 넓히면 이웃 섬을 덮는다).
- 크기·충돌 자리는 게임의 임시 모양(`IslandSceneBuilder`)을 따른다. 구조 벽 길이 4.25 m, 높이 3 m, 두께 0.45 m다.
- 메시 이름이 쓰임을 정한다: `_LOD0`·`_LOD1` 몸, `_glow` 스스로 빛나는 곳(게임이 꺼진 등의 발광 렌더러를 숨긴다),
  `_leaves`·`_leaves_LOD1` 잎 카드(알파로 자르기, 양면), `_berries` 따면 숨기는 열매.
- 크리처 도구(`work_axe`·`work_pick`·`work_hammer`)는 자루 끝이 원점이고 0.11 m 위(`camp_craft.HOLD`)를 쥔다. 날은 앞(+Z)이다.
- LOD1은 700 삼각형 이상 부품만 42%로 줄인다. 잎은 카드를 하나 걸러 남기고 1.4배로 키운다.
- 돌벽은 높이 필드에서 만들고 자기 아틀라스(`T_camp_stone_*`)를 쓴다. 앞뒤 면의 돌이 모서리를 돌아 끝면과 이어지고,
  돌 배열이 4 m마다 되풀이되어 나란히 선 벽이 겹치는 0.25 m에서 같은 돌을 보인다.
좌표·FBX 축 계약은 `building-kit`과 같다(작업 축 X 오른쪽, Y 앞, Z 위; FBX에 Z축 반 바퀴). 산출물은 `camp/`의 FBX·GLB·맵·
`preview_<부품>.png`·`review.png`·`camp.json`·`camp.blend`이다.

### 수공예 야시장 키트 (`market-kit`)

`recipes/market_kit.py`가 `pieces`(32종 목록의 비어 있지 않은 부분집합)와 `seed`(0~2147483647)를 검증한다.
`tools/market_build.py`는 기존 단일 생성 차선과 측정 프로세스 안에서 Blender로 절차 모델·공유 재질·반복 질감을 만든다.
외부 모델이나 데이터를 내려받지 않는다. 이미지 생성·TRELLIS 품질 기본값은 바꾸지 않는다.

형상은 numpy만 쓰는 `tools/market_craft.py`(소품), `market_figures.py`(캐릭터·의상), `market_street.py`(거리·건축)에,
공용 도구는 `craft_shapes.py`·`market_parts.py`에 있다. `craft_maps.py`가 재질 역할을 소유한다. UV를 미터 단위로 펴서(`TILE`, 나뭇결은 U 방향, 털은 V 방향) 모든 부품이 같은
배율로 재질을 나눠 쓰고, 역할마다 `T_<역할>.png`(1024² 또는 512²)에 `_normal.png`(OpenGL +Y)와 `_metallicsmoothness.png`
(R 금속성, G 미세 틈 가림, A 매끈함)를 쓴다.
게임이 의지하는 값은 노드 이름(`Light`, `Canopy`, `Valance`, `Scallop`), 재색칠 역할(`Tint`, `FurTint`), 소품이 놓이는
천 윗면 1.4075 m, 글자가 놓이는 간판 면이다. `market.json`의 `version` 1(2026-12-24 이전 작업)과는 같은 이름의 색 맵이
다르므로 `textures/`를 섞지 않는다.

산출물은 `market/SM_<부품>.fbx`·`.glb`, `textures/T_<역할>.png`, `preview_<부품>.png`,
투명 `icons/<부품>.png`, `review.png`, `market.json`이다. 각 FBX를 다시 불러와 삼각형 수와 경계를 비교한다.
`market.json`은 재질의 색·거칠기·금속성, 메시 노드별 재질 역할, Unity 경계, 내보내기 차이를 소유한다.
좌표는 Unity (x,y,z) = Blender (X,Z,Y), 미터이며 캐릭터의 눈·발·팔 등 움직일 부품의 원점을 보존한다.
이 좌표 계약을 맞추기 위해 FBX를 쓸 때 선택한 부품에 Blender Z축 180° 보정을 적용한다. FBX를 다시
불러온 검사는 이 보정 자세와 비교하고, GLB·검수 렌더를 쓰기 전에 원래 자세를 복원한다.
보정은 메시를 돌려 넣고 노드 회전은 0으로 둔다. 게임이 귀·발·가방의 회전을 0에서부터 정하므로, 노드를 돌리면 앞뒤가
다른 부품이 뒤집힌다. 고양이 `Pointy Ear`만 게임이 기본 자세에 더해 돌리므로 노드를 돌린다.
움직이는 부품에 붙은 것(귀 안쪽, 장화 밑창, 가방 덮개)은 그 부품의 자식이라 함께 움직인다.
고정 메시를 재질별로 묶거나 충돌체·상호작용·빛을 연결하는 작업은 게임 쪽 가져오기 도구의 책임이다.
자동 내보내기 실패는 findings로 올리며 승인으로 바꾸지 않는다.

`building-kit`은 게임 격자에 맞춘 모듈 부품을 Blender로 만들고, 모든 부품을 CC0 스캔 재질로 만든 트림 시트 한 장에
매핑한다. 생성 모델을 쓰지 않는다. 재질은 `presets.json`의 `buildingKit.materials`가 URL·md5로 고정하고
`python -m local_assets_engine.materials fetch`가 `models/materials/<id>/`(Git 제외)에 받는다. 작업 안에서는 받지 않는다.

1. `kit-atlas`(`tools.kit_atlas`): 2W×W(가로 `atlasWidth`) 트림 시트. 위 절반은 가로 판자 스캔 한 장이고, AO의 좁은 골로
   찾은 판자 사이 이음을 양쪽에서 거울로 채워 지우고(노멀 x는 뒤집음), 판자마다 넓은 색을 평균 쪽으로 85% 당긴다. 줄 중앙값의
   1.4배를 넘는 흰 자국이 있는 줄은 높이가 비슷한 다른 줄을 뒤집어 덮는다(`rowsReplaced`). 높이 지도의 틈으로 찾은 판자 줄이
   `layout.json`의 `rows`이고, 줄들은 V로 맞붙어 있다. 아래 두 구역은 거친 나무 스캔을 정수 개 타일로 깐 것으로, 결을 U로 돌리고
   판자 색에 맞춘 `timber`(기둥·보·서까래)와, 너와 폭·이음 틈·아래 끝 그늘을 그린 `shingles` 띠 4개다. 모든 구역이 가로
   전체를 반복하므로 판자의 U는 길이를 따라 감기고 V는 한 구역 안에 있다. 한 U는 판자 스캔의 실제 폭(m)이다.
   맵은 `T_<name>_kit_basecolor`(sRGB)·`normal`(OpenGL +Y)·`roughness`·`occlusion`과 Unity용 `metallicsmoothness`(R 0, G AO, A 매끄러움)다.
2. `kit-build`(`tools.kit_build`): 판자 면은 맞붙은 판자 줄을 차례로 지나는 평면(줄이 끝나 다시 시작하는 판자 경계에서만
   자른다)으로, 기둥·보·틀은 상자로 만든다. 벽 판자는 스캔 판자보다 1.5배 넓다. 바닥·평지붕 윗면과 경사 지붕의 너와 줄·아랫면은
   한 칸에 정수 번 반복하고 판자 경계에서 시작해, 같은 방향으로 놓인 이웃 칸과 판자·너와가 끊기지 않는다.
   Blender 축은 X 오른쪽, Y 앞, Z 위이고 원점은 칸(벽은 경계) 가운데의 층 바닥 높이다. FBX를 쓸 때 메시에 Blender Z축
   반 바퀴를 넣었다가 되돌려, Unity 기본 가져오기에서 (x, y, z) = Blender (X, Z, Y)가 되고 프리팹 +Z가 앞이며 돌릴 필요가 없다.
   - 크기는 게임 격자를 따른다. 바닥 칸 4×4m·두께 0.1m, 평지붕은 층 위 0.2m, 경사 지붕은 앞(+Z)으로 칸의 절반을 오른다.
     벽은 칸 경계를 따라 놓이고 양 끝 모서리 기둥(벽 두께 + 0.05m 정사각)까지가 길이다. 문 1.6×2.4m, 창 1.6m 폭·1.0~2.2m,
     계단은 12단으로 층 높이 + 바닥 두께를 오르고 꼭대기 0.4m가 평평하다. 난간 1m·울타리 1.2m 기둥은 1m 간격, 울타리 문은
     두 짝이 앞으로 70° 열려 있다. 충돌체는 게임이 만든다.
   - 벽은 양면 세로 판자 면과 벽보다 두꺼운 기둥·하인방·인방, 문 머리 높이의 띠장이다(보이는 각재는 모서리를 깎는다).
     창의 유리는 두 번째 재질 슬롯 `M_glass`다. 바닥·평지붕은 윗면 테두리 없이 한 면이고 테두리 각재는 그 아래 옆면에만 있다.
     평지붕 윗면은 너와다. 경사 지붕은 서까래·아랫면 판자·조금씩 들린 너와 줄(끝면 포함, 아래 끝면은 띠의 그늘)·용마루 반쪽과,
     경사선에 맞춘 양옆 박공 판자 면·박공판·꼭대기 막음 기둥을 포함해 마주 놓은 두 칸이 닫힌 박공지붕이 된다. 박공판 윗면은
     너와 줄 아래에 있어 옆 칸의 지붕이 덮는다.
   - 먼 단계: 깎은 모서리(8mm)가 부품 삼각형의 절반을 넘는다. 같은 시드로 모서리만 깎지 않고 다시 만든 `SM_<name>_<부품>_LOD1`을
     같은 FBX에 넣는다. 판자·UV가 LOD0과 같고, 면이 25% 넘게 줄지 않는 부품(바닥·평지붕·경사 지붕)에는 없다. GLB는 LOD0만 담는다.
   - 이웃이 겹치는 곳: 모서리 기둥은 정사각이고 네 면을 같게 매핑해, 두 부품의 기둥이 겹쳐도 같은 그림이라 깜빡이지 않는다.
     가로대·평판·지붕 줄은 칸 경계에서 끝나 이웃과 면이 겹치지 않는다.
   - 부품마다 `SM_<name>_<부품>.fbx`(게임)·`.glb`(JPEG 텍스처를 담은 미리보기)를 쓰고, FBX는 Blender로, GLB는 trimesh로 다시
     읽어 면 수·크기를 비교한다(`exportProblems`). 부품 미리보기, 게임처럼 놓아 조립한 `house.png`, 부품 모음 `pieces.png`,
     콘셉트 이미지와 나란한 `review.png`, 부품별 삼각형(`triangles`, LOD1은 `trianglesLod1`)·Unity 경계를 담은 `kit.json`을 남긴다.
3. 부품마다 `variant: building-kit`인 `pending` 메시 에셋을 등록한다. 내보낸 파일이 다르면 `mesh.game_export_mismatch`(fail),
   삼각형이 12,000을 넘으면 `mesh.kit_triangles`(warn)다. 현재 부품당 58~336개다.

## 지형 질감 계약

`terrain-texture`는 Unity 지형 레이어 한 장을 CC0 지면 스캔(`scanLibrary`의 `texture`)에서 만든다. 생성 모델을 쓰지 않는다.
레시피가 프리셋과 요청을 합쳐 `terrain/spec.json`을 쓰고 측정 단계 `terrain-tile`이 합성한다.

1. 스캔의 다섯 맵(diff·nor_gl·rough·ao·disp)을 실제 크기(`sizeMeters`) 기준으로 출력과 같은 m당 픽셀이 되게 줄인다. 스캔은
   이음매가 없으므로 줄일 때 가장자리를 감아 계산한다(가우시안 → 3차 스플라인, `grid-wrap`). `roughness`가 있으면 거칠기의
   5~95%를 그 범위로 옮긴다.
2. 노멀 x·y를 따라가는 밝기(사진에 남은 해 방향)를 최소제곱으로 재서 색에서 나눈다. 세 번 다시 재며 나누고 한 번의 이득은
   0.5~2.0이다. 전후 계수는 `layers[].directionalLight`·`directionalLightAfter`다.
3. 조각 잇기(Efros–Freeman image quilting)로 타일 크기를 주기로 하는 새 타일을 만든다. 스캔이 타일과 같은 크기여도 잇는다.
   그대로 쓰면 스캔의 튀는 곳이 타일마다 같은 자리에 반복된다. 한 변이 타일의 약수로 나뉘는 격자(`patchMeters`의 3/4 간격, 겹침은 간격의 1/3)를 모든 가장자리에서 감아 깔고,
   조각마다 스캔 안쪽(가장자리를 넘지 않게, 4px 여백)에서 192개 후보를 뽑아 이미 깔린 겹침과의 차(선형 색·높이·노멀 x·y)가 가장 작은 쪽의 12% 안에서
   고른다. 4cm로 흐린 밝기나 높이가 3σ를 넘는 곳(큰 돌 하나·웅덩이)이 든 후보는 쓰지 않는다. 이을 자리는 그래프 최소 컷
   (Kwatra 2003)으로 정한다. 이웃 픽셀 사이를 자르는 값은 두 픽셀에서 기존과 새 조각의 차이의 합이다. 조각 가장자리에서 바깥의
   채워진 픽셀과 맞닿은 픽셀은 기존을 지키고, 빈 픽셀과 그 옆의 채워진 픽셀은 새 조각을 받는다. 그래서 이음은 겹침 안쪽을
   지나고, L자 모서리와 타일의 감긴 가장자리에서도 조각이 채워진 픽셀과 일자로 맞닿지 않는다. 겹침이 32px보다 넓으면 블록으로
   묶어 풀고 제약은 원래 해상도에서 다시 맞춘다. 1.5px로 섞고 노멀은 다시 단위 길이로 만든다.
   높이는 값이 아니라 기울기(앞쪽 차분)를 잇고, 타일 전체를 주기 경계 Poisson 방정식(FFT)으로 한 번에 적분해 되살린다. 값을
   그대로 이으면 조각마다 높이 기준이 달라 마스크 B에 조각 크기의 네모 격자가 생긴다. 조각 고르기에 쓰는 높이는 조각 크기의
   절반보다 큰 기복을 미리 뺀다.
4. `patch`가 있으면 두 번째 스캔도 같은 방식으로 만든 뒤, 타일 주기의 노이즈(`noiseMeters` 둘레의 세 옥타브)와 두 높이 차로
   점수를 내어 두 번째 스캔이 정확히 `coverage`만큼 드러나게 섞는다. 높이가 높은 쪽이 경계에서 이긴다(풀잎이 흙 위로 나옴).
5. `flattenMeters`보다 큰 밝기 얼룩을 `flatten`만큼 고르게 한다. 반복이 티 나는 원인이기 때문이다(`blotchBefore`·`After`).
   높이에서는 그보다 큰 기복을 모두 뺀다. 마스크의 높이는 레이어 섞기에 쓰는 가까운 요철이고 큰 기복은 지형 형상이 맡는다.
6. `grade`: sRGB HSV에서 녹색(색상 100° 중심, ±55°)을 `hueShift`°만큼 노랑 쪽으로, 채도에 `saturation`을 곱하고
   `maxSaturation` 위는 부드럽게 누른다.

출력은 `terrain/T_<name>_basecolor.png`(sRGB), `normal.png`(탄젠트, OpenGL +Y), `mask.png`(R 금속 0, G AO, B 높이(0.5~99.5%를
0~1로), A 1−거칠기), `preview.png`(왼쪽 위 빛의 3×3 반복과 각 맵), `tile.json`(출처·조각·얼룩·색 수치, `wrapSeamRatio`,
`neonFraction`)이다. `kind: image`, `variant: terrain-layer`인 `pending` 에셋이며 `meta.unity.tileSize`가 Unity 레이어의 타일 크기다.

## 스캔 원본 계약

`scan-mesh`는 CC0 스캔 모델(`scanLibrary`의 `model`, glTF)을 `game-asset`의 품질본으로 만든다. 측정 단계 `scan-prepare`(Blender)가:

1. 메시를 합치고 가로 점들의 주축을 X에 맞춘 뒤 `yaw`만큼 더 돌린다.
2. 같은 자리의 정점을 잇는다(glTF는 UV 이음매에서 정점을 나눠, 그대로 자르면 이음매마다 구멍으로 보고 막는다. UV는 면 모서리마다
   따로 있어 그대로다). 수평면 아래를 잘라 내고 단면을 평평한 면으로 막는다(땅에 묻히는 바닥). 막은 면의 UV는 옆면에서 가져온다. 높이의 `bury` 이상을 자르고, `widthMeters`를 주면
   높이 70%까지 자르는 높이를 옮겨 남은 높이:폭이 요청에 가장 가까운 곳을 고른다. 남는 차이는 X·Y를 늘여 맞추고
   `stretchXY`로 남긴다(20% 넘으면 `mesh.scan_stretched`).
3. 땅 위 높이를 `heightMeters`로 맞추고 바닥 가운데를 원점에 둔다. Blender X = 가장 긴 가로, Z = 위다(GLB는 Y 위).
4. 색 텍스처의 HSV 채도·밝기에 `saturation`·`value`를 곱한다(주황 얼룩 낀 바위를 회갈색으로).
5. `scan/master.glb`(JPEG 92 텍스처)와 `prepare.json`을 쓴다. 이어서 `inspect`가 여섯 방향을 렌더한다.

결과는 `variant: master`인 메시 에셋이다(`meta.scan`에 출처·저자·라이선스). `game-asset`이 이를 받아 바깥 껍데기 → 감축 →
굽기를 하며, 껍데기는 막힌 바닥을 땅으로 쳐서 평평한 바닥을 유지한다.

## 나무 계약

`tree`는 게임 나무 한 수종을 CC0 스캔으로 만든다. 생성 모델을 쓰지 않는다. 줄기·가지는 절차 생성이고, 껍질은 `scanLibrary`의
질감 스캔, 잎은 `kind: leaves` 스캔(Poly Haven 나무 모델의 잎·잔가지 텍스처만, 형상 파일은 받지 않음), 그루터기 나이테는 건축 키트의
`rough_wood`다. 레시피가 프리셋(`trees.presets`)과 요청을 합쳐 `tree/textures.json`·`build.json`을 쓰고 측정 단계 두 개가 만든다.

1. `tree-textures`(`tools.tree_textures`):
   - 껍질: 스캔 한 장 전체를 1024² 타일로 줄인다. 실제 크기는 스캔 크기 그대로(`barkTileMeters`, 예: 1.0 × 2.0m는 둘레 1,024px/m·
     길이 512px/m)이고 U가 둘레, V가 줄기 길이다. 사진에 남은 해 방향을 나누고 큰 밝기 얼룩을 고르게 한 뒤 색을 보정한다.
   - 잎: 알파의 연결 조각을 잎(또는 잔가지) 하나로 본다. 열림(`openPx`)으로 패딩 줄무늬를 끊고, 가장자리를 따라 길게 닿은 조각,
     잎 없는 토막(길이가 폭의 6배 초과), 평균 색이 녹색~노랑(45~170°)이 아닌 조각, 중앙값 면적의 `areaRange` 밖 조각을 뺀다.
     조각마다 붙는 쪽(`base` 힌트 쪽 끝)·끝·폭을 `leaves/elements.json`에 쓰고, 남긴 조각만의 알파와 보정한 색을 Blender에 넘긴다.
   - 나이테: `rough_wood`의 결(세로)을 극좌표로 감아 동심원으로 만들고, 심재·변재 색과 어두운 수, 껍질 색 테두리를 입힌다.
2. `tree-build`(`tools.tree_build`, Blender):
   - 잎 아틀라스 2048²: 스캔 잎을 붙는 쪽부터 가는 줄기(껍질 재질)에 달아 작은 3D 잔가지를 짜고, 위에서 정사영으로 렌더해 칸에
     넣는다. 칸은 `SLOTS`: 잔가지 7(512², LOD0), 가지 묶음 3(512×1024, LOD1), 잎 덩어리 2(512², LOD2), 나이테 1(512²).
     렌더는 모두 발광 패스라 빛이 없다: 색, 월드 노멀(카드 평면이 곧 탄젠트 공간), R 거칠기·G 잎 투과·B AO. 덮인 비율로 나눠
     미리 곱한 알파를 풀고, 잘린 밖은 가장 가까운 안쪽 값으로 채운다(밉맵 가장자리 번짐 방지). 카드는 칸 아래 가운데에서 위로 자란다.
   - 뼈대: 줄기는 땅 아래 0.4m에서 시작하고, 가슴 높이(1.3m) 지름이 `dbhMeters`, 밑동이 `flare`만큼 퍼진다. 활엽 A는 `fork`에서
     굵은 가지(`limbs`)로 갈라지고, 활엽 B와 침엽은 줄기가 꼭대기까지 간다. 가지는 수관 경계(타원체·원뿔)까지 거리의 비율로 자라며
     단계마다 위·바깥·무작위로 조금씩 휜다. 가장 깊은 단(`virtual`)은 메시가 없고 잎 카드 자리만 준다. 침엽은 층(`whorls`)마다
     5~6개 가지와 평평한 곁가지(`planar`)다.
   - LOD: `lods[i]`가 단계별 둘레 면 수·남길 고리 비율·남길 최소 길이를 정한다. LOD0 카드는 잎 단의 가지를 따라 놓인 후보에서
     수관 바깥쪽을 먼저 골라 `triangles`를 채운다. LOD1·2는 LOD0 카드를 k-평균으로 묶은 큰 카드(가지 묶음·잎 덩어리)이고,
     카드 면적의 합을 LOD0과 같게 둔다. 삼각형은 LOD0의 40%·15%를 목표로 한다. 덩어리 카드는 군집 중심에서 크기의 18%만큼
     안으로 넣는다.
   - 노멀: 줄기·가지는 고리의 바깥 방향(굵기 변화만큼 기욺)이다. 카드 정점 노멀은 수관을 감싸는 껍데기의 바깥 방향이다:
     LOD0 카드 점의 밀도를 흐린 장의 음의 기울기이고, 기울기가 약한 수관 깊은 곳은 수관 중심에서 바깥 방향으로 넘어간다. LOD1·2와
     빌보드 렌더도 같은 장을 쓴다.
   - 바람 정점색(RGBA, 선형 값 그대로): R = (땅 위 높이 ÷ 키)^1.5(땅 아래 0), G = 가지가 붙는 곳에서 끝으로 0→1(줄기 0. 2단
     이하 가지는 붙는 자리의 부모 G에서 이어 간다), B = 카드의 붙는 쪽 0 → 자유 끝 1(줄기·가지 0), A = 1단 가지마다 0~1 무작위
     위상(그 가지에 달린 가지·잎 모두 같은 값, 줄기 0). 카드의 G는 붙은 가지 지점 값이다. 그루터기·빌보드는 모두 0이다.
   - 그루터기: 줄기 그 굵기로 땅 아래 0.4m부터 0.5m까지(둘레 20면), 껍질 테두리가 조금 안으로 꺾여 올라오고 윗면이 나이테
     칸을 쓴다(재질 슬롯 1 = 잎 재질). 260면이다.
   - 빌보드: LOD0을 앞(−Y에서)·옆(+X에서) 정사영으로 렌더해 2048×1024 왼쪽·오른쪽에 둔다. 색은 albedo × (0.3 + 0.7 AO)이고
     노멀은 각 판의 탄젠트 공간(OpenGL +Y)이다. 판 두 장은 LOD0의 그 방향 폭·키(땅 아래 포함)와 같고 그림의 같은 자리를 쓴다.
3. 출력(`tree/`): `SM_tree_<name>.fbx`(메시 `SM_tree_<name>_LOD0`·`_LOD1`·`_LOD2`, 재질 슬롯 0 `M_tree_<name>_bark`,
   1 `M_tree_<name>_leaves`), `SM_tree_<name>_billboard.fbx`, `SM_tree_<name>_stump.fbx`, 앱 미리보기용 `SM_tree_<name>_LOD0.glb`,
   `T_tree_<name>_leaves_{basecolor(RGBA, A 잘라내기),normal,mask}.png`, `T_tree_<name>_billboard_{basecolor,normal}.png`,
   `textures/bark/T_tree_<name>_bark_{basecolor,normal,mask}.png`. 마스크는 R 금속 0, G AO, B 잎 투과(껍질·나이테 0), A 매끄러움이다.
   FBX는 건축 키트처럼 반 바퀴를 넣어 Unity (x, y, z) = Blender (X, Z, Y), Y 위, 1단위 1m, 피벗은 줄기 밑동 가운데 땅 높이다. 정점색은
   선형(`colors_type="LINEAR"`)으로 쓴다. 내보낸 FBX를 다시 읽어 이름·삼각형·크기와 정점색 범위(나무 R 최대 1 근처, 빌보드·
   그루터기 0)를 확인한다(`exportProblems`).
   검수: `hero.png`(LOD0), `lods.png`(LOD0·1·2·빌보드·그루터기 정사영), `wind.png`(R·G·B·A), `review.png`(모음과 아틀라스), `tree.json`.
4. `variant: tree`인 `pending` 메시 에셋 하나를 등록한다. `meta.files`에 FBX와 맵, `meta.sources`에 껍질·잎·나이테 스캔의 페이지·
   작가·라이선스가 있다. 파일이 다르면 `mesh.game_export_mismatch`(fail), 예산을 벗어나면 `mesh.tree_budget`, 잎 아틀라스가 형광
   연두면 `texture.neon_green`이다.

## 영상 계약

1. `text-to-video`는 영상 프리셋(`kind: "video"`)으로 컨셉 이미지 1장을 영상 크기 그대로 만들고(`concept` 에셋),
   `image-to-video`는 고른 이미지를 쓴다. 엔진이 목표 비율로 가운데를 잘라 줄이고(늘이지 않음) 투명 부분은 흰색에
   얹어 `video/input.png`로 저장한다. 자른 영역은 `meta.crop`이다. `concept: false`면 첫 프레임 없이 TI2V의 텍스트
   모드로 만든다(같은 시드 비교용).
2. 첫 프레임이 구도를 정하므로 카메라의 샷 크기·앵글은 컨셉 이미지 프롬프트에도 넣고, 움직임은 영상 프롬프트에만 넣는다.
   영상 프롬프트는 `주제. 움직임. 카메라 문장. 스타일.` 순서로 조립해 `params.videoPrompt`에 두고 조각을
   `videoPromptParts`에 남긴다. 요청에 `videoPrompt`가 있으면 조립하지 않고 공백만 정리해 그대로 보낸다(`videoPromptEdited`). H3는 공식 형식의 세 칸을 나누는 줄바꿈을 지킨다.
3. 레시피가 `video/request.json`을 쓰고 같은 worker를 두 측정 단계로 실행한다. `video`(`--phase denoise`)가 잡음을
   제거해 `video/scratch/latents.pt`와 `scratch/denoise.json`(보낸 값·시간)을 남기고, `video-decode`(`--phase decode`)가
   새 프로세스에서 VAE만 올려 복원한다. 한 프로세스에서 DiT를 내려도 MPS 메모리 약 8.5GiB가 남아 복원이 쓰지 못했기
   때문이다. 두 파일은 보관 분류 `intermediate`다. worker는 고정된 커밋의 스냅샷이 완전한지(샤드까지) 먼저 확인하고,
   없으면 내려받지 않고 SETUP 안내로 실패한다(`HF_HUB_OFFLINE`, `local_files_only`).
4. UMT5로 문장을 바꾼 뒤 인코더를 내리고, DiT(bf16)를 올려 잡음을 제거한다. 복원 단계는 VAE(float32)로 복원한다.
   `image-to-video`는 `WanImageToVideoPipeline`의 `expand_timesteps` 경로로 첫 프레임 latent를 고정한다. 시드는 CPU
   생성기라 같은 버전에서 재현된다. 모델 설정의 선택 키가 이 순서를 바꾸지 않고 복원 방식만 바꾼다.
   증류 DiT(`transformer`)·DMD 일정(`sampler`)은 받지 않는다(FastWan은 뺐다, DECISIONS).

   | 모델 설정 키 | 동작 |
   | --- | --- |
   | `vaeTiling: {tile, overlap}` | 복원 단계만 같은 모양의 타일로 나눠 복원한다(32의 배수). 축마다 `tile` 이하에서 가장 적은 수의 타일을 고르고, 이웃과 정확히 `overlap`만큼 겹치도록 타일 길이를 줄여 고르게 놓는다. 화면이 `tile` 이하인 축은 나누지 않는다(1280×704에 기본 704/320이면 높이 전체를 덮는 640×704 타일 3×1이라 가로 이음매가 없다). 타일 안은 diffusers 0.40.0 `tiled_decode`와 같은 순서(프레임별 `post_quant_conv` → 캐시를 쓰는 decoder → `unpatchify`)이고, 끝난 타일은 곧바로 CPU로 옮겨 겹침마다 합이 1인 선형 가중치로 섞은 뒤 [-1, 1]로 자른다. 이미지→영상의 첫 프레임 인코딩은 통째로 한다. 통째 복원과 픽셀이 조금 다르다 |
   | `mpsLowWatermarkRatio` | worker 시작 전에 `PYTORCH_MPS_LOW_WATERMARK_RATIO`로 넣는다(0보다 크고 1.7 이하). 이 선을 넘으면 PyTorch가 캐시를 놓고 명령을 일찍 내보낸다. 높은 상한은 기본(1.7)이라 메모리 부족으로 멈추지 않는다. 출력은 같다. 실제 값은 `result.json`의 `model.mpsWatermarks`, 단계별 MPS 할당은 `mpsMemory` |
   **LTX(`runtime: "ltx-2"`)** 는 3·4를 공식 DFR 파이프라인이 한 프로세스에서 한다(`video` 한 단계, `--phase` 없음).
   요청에 `files`(트랜스포머·Gemma 4 문장 인코더·영상/소리 VAE·공간 업스케일러)와 `detailingLora`의 저장소·커밋·파일을 싣고,
   worker가 고정 스냅샷의 파일마다 헤더·길이를 확인한 뒤 시작한다. 설치된 코드의 단계별 스텝이 `sampler.stageSteps`와 다르면
   모델을 올리기 전에 멈춘다. 품질 단계의 `spatialUpscalings`를 요청에 싣는다. `previz`(1)는 1단계(장면 크기의 절반,
   생성 키프레임 칸)와 2단계(디테일 IC-LoRA, 장면 크기)다. `final`(2)은 같은 장면 크기를 요청 `width`·`height`의 절반으로
   두고 결과를 2배(기본 3840×2176)로 보낸다. 공식 파이프라인이 1단계를 4분의 1, 2단계를 절반(= 장면 크기)에서 같은
   시드 오프셋으로 돌아 미리보기와 같은 장면을 만들고, 최종 크기 마무리 디테일(첫 스텝 성긴 타일 + 나머지 촘촘한 타일,
   루프 둘)을 더한다. 첫 프레임(`input.png`)은 두 단계 모두 장면 크기다. 각 루프의 스텝 시간과 시작한
   시각(`startedAt`, 앞은 적재·LoRA 적용 시간)은 `result.json`의 `passes`(미리보기 [8, 3], 최종 [8, 3, 1, 2]), 모델이 함께 만든 소리는 MP4 안과
   `audio`(표본율·길이)에 남는다. 트랜스포머는 단계마다 따로 짓고 내린다(`model.pipeline.stageWeights: "separate"`, 근거는
   DECISIONS). 최종 단계의 공식 코드 결함 두 가지(MPS 프레임의 Lanczos 확대, 시간 2배 없는 마무리의 시간 창 경계)는
   worker가 공식 함수를 감싸 우회한다(DECISIONS). 이미지→영상은 0번 프레임 latent를 입력 이미지로 바꾼다(세기 1.0). worker는 끝날 때 인터프리터 정리를
   건너뛰고 종료 코드만 남긴다(OpenImageIO 바인딩의 누수 경고가 실패 이유를 덮지 않게).
   **MiniMax H3(`runtime: "minimax-h3"`)** 는 diffusers 0.43.0 `MiniMaxH3Blocks`의 워크플로(프롬프트만 `t2va`, 첫 프레임이
   있으면 `fl2va`)를 블록 이름으로 세 조각에 나눠 세 측정 단계로 돈다. 32B 문장 인코더와 33B 영상 모델이 함께 들어가지
   않기 때문이다. `video-encode`(`--phase encode`)는 Qwen3-VL로 문장을 바꾸고(첫 프레임이 있으면 그 그림과 크기 조정 블록까지)
   인코더를 내린 뒤 첫 프레임을 VAE로 인코딩해 `scratch/condition.pt`·`scratch/encode.json`을 남긴다. `video`(`--phase denoise`)는
   트랜스포머와 두 스케줄러(영상·소리)만 올려 잡음을 제거하고 `scratch/latents.pt`·`scratch/denoise.json`을 남긴다.
   `video-decode`(`--phase decode`)는 VAE·소리 VAE로 복원하고 소리를 `scratch/audio.wav`(16비트 PCM)를 거쳐 MP4의 AAC
   256kbps로 넣는다. 모든 중간 파일은 `intermediate`다. 시드는 CPU 생성기로 잡음 제거 블록에만 들어가고(첫 프레임 인코딩은
   파이프라인 고정 생성기), 단계를 나눠도 한 번에 돈 것과 같은 입력이다. `steps`는 0을 포함한 시그마 격자 점 수라 모델 계산은
   `steps`−1번이고, 스텝 시간은 루프의 마지막 블록(스케줄러 갱신)에서 MPS를 동기화해 잰다. 블록마다의 AdaLN 투영(13B)은
   CPU에 둔 채 나머지만 MPS에 올리고, 타임스텝 블록이 스텝별 시간 값을 정한 직후 블록마다 투영을 올려 스텝별 출력을 남긴 뒤
   버린다(출력 동일, `result.json`의 `adalnTables`, 근거는 DECISIONS). 고정 스냅샷의 t2va·fl2va 부분
   (`text_encoder`·`transformer`·`vae`·`audio_vae`, 설정 파일)이 완전한지 먼저 확인한다. `transformer_ref/`(ref2va)와 원래 형식
   폴더는 받지 않는다. 요청 이미지는 엔진이 장면 크기로 맞춘 그림이어야 한다(다르면 멈춘다).
   모델 설정에 `stepLora`(저장소·커밋·파일)와 `sampler: {"kind": "hyperflow"}`가 있으면 잡음 제거 단계에서 HyperFlow LoRA를
   트랜스포머에 얹고 타임스텝·디노이저 블록 두 개만 그 패키지 것으로 바꾼다. 시그마 격자는 가중치 파일에서 읽고 `steps`는 9로
   고정이다(다르면 400). 파일의 판·혼합 값·격자·기준 커밋은 `meta.stepLora`에 남는다.
5. worker가 `video/video.mp4`(H.264, CRF·프리셋은 모델 설정의 `encode`), `first.png`·`middle.png`·`last.png`,
   `result.json`(보낸 값 `sent`, 단계별 초, 스텝별 초, MPS 드라이버 최대 할당, 단계 경계의 MPS 할당 `mpsMemory`, 버전)을 쓴다.
   복원 뒤 값 범위 변환(x·0.5 + 0.5, 자르기)은 CPU에서 한다(같은 값). 인코더를 닫은 뒤 MP4를
   다시 디코드해 프레임 수·크기가 요청과 같을 때만 `verified`를 남기고 성공한다. 잘린 파일이면 실패한다.
6. 엔진이 영상을 `pending` 에셋(`kind: "video"`, `role: "final"`)으로 등록한다. 미리보기는 가운데 프레임이다.

| 영상 `meta` 필드 | 값 |
| --- | --- |
| `model`, `repo`, `revision`, `mode` | 모델 id, 저장소·커밋, `i2v`·`t2v` |
| `pipeline`, `scheduler`, `flowShift` | worker가 실제로 쓴 파이프라인·스케줄러와 flow shift(H3는 영상 쪽. 소리 쪽은 `result.json`의 `model.audioFlowShift`) |
| `sampler`, `vaeTiling` | LTX의 `{kind: "dfr", stageSteps}`, Wan 타일 복원 설정. 없으면 `null` |
| `videoQuality`, `spatialUpscalings`, `sceneWidth`, `sceneHeight` | 고른 품질 단계(Wan은 `null`), 1·2, 첫 프레임·1·2단계의 장면 크기. `width`·`height`는 결과 크기다 |
| `runtime`, `workflow`, `detailingLora`, `stepLora`, `audio` | `diffusers`·`ltx-2`·`minimax-h3`, H3의 `t2va`·`fl2va`, LTX 디테일 LoRA의 저장소·커밋·파일, H3 HyperFlow LoRA의 저장소·커밋·파일과 격자, 모델이 함께 만든 소리(LTX·H3)의 표본율·길이(H3는 채널 수도). 해당 없으면 `null` |
| `prompt`, `negativePrompt` | 파이프라인이 받은 문장(worker 반환값). 다음 요청의 `videoPrompt`로 고쳐 보낸다 |
| `promptEdited`, `promptParts`, `camera` | 사람이 고친 문장인지, 조립 조각(주제·움직임·카메라 문장·스타일), 고른 카메라 id |
| `width`, `height`, `frames`, `fps`, `seconds`, `steps`, `guidance`, `seed` | 보낸 생성 조건 |
| `inputImage`, `crop` | 첫 프레임 파일(`video/input.png`, 보관 분류 `bases`)과 원본에서 자른 영역 |
| `firstFrame`, `lastFrame` | 첫·끝 프레임 PNG. 끝 프레임은 다음 클립의 시작 이미지로 쓸 수 있다 |
| `requestFile`, `resultFile` | `video/request.json`, `video/result.json`(스텝별 초 포함, 분류 `records`) |
| `timings`, `mpsPeakBytes`, `versions` | worker 안의 단계별 초, MPS 드라이버 최대 할당(표본), Python·torch·diffusers·transformers 버전 |
| `source`, `conceptAsset` | 버전 부모: 원본 이미지 또는 같은 작업의 컨셉 |

단계 측정(`/usr/bin/time -l`)이 최대 메모리의 기준이다. `mpsPeakBytes`는 worker가 스텝마다 읽은 참고값이다.

## 생성 UI와 표면 편집 계약

디자인 컴포넌트와 사용 흐름은 [DESIGN_SYSTEM](DESIGN_SYSTEM.md)을 따른다.
3D 컨셉 확인과 바로 생성은 UI의 명시적 선택이며 후보 수에 의존하지 않는다. 레거시 CLI의
`text-to-3d`는 계속 자동 생성을 지원한다. 주 화면에는 결과·간결한 상태를 보여 주고 상세 단계는
작업 기록 팝업에 표시한다. `job.json` 계측과 환경의 측정 기록은 그대로 유지한다.

`edit-asset`의 `plan`은 전체 보정과 레이어 목록이다.

- `brightness`, `contrast`, `saturation`: 픽셀 색 조절. `metallic`, `roughness`: 기존 PBR 계수에 곱할 유지 비율. 기본 1.
- `frame`(2D만): `{turns 0..3, flipX, crop, ratio, padding 0..0.5, background, width}`. `crop`은 회전·반전한
  이미지 기준 정규화 사각형 `{x,y,w,h}` 또는 예전 비율 이름(`square`·`portrait`·`landscape`·`wide`), `null`은 원래 크기.
  `padding`은 자른 영역 긴 변의 비율로 네 방향에 더하고 `background`(없으면 투명)로 채운다. `width`는 출력 가로
  픽셀(16~4096, 세로는 비율대로이며 4096을 넘지 않게 함께 줄인다). 줄일 때는 칸 평균, 정수배 확대는 최근접 픽셀이다.
- `layers`(32개 이하, `id`는 영문·숫자·`-`·`_`): 공통 `{id, type, name, visible, locked}`.
  - `color`: `{mode: match|fill, from, to, tolerance, region}`. `match`는 `from`과 가까운 색만, `fill`은 영역 전체를
    바꾸며 둘 다 원래 명암을 유지한다. `region`이 `null`이면 에셋 전체, `{strokes: []}`이면 아무 곳도 바꾸지 않는다.
    브러시 획은 순서대로 칠하기(1)·지우기(0)이고 가장자리 30%가 부드럽다. 2D 획은 `[u, v, 반지름, 모드]`로 **원본
    이미지** 정규화 좌표(반지름은 원본 가로 비율)라 회전·자르기를 바꿔도 같은 부위다. 3D 획은 `[x, y, z, 반지름(m), 모드]`
    glTF 모델 좌표 구이며, 삼각형을 UV에 래스터화해 구 안의 표면 텍셀만 고르고 UV 섬 바깥 여백으로 2텍셀 번진다.
    같은 색이 여러 부위에 있어도 칠한 부위만 바뀐다. 획은 2만 개까지 받는다.
  - `stamp`(로고·문구): `{uploadId, size, rotation, opacity, text?, textColor?, font?}`. 2D는 출력 이미지 기준 `x,y`와
    출력 가로 비율 크기, 3D는 미터 크기와 `position, normal, depth, clip`이다. `clip: connected`(새 레이어 기본)는
    찍은 면과 같은 위치 정점으로 이어진 표면 중 로고 방향을 보고 사각형·깊이 안에 드는 면만 받는다. 자물쇠·손잡이처럼
    튀어나온 부위에 붙인 로고가 옆면에서 멈춰 뒤 판으로 번지지 않는다. `projection`(예전 편집본)은 범위 안 모든 앞면이다.
    로고도 UV 섬 경계 여백으로 번져 필터링 때 끊겨 보이지 않는다.
- 적용 순서: 색 레이어(원본 색에서 고름) → 전체 보정 → 2D 구성 → 로고·문구 레이어(목록 순서). 색 레이어는 로고 위에 오지 않는다.
- 예전 설정(`recolor` 하나, `overlay` 하나, 문자열 `crop`)은 엔진과 화면이 같은 규칙으로 `color-1`·`stamp-1` 레이어로 옮긴다.

미리보기는 Web Worker, 최종 저장은 측정된 Python→Node 프로세스에서 **같은** `renderEdit`을 실행한다. 미리보기
텍스처만 1024px 이내로 표시하며 최종 파일은 원래 텍스처 해상도를 유지한다. 2D 미리보기는 출력 크기 조정을 생략한다
(좌표가 정규화돼 있어 모양은 같다). 형상(`meshContext`: 합친 정점·면·면 법선·경계 상자, 필요할 때 이음매 정점 병합과
UV 덮개)은 로고나 브러시 영역이 있을 때만 푼다. 1백만 면 상자 기준 1024px 미리보기 한 번에 20~120ms, 4K 저장의
브러시 영역 계산은 약 1초였다. CanvasTexture의 V 규약은 화면에 적용할 때만 뒤집는다. 저장 PNG와 glTF UV는 그대로다.

3D 로고는 선택한 면 주변을 평면 투영하여 원래 색 텍스처에 합성한다. 조각·불리언·형상 변경이나 실제 음각 기능은
아니며 곡면을 따라 늘여 감싸지도 않는다. 애니메이션, 스킨, 압축·특수 UV 메시에는 지원 범위를 명확한 오류로 알린다.
이 프로젝트의 정적 품질본이 대상이다. GLB 저장은 이미지 bufferView와 요청한 재질 계수만 바꾸고 모든 형상·UV·노멀·
면 인덱스 바이트를 보존한다.

결과는 `edit/asset.png` 또는 `edit/asset.glb`, `edit/source.*`(편집 기준), 레이어마다 `edit/logo-<레이어 id>.png`,
`edit/request.json`, `edit/stats.json`, 3D 검수 이미지다. 픽셀 계산용 `edit/scratch/`는 저장이 끝나면 지운다.
`meta.source`는 이전 버전을, `editBaseFile`, `editStampFiles`(레이어 id → 그림), `editPlan`은 재편집 기준과 설정을
가리킨다(예전 편집본은 `editStampFile` 하나). UI가 `replaceEdits: true`로 저장하면 기준 파일에 수정된 설정을
재적용하여 로고·보정이 중복으로 구워지지 않는다. 기본 API 호출은 선택한 현재 파일 위에 새 편집을 적용한다.

편집본의 원본 복셀 참조는 그대로 물려주지 않는다. 과거 복셀로 재구성하면 표면 편집이 사라지기 때문이다. 이전 버전을
열어 원본으로 돌아갈 수 있다. 파일·승인·프리비즈 참조는 덮어쓰지 않고 새 에셋을 만든다. 미저장 편집은 브라우저
IndexedDB에 `{version: 2, name, plan, stamps: [[레이어 id, {image, blob, upload, label}]], selected}`로 따로 보관하고
변경 0.4초 뒤, 창을 닫거나 앱이 가려질 때(`pagehide`·`visibilitychange`) 쓴다. 만들기 화면의 작성 중 요청은 localStorage에 둔다.
초안은 세대·수정번호를 보관하며 재편집이 새 세대를 선점한다. 저장 완료는 시작 때의 세대·수정번호와
같은 초안만 IndexedDB 트랜잭션에서 삭제한다. 대기 중 추가 수정은 창·초안에 남긴다. 문구 글꼴과
숨긴 미배치 로고도 보관하며 로고를 다시 켜면 표면 배치를 안내한다.

## 버전 계보와 보관 용량

- 보관함은 현재 보이는 카드만 다중 선택한다. 필터 밖으로 숨겨진 에셋은 선택에서 뺀다. 컬렉션 변경과
  태그 추가·제거·교체는 각 에셋 API를 순서대로 호출하고, 실패한 항목만 선택을 유지한다. 태그 추가·제거는
  서버의 작업 잠금 안에서 최신 목록을 읽어 적용한다. 작업 휴지통은 에셋이 속한 작업 id를 중복 제거한 뒤,
  같은 작업의 미선택 에셋·원본까지 옮긴다는 확인 창을 거쳐 기존 main 검증 통로를 쓴다.
- 예상 시간은 이미지·설명→3D·이미지→3D·재구성·설명→영상·이미지→영상의 같은 모델/출력 조건에서 완료된 기록 3개 이상을 쓴다.
  실패·재시도·다운로드 확인 또는 여부 미상인 기록은 제외하고 단계 시간 합계의 중앙값에서 처리 경과를 뺀다.
  대기 작업에는 앞선 작업의 남은 시간도 더한다. 기록 부족·중지·예상 초과 작업이 앞에 있으면 완료 예상은
  `null`이다. 주제별 난이도·다른 앱의 GPU 사용은 예측하지 못하므로 UI에는 분 단위의 대략적인 값만 표시한다.

- 버전의 부모는 `meta.source`(편집·재구성·복구·이미지→3D·이미지→영상)이고, 없으면 같은 작업의 `meta.conceptAsset`(설명→3D·설명→영상)이다.
  `lineage`는 현재 에셋에서 뿌리까지 올라간 뒤 뿌리의 모든 자손을 만든 순서로 펼친다. 부모 작업이 지워졌으면
  `missingParent`로 표시한다.
  이미지·메시·영상 모두 계보에 포함하며 편집 공간과 영상 상세는 같은 버전 이력 화면을 쓴다.
- 작업 폴더의 파일 분류: 에셋 `file`·메타의 기타 경로 → `results`, `sourceStateFile`·`editBaseFile`·`editStamp*`·
  `mesh/input.png`·`mesh/source.json`·`mesh/audit/decoded.npz`·`video/input.png`(`inputImage`) → `bases`(다시 만들기에 필요),
  `rawFile`·`optimizedFile` → `copies`, `preview`·`inspection*` → `previews`, `job.json`·`job.log`·`*.stats.json`·`*.bake.json`·
  요청/통계 JSON·`requestFile`·`resultFile` → `records`, `*/surface/*`·`*/lod-work/*`·`*/scratch/*`·`*/audit/*`(나머지) → `intermediate`, 그 밖은 `other`.
  휴지통으로 보낼 수 있는 것은 `intermediate`와 작업 폴더 전체뿐이다. 다른 작업이 `meta.source`로 가리키는 작업은
  `usedBy`에 나타나고, 폴더 전체를 보내면 그 버전의 계보에서 부모가 빠진다.
  대기·진행 요청의 실제 source·배치 source·원본 경로도 `usedBy`에 포함하고 그중 현재 파일을 읽어야
  하는 작업은 `activeUsedBy`다. 복사된 계보용 `sourceMeta`는 실제 입력 의존성에서 제외한다.

## 프리비즈 계약

프리비즈의 산출물은 그림이 아니라 **샷 값**이다. 그림은 사람이 승인할 수 있게 만든다.

- 레시피가 `previz/plan.json`(배치·샷 규칙)을 쓰고, 도구가 `previz/shots.json`(풀린 카메라
  값과 파일 목록)을 쓴다. 승인 상태는 `job.json`의 에셋에만 있다.
- 앱의 프리비즈 화면은 프리셋을 초안으로 불러와 컷 순서·길이·카메라를 고치고 `shots`로 보낸다. 고친 적이 없으면
  `shots`를 보내지 않아 기록의 `edited`가 거짓이다. 화면의 지도 카메라 계산(`electron-app/shared/previz.mjs`)은
  엔진의 식과 같아야 하며, 같은 에셋·프리셋으로 엔진이 기록한 좌표와 맞는지 테스트가 지킨다.
- `shared/previz-start.mjs`는 지원하는 한국어 표현만 규칙으로 읽어 배치·컷 초안과 반영 요약·미지원 안내를 만든다.
  renderer의 `previz-quick.js`가 설명 결과·간편 조절 화면을 그리며 기존 상세 편집과 같은 상태·요청 조립을 쓴다.
  설명 적용은 렌더를 실행하거나 품질 설정을 바꾸지 않는다. 기존 Runner를 거치는 `previz` 요청만 생성한다.
  요청의 선택 필드 `description`은 최대 2,000자 문자열로 검증해 `job.json.params`에 보관하는 메모다.
  엔진은 설명을 재해석하지 않고 검증된 `assets`·`shots`를 사용한다. 렌더를 불러오면 메모도 복원한다.
  localStorage 초안에는 입력 설명·마지막 적용 설명·해석 요약이 함께 남는다. 적용하지 않은 설명이 있으면
  이전 배치를 새 설명의 결과로 렌더하지 않도록 UI에서 적용을 안내한다.
- 샷 프리셋은 `config/presets.json`의 `previz.shotPresets`다. 장르는 코드가 아니라 이 목록이며
  컷 길이·렌즈·움직임·구도 규칙을 정한다. `focus: "hero"`는 장면의 첫 배치(에셋이나 대역)를 가리킨다.
- 대역은 `previz.standins`다. 부품(`box`·`cylinder`·`sphere`, 원기둥은 `axis`)을 카탈로그 치수 기준
  미터(`at`은 부품 중심, `size`는 부품 경계)로 적고, 부품 전체의 경계가 `size`와 같아야 한다. 설정을
  읽을 때 검사한다. 앱 지도는 `size`로, 엔진은 만든 도형의 경계로 피사체를 재기 때문이다. 정면은 −Y다.
- 레시피는 요청 치수에 맞춰 부품을 축마다 늘여 `params.assets[].parts`에 남기고, 도구는 대역 하나를
  메시 하나로 만든 뒤 GLB와 같이 바닥 중심을 배치 좌표에 맞춘다. 메시를 나누면 돌렸을 때 경계가 지도의
  회전 경계와 달라진다. 대역은 점토 설정과 관계없이 `look.standinColor`(기본 차가운 회색)로 칠한다.
- 프레이밍은 미터가 아니라 **피사체 단위**로 적는다. `distance: 1.0`이 피사체가 화면을 꽉
  채우는 거리이고 `2.0`은 그 두 배다. 그래서 같은 프리셋을 찻잔과 탑에 함께 쓸 수 있다.
  `azimuth` 0도는 피사체 정면(−Y), `height`·`targetHeight`는 피사체 높이의 배수다.
  `...End`가 붙은 값이 있으면 그 사이를 움직이고, `ease`(`inout`·`linear`)로 가감속한다.

| 샷 `meta` 필드 | 값 |
| --- | --- |
| `shot`, `label`, `purpose`, `move`, `order` | 샷 id, 이름, 연출 의도, 움직임 이름, 컷 순서 |
| `focus` | 이 샷이 겨냥한 장면 에셋 id 또는 `scene` |
| `seconds`, `fps`, `frames`, `ease` | 컷 길이와 프리비즈가 실제로 뽑은 프레임 수 |
| `lens`, `lensEnd`, `sensorWidth` | 렌즈(mm)와 센서 폭. 줌이 없으면 두 렌즈 값이 같다 |
| `start`, `end` | `{position, target, lens}`. 미터 단위 월드 좌표(Blender Z 위) |
| `framing` | 프리셋이 준 상대 규칙 원본 |
| `depthRange` | 깊이 맵의 near·far(m). 이 값이 없으면 깊이 그림을 해석할 수 없다 |
| `renderer`, `resolution`, `clay`, `renderSeconds` | 어떤 스케치로 승인했는지와 그 비용 |
| `files` | `animatic`(mp4), `key`(대표 프레임), `color`·`depth`·`line` 목록 |
| `pathFile` | 프레임별 카메라 값이 든 `previz/shots.json` 경로 |

| `sequence` | 컷을 이어 붙인 한 편에서의 자리: `{file, seconds, at, start, end}`. `at`은 초, `start`·`end`는 프레임 |
| `blendFile` | 모든 컷이 한 타임라인에 든 Blender 장면(`previz/scene.blend`) |

- `previz/sequence.mp4`는 컷 애니매틱을 순서대로 이은 한 편이다. Blender 시퀀서로 다시 렌더하지
  않고 잇기만 한다. `shots.json`의 `sequence.cuts`가 컷별 시작 프레임을 담는다.
- `previz/scene.blend`에는 컷마다 `CAM_<샷 id>` 카메라가 있고, 타임라인 마커가 컷 시작 프레임에서
  그 카메라로 바꾼다. 텍스처를 파일 안에 넣어 작업 폴더 밖에서도 열리고, 열면 카메라 시점이다.
  사람이 Blender에서 카메라를 손으로 고치는 출발점이며 엔진은 이 파일을 다시 읽지 않는다.
- 프레임별 카메라 값은 `job.json`을 불리므로 `shots.json`에만 둔다. `job.json`은 시작·끝만 든다.
- 깊이는 `depthRange`로 정규화한 그림이고 샷 안에서 축척이 고정된다. 윤곽선은 그 깊이에
  소벨을 걸어 얻는다. 둘 다 나중 영상 모델의 조건 입력으로 쓸 수 있게 남긴다.
- 파일은 `previz/shots/<샷 id>/`에 모인다. `aux: "keys"`는 처음·중간·끝 프레임만,
  `"all"`은 모든 프레임의 깊이·윤곽을 남긴다.
