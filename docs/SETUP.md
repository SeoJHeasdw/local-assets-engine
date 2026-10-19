# 직접 해야 하는 준비

에이전트가 대신할 수 없는 로그인·승인·설치와, 모델 선택 참고 자료를
모았다. 단계마다 끝나면 `npm run doctor`로 확인한다. 기준일은 2026-09-22이다.

## 지금 상태

| 항목 | 상태 |
| --- | --- |
| 엔진 Python 환경(bpy 5.2.2, mflux 0.19.1, BiRefNet 의존성), gltfpack, Electron | 설치됨 |
| TRELLIS.2 Mac 엔진 `engines/trellis-mac` | 설치됨. Metal 텍스처 가속은 빠짐 (Xcode 없음) |
| FLUX.2 klein 4B, Z-Image Turbo, TRELLIS.2, BiRefNet 가중치 | 내려받기 완료 (2026-09-16) |
| CPU 표면·PBR 도구(scikit-image 0.26.0, point-cloud-utils 0.34.0, xatlas) | 설치됨 (2026-09-17). `scripts/setup_trellis.sh`에 포함 |
| 품질본 UV용 xatlas 병합 수정 빌드 (`engines/xatlas`, 소스 340KB를 받아 dylib 2개 약 450KB) | 빌드함 (2026-10-19, Apple clang 21.0.0). `scripts/setup_trellis.sh`가 부르고 `scripts/setup_xatlas.sh`로 따로 실행할 수 있다. Command Line Tools의 `clang++`만 쓴다(Xcode 불필요). 없으면 휠로 펼쳐 느리다. 컴파일러를 갱신해도 다시 빌드하지 않는다(근거는 [DECISIONS](DECISIONS.md)) |
| Hugging Face 로그인, DINOv3 승인 | 완료 (2026-09-16). `npm run doctor`에서 3D 생성 ✓ |
| 영상 모델 Wan2.2 TI2V 5B (환경 `engines/video`, 가중치 34.2GB) | 설치됨 (2026-09-24). 가중치 sha256 확인. 문장 인코더·VAE는 기본 모델도 이것을 쓴다. 아래 5단계 |
| 건축 키트 CC0 재질 (Poly Haven `raw_plank_wall` 4k·`rough_wood` 2k, 48MB) | 받음 (2026-10-16). 새 기기에서는 `.venv/bin/python -m local_assets_engine.materials fetch` |
| 지형·바위 CC0 스캔 (`scanLibrary`: Poly Haven 질감 5종·바위 모델 3종, ambientCG `Grass004`, 약 260MB) | 받음 (2026-10-17). 같은 명령이 함께 받는다. `--scan <id>`로 하나만 받을 수 있다 |
| 나무 CC0 스캔 (`scanLibrary`: Poly Haven 껍질 질감 3종 4k, 나무 모델의 잎·잔가지 텍스처 3종, 약 271MB) | 받음 (2026-10-17). 같은 명령이 함께 받는다 |
| 3스텝 증류판 FastWan2.2-TI2V-5B 트랜스포머 (10.0GB) | 받음 (2026-09-24), sha256 확인 (2026-10-19). 기본 영상 모델(2026-10-19 사용자 승인), `npm run doctor`에서 영상 생성 ✓. 아래 6단계 |

## 0. 가중치 내려받기가 끊길 때

2026-09-16 밤에는 회선이 불안정해 큰 파일이 여러 번 끊겼다(DNS 실패, 연결 초기화,
xet 클라이언트 오류). 받다 만 파일은 이어받을 수 있으니 같은 명령을 다시 실행한다.

단, 이어받기는 **일반 HTTP 방식에서만** 된다. 2026-09-22에 기본(xet) 방식으로 Wan2.2를 받다가 Ctrl+C로 끊었을 때,
28분 동안 받은 1.86GB가 남지 않았다(xet 조각 캐시 0B, 큰 파일 0개 완료). HTTP 방식은 파일마다 `blobs/*.incomplete`로
남겨 끊긴 곳부터 받는다. 회선이 불안정하거나 중간에 멈출 수 있으면 `HF_HUB_DISABLE_XET=1`을 붙인다.

```bash
# xet 대신 일반 HTTP로 받고, 끊기면 다시 시도한다
for i in $(seq 1 40); do HF_HUB_DISABLE_XET=1 hf download microsoft/TRELLIS.2-4B && break; sleep 15; done
```

`--include`는 값을 하나만 받는다. 여러 개를 붙이면 파일 이름으로 해석돼 아무것도
받지 않고 성공으로 끝나므로, 특정 파일만 받을 때는 파일 경로를 그대로 적는다.

```bash
hf download Tongyi-MAI/Z-Image-Turbo transformer/diffusion_pytorch_model-00001-of-00003.safetensors
```

`npm run doctor`의 가중치 항목은 고정한 커밋(이미지 모델은 `refs/main`)의 스냅샷이 가리키는 파일이 모두 있고
헤더와 크기가 맞는지로 판단한다. 영상 모델은 모든 샤드까지 본다. 작은 설정 파일만 받아진 상태를 완료로 착각하지 않기
위해서다. 끊긴 내려받기의 `blobs/*.incomplete`가 남아 있어도 판정을 바꾸지 않고, 스냅샷이 덜 찼을 때 10분 안에 고쳐 쓴
`.incomplete`가 있으면 "받는 중"으로 표시한다.

## 1. Hugging Face 로그인과 DINOv3 승인 — 완료 (2026-09-16)

로그인과 Meta의 DINOv3 접근 승인이 끝났다. TRELLIS.2가 입력 이미지를 읽는 데 쓰는
모델이라 이것이 3D 생성의 전제였다.

상업 이용·지역·재배포/표기 조건은 2026-09-22 원문으로 확인해 [DECISIONS](DECISIONS.md)에 기록했다.
모델 접근 승인 이외에 이번 기능을 위해 새로 로그인하거나 설치할 것은 없다.

`briaai/RMBG-2.0` 접근 요청은 하지 않는다. 비상업 라이선스라서, 엔진이 TRELLIS의
배경 제거 모델을 BiRefNet(MIT)으로 바꿔 불러오도록 해 두었다.

## 2. Xcode와 Metal 텍스처 가속 (보류, 선택)

**회사 기기라 설치를 보류했다.** 관리 정책을 우회하지 않는다. 필요해지면 IT에 정식으로 요청한다.

현재 품질 경로는 CPU 표면 재구성과 원본 PBR 굽기를 사용하므로 **Xcode가 필요하지 않다**.
아래는 이전 Mac 포트의 Metal 경로를 별도로 비교하려는 경우에만 해당한다. 설치만으로 현재
생성 경로가 바뀌지는 않으며, 도입하려면 같은 입력·시드의 품질·메모리를 다시 검증한다.

1. App Store에서 Xcode를 설치한다. 설치 용량이 10GB 이상이다.
2. 터미널에서 다음을 차례로 실행한다.
   ```bash
   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
   sudo xcodebuild -license accept
   xcodebuild -downloadComponent MetalToolchain
   xcrun -f metal   # 경로가 나오면 성공
   ```
3. `scripts/setup_trellis.sh`를 다시 실행한다. 빠졌던 Metal 패키지만 새로 빌드한다.
4. `npm run doctor`에서 "TRELLIS Metal 텍스처 가속"이 ✓인지 본다.

## 3. 첫 3D 확인

3D 작업 안에서는 가중치를 내려받지 않는다. doctor에서 고정 가중치가 빠졌다면 로그인·DINOv3 승인 후
아래 명령으로 먼저 준비한다. 가중치 합계는 약 **18GB**다(TRELLIS.2 16.2GB, decoder 148MB,
DINOv3 1.21GB, BiRefNet 444MB; 설정 파일 별도). 같은 커밋은 캐시를 재사용한다.

```bash
HF_HUB_DISABLE_XET=1 .venv/bin/hf download microsoft/TRELLIS.2-4B --revision af44b45f2e35a493886929c6d786e563ec68364d
HF_HUB_DISABLE_XET=1 .venv/bin/hf download microsoft/TRELLIS-image-large --revision 25e0d31ffbebe4b5a97464dd851910efc3002d96 --include 'ckpts/ss_dec_conv3d_16l8_fp16.*'
HF_HUB_DISABLE_XET=1 .venv/bin/hf download facebook/dinov3-vitl16-pretrain-lvd1689m --revision ea8dc2863c51be0a264bab82070e3e8836b02d51
HF_HUB_DISABLE_XET=1 .venv/bin/hf download ZhengPeng7/BiRefNet --revision e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4
```

doctor는 설정 JSON, safetensors 헤더·전체 데이터 길이, 인덱스의 샤드와 TRELLIS의 선언된 checkpoint를
확인한다. 이는 빈 파일·끊긴 파일의 준비 검사이며 전체 payload SHA-256 재계산이나 실제 생성의
메모리 안정성 검증을 뜻하지 않는다.

1. `./app.sh`로 앱을 연다. 3D 소품 → 설명으로 시작 → 한 번에 3D까지 → "3D 만들기".
   터미널로는 다음과 같다.
   ```bash
   .venv/bin/python -m local_assets_engine run text-to-3d --params '{"subject": "wooden treasure chest"}'
   ```
2. 첫 실행은 모델 적재·셰이더 준비가 포함돼 오래 걸릴 수 있다.
   기본 결과는 `output/jobs/<작업 ID>/mesh/asset.glb`(품질본) 하나다.
   각각의 `.opt.glb`는 전송용 사본이다. 카드에는 실제 GLB 렌더가 보이고 여섯 방향 검수도 제공한다.
3. 실패하면 앱 작업 카드의 오류와 `output/jobs/<작업 ID>/job.log`를 본다.
   외부 모니터를 여러 대 쓰는 중에 "GPU 감시" 오류가 나면 모니터를 줄이고 다시 시도한다.
4. 앱의 환경 화면 → 측정 기록에 단계별 시간과 최대 메모리가 쌓인다.
   `npm run bench`로도 볼 수 있다. 장비 교체 판단의 근거로 쓴다.

   결과 메시는 앱의 3D 미리보기로 보거나, 같은 각도로 렌더해 비교할 수 있다.
   텍스처 품질처럼 통계로 드러나지 않는 문제는 이렇게 봐야 보인다.

   ```bash
   .venv/bin/python scripts/preview_glb.py output/jobs/<작업 ID>/mesh/asset.glb preview.png
   ```

## 4. 2D 모델 정하기

현재 기본값은 비교 후 채택한 **FLUX.2 klein 4B**다. 아래 표는 2026-09-16 후보 조사 기록이다.
실사·애니도 같은 가중치로 만들 수 있다. 앱의 생성 설정에서 이미 설치된 Z-Image Turbo를 선택해 비교할 수 있다.
새 모델 설치는 필요 없다. 기본 모델을 바꾸려면 같은 프롬프트·시드로 비교하고 승인 후
`config/presets.json`의 `imageModel`을 바꾼다. 선택지는 `imageModels`, 종류별 기본은 프리셋의 `imageModel` id다.

| 후보 | 라이선스 | 게이트 | 저장소 크기 | 최종 수정 | mflux 명령 | 메모 |
| --- | --- | --- | --- | --- | --- | --- |
| Z-Image Turbo | Apache-2.0 | 없음 | 32.9GB | 2026-01-30 | `mflux-generate-z-image-turbo` | 예전 기본값. 가중치를 받아 두었으므로 되돌리기 쉽다 |
| Z-Image (비-Turbo) | Apache-2.0 | 없음 | 20.5GB | 2026-01-28 | `mflux-generate-z-image` | 스텝이 많아 느린 대신 품질 여지가 있다 |
| FLUX.2 klein 4B | Apache-2.0 | 없음 | 23.7GB | 2026-02-24 | `mflux-generate-flux2` | **현재 기본값**(2026-09-16 채택). 이 명령의 기본 모델이라 인자가 필요 없다. 9B판은 라이선스가 달라 확인 전 사용 금지 |
| Qwen-Image-2512 | Apache-2.0 | 없음 | 57.7GB | 2025-12-31 | `mflux-generate-qwen` | 이미지 안 글자에 강하다고 알려짐. 가장 무거워 이 기기에는 부담 |
| FLUX.1 schnell | Apache-2.0 | 자동 승인 | 57.8GB | 2024-08-16 | `mflux-generate` + `--model schnell` | 오래된 세대 |

Qwen3-Image는 오픈웨이트가 없다(2026-09-16 조회에서 저장소 없음).

크기와 라이선스는 2026-09-16에 Hugging Face API의 표기를 읽은 값이다. 채택 전에 확인한다.

- 라이선스 원문과 이용 지역 제한. Hunyuan 계열처럼 한국을 제외하는 경우가 있다.
- 같은 프롬프트·시드로 만든 결과의 스타일 일관성
- 환경 화면 측정 기록의 생성 시간과 최대 메모리

바꾸는 예시는 다음과 같다. `command`는 엔진 환경의 `.venv/bin/`에 있는 mflux 명령이다.
명령마다 모델 선택 옵션이 다르면 `recipes/image.py`의 인자 조립도 함께 고친다.

```json
"imageModel": {
  "id": "qwen-image",
  "label": "Qwen-Image",
  "command": "mflux-generate-qwen",
  "repo": "Qwen/Qwen-Image",
  "license": "Apache-2.0",
  "steps": null,
  "quantize": 8
}
```

채택하면 [DECISIONS](DECISIONS.md)에 날짜·출처·비교 결과를 남긴다.

## 5. 영상 모델 준비 (Wan2.2 TI2V 5B)

라이선스는 Apache-2.0이고 로그인·접근 승인이 필요 없다(확인 기록은 [DECISIONS](DECISIONS.md)의 "최종 영상 경로").
엔진은 작업 안에서 이 가중치를 내려받지 않는다. 34GB를 받는 동안 대기열이 막히지 않게 먼저 받아 둔다.

1. 가중치를 받는다. 34.2GB이며, 끊겨도 이어받도록 HTTP 방식으로 받는다. 커밋은 `config/presets.json`의
   `videoModel.revision`과 같다.
   ```bash
   for i in $(seq 1 40); do HF_HUB_DISABLE_XET=1 .venv/bin/hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
     --revision b8fff7315c768468a5333511427288870b2e9635 && break; sleep 15; done
   ```
2. 실행 환경을 만든다. `engines/video/.venv`(Python 3.13)에 torch 2.14, diffusers 0.40.0, transformers 5.17.0,
   accelerate, ftfy, sentencepiece, imageio-ffmpeg를 설치한다. torch는 엔진과 같은 버전이라 uv 캐시를 쓰고,
   나머지를 새로 받는다(수백 MB 안쪽).
   ```bash
   scripts/setup_video.sh
   ```
3. `npm run doctor`에서 Wan2.2 실행 환경 항목이 ✓인지 본다. "영상 생성"은 기본 모델이 쓰는 6단계의 DiT까지 받아야 ✓가
   된다. 가중치 항목이 ✗이면 빠진 파일 이름이 함께 나온다.
4. 첫 측정. 6단계까지 마친 뒤 같은 설명·시드로 텍스트 모드와 컨셉 이미지→영상을 한 번씩 만든다. 기본 모델(FastWan)로
   5초 한 편에 13~16분 걸린다. 앱의 환경 화면 → 측정 기록이나 `npm run bench`로
   단계별 시간과 최대 메모리를 본다.
   ```bash
   .venv/bin/python -m local_assets_engine run text-to-video --params '{"subject":"a red fox in a snowy pine forest",
     "motion":"the fox trots toward the camera","camera":{"shot":"close-up","angle":"low","move":"dolly-in"},"seed":42,"concept":false}'
   .venv/bin/python -m local_assets_engine run text-to-video --params '{"subject":"a red fox in a snowy pine forest",
     "motion":"the fox trots toward the camera","camera":{"shot":"close-up","angle":"low","move":"dolly-in"},"seed":42}'
   ```
   메모리가 모자라 끊기면 `"width":832,"height":480` 또는 `"frames":81`로 줄인 결과를 같은 시드로 만든다.
   결과는 `output/jobs/<작업 ID>/video/`의 `video.mp4`, 보낸 문장·설정·스텝별 시간은 같은 폴더의 `result.json`이다.

## 6. 기본 영상 모델 받기 (FastWan2.2-TI2V-5B, 3스텝 증류판)

원본 50스텝은 1280×704·121프레임 한 편에 이 기기에서 약 2시간이 걸린다(추정, [DECISIONS](DECISIONS.md)의 FastWan 절).
기본 모델은 같은 모델을 3스텝으로 증류한 판이고, 그 트랜스포머만 받는다. 라이선스는 Apache-2.0이고 게이트가 없다.
text_encoder·vae는 원본과 sha256이 같아서 받지 않는다(5단계의 원본 캐시를 쓴다).

```bash
for i in $(seq 1 40); do HF_HUB_DISABLE_XET=1 .venv/bin/hf download FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers \
  --revision 3e187042a324f6f5fb68fd22110a78725253de8f --include "transformer/*" && break; sleep 15; done
```

받은 파일의 sha256이 아래와 같은지 확인한다(HF 기록의 `lfs_sha256`과 같다). 10GB라 30초쯤 걸린다.

```bash
shasum -a 256 ~/.cache/huggingface/hub/models--FastVideo--FastWan2.2-TI2V-5B-FullAttn-Diffusers/snapshots/3e187042a324f6f5fb68fd22110a78725253de8f/transformer/diffusion_pytorch_model.safetensors
# a1cf4acd5d0242ca0cad68e115064f4ac7e748686c9cf0da050ce87decc6b9bf
```

`npm run doctor`의 "FastWan2.2 TI2V 5B (3스텝) 가중치 (@3e187042)"와 "영상 생성"이 ✓이면 된다. 3스텝·CFG 없음으로
고정이라 요청의 `steps`·`guidance`·`negativePrompt`는 비워 둔다.
