# 직접 해야 하는 준비

에이전트가 대신할 수 없는 로그인·승인·설치와, 모델 선택 참고 자료를
모았다. 단계마다 끝나면 `npm run doctor`로 확인한다.

## 지금 상태

2026-12-11에 M5 Ultra 96GB로 옮겼다. `output/`만 옮겼고 엔진·가중치는 새 기기에 다시 준비한다. 아래는 새 기기 기준이다.

| 항목 | 상태 |
| --- | --- |
| 엔진 Python 환경(`uv sync --frozen`), 앱 의존성(`npm ci`) | 설치됨 (2026-12-11) |
| Hugging Face 로그인, LTX-2.5·디테일 LoRA 게이트 동의 | 완료 (2026-12-11). DINOv3 승인은 계정에 남는다 |
| 기본 영상 LTX-2.5 환경 `engines/ltx-2`와 가중치(약 72GB) | 설치됨 (2026-12-11). 아래 5단계 |
| 선택 2D FLUX.2 klein 4B, BiRefNet 가중치 | 받음 (2026-12-12). 없으면 첫 2D 생성·배경 제거 때 자동으로 받는다 |
| TRELLIS.2 Mac 엔진·가중치, CPU 표면·PBR 도구, xatlas 병합 수정 빌드 | 설치됨 (2026-12-12). `scripts/setup_trellis.sh`(xatlas 포함)와 3단계 |
| 기본 3D Pixal3D 코드·NAF·가중치(약 24GB), 선택 화각 추정 MoGe-1(코드 사본·가중치 약 1.2GB) | 설치됨 (2026-12-12). TRELLIS.2 엔진 다음에 `scripts/setup_pixal3d.sh` |
| 기본 2D FLUX 3 Image Klein 게이트 동의와 가중치(약 40GB) | 완료 (2026-12-12). 아래 4단계 |
| 선택 영상 Wan2.2 TI2V 5B 환경 `engines/video`와 가중치(34.2GB) | 없음. 아래 6단계 |
| MiniMax 제외 지역 사용 승인(개인) | 완료 (2026-12-20). 아래 7단계 |
| 선택 영상 MiniMax H3 환경 `engines/minimax-h3`와 가중치(약 144GB) | 완료 (2026-12-20, 환경·고정 커밋 가중치). 아래 7단계 |
| 건축·지형·바위·나무 CC0 재질과 스캔(565MB) | 받음 (2026-12-12). `.venv/bin/python -m local_assets_engine.materials fetch` |
| gltfpack | 없음. `npm i -g gltfpack` |
| Xcode 27.2와 Metal Toolchain | 설치됨 (2026-12-12). 2단계 |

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

## 2. Xcode와 Metal 가속

TRELLIS.2·Pixal3D의 희소 합성곱(`flex_gemm`)과 Metal 메시·래스터 패키지를 빌드하려면 Xcode의 Metal 컴파일러가
필요하다. 없으면 같은 계산을 순수 PyTorch 대체 경로로 하며 느리다.

1. App Store에서 Xcode를 설치하고 한 번 실행해 첫 실행 설치를 마친다. 설치 용량이 10GB 이상이다.
2. Metal Toolchain(약 840MB)을 받는다. `xcode-select`가 아직 Command Line Tools를 가리켜도 된다.
   ```bash
   DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -downloadComponent MetalToolchain
   ```
3. `scripts/setup_trellis.sh`를 다시 실행한다. Xcode를 찾아 빠졌던 Metal 패키지만 새로 빌드한다.
4. `npm run doctor`에서 "Xcode Metal 컴파일러"와 "TRELLIS Metal 텍스처 가속"이 ✓인지 본다.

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

현재 기본값은 비교 후 채택한 **FLUX 3 Image Klein**(bf16, 2026-12-12)이다. 비교와 라이선스는 DECISIONS에 있다. 아래 표는 2026-09-16 후보 조사 기록이다.
실사·애니도 같은 가중치로 만들 수 있다. 앱의 생성 설정에서 이미 설치된 Z-Image Turbo를 선택해 비교할 수 있다.
새 모델 설치는 필요 없다. 기본 모델을 바꾸려면 같은 프롬프트·시드로 비교하고 승인 후
`config/presets.json`의 `imageModel`을 바꾼다. 선택지는 `imageModels`, 종류별 기본은 프리셋의 `imageModel` id다.

| 후보 | 라이선스 | 게이트 | 저장소 크기 | 최종 수정 | mflux 명령 | 메모 |
| --- | --- | --- | --- | --- | --- | --- |
| Z-Image Turbo | Apache-2.0 | 없음 | 32.9GB | 2026-01-30 | `mflux-generate-z-image-turbo` | 예전 기본값. 가중치를 받아 두었으므로 되돌리기 쉽다 |
| Z-Image (비-Turbo) | Apache-2.0 | 없음 | 20.5GB | 2026-01-28 | `mflux-generate-z-image` | 스텝이 많아 느린 대신 품질 여지가 있다 |
| FLUX.2 klein 4B | Apache-2.0 | 없음 | 23.7GB | 2026-02-24 | `mflux-generate-flux2` | 선택지(bf16·8-bit). 2026-09-16부터 12-12까지 기본값. 9B판은 비상업 라이선스라 쓰지 않는다 |
| Qwen-Image-2512 | Apache-2.0 | 없음 | 57.7GB | 2025-12-31 | `mflux-generate-qwen` | 이미지 안 글자에 강하다고 알려짐. 가장 무거워 이 기기에는 부담 |
| FLUX.1 schnell | Apache-2.0 | 자동 승인 | 57.8GB | 2024-08-16 | `mflux-generate` + `--model schnell` | 오래된 세대 |

Qwen3-Image는 오픈웨이트가 없다(2026-09-16 조회에서 저장소 없음).

**FLUX 3 Image Klein(사용자, 2026-12-12 완료):** 게이트 모델이다. 아래 페이지에 로그인한 계정으로 동의한다.
FLUX Kommunity License라 연 매출 500만 달러 미만이면 결과물을 상업적으로 쓸 수 있고, 배포 전 사람의 검토와
법이 요구하는 곳의 AI 생성 표시가 조건이다(DECISIONS의 "FLUX 3 Image Klein 후보").
<https://huggingface.co/black-forest-labs/flux-3-image-klein>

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

## 5. 기본 영상 모델 준비 (LTX-2.5)

Lightricks 공식 DFR 파이프라인으로 도는 22B 모델이다. 라이선스는 연 매출 1,000만 달러 미만 주체에 상업 이용까지
무료라 개인 작업(유튜브 포함)에 쓰고, 회사 소속 작업에는 쓰지 않는다(근거는 [DECISIONS](DECISIONS.md)의 "LTX-2.5" 절).
통합 메모리 64GB 이상이 필요하다(1080p 미리보기 실측 약 50GiB). 두 저장소 모두 Hugging Face에서 로그인한 뒤
동의해야 받을 수 있다: [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5),
[디테일 LoRA](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler).
엔진은 작업 안에서 가중치를 내려받지 않는다.

1. 실행 환경을 만든다. 공식 코드를 커밋에 고정해 `engines/ltx-2`에 받고 `.venv`(Python 3.13, torch 2.14, 약 1GB)를 만든다.

   ```bash
   scripts/setup_ltx.sh
   ```

2. 가중치를 받는다(합계 약 72GB). 트랜스포머 42.0GB, Gemma 4 문장 인코더 26.3GB, VAE·업스케일러 약 2.8GB와
   디테일 LoRA다. 끊기면 같은 명령을 다시 실행하면 이어서 받는다.

   ```bash
   for i in $(seq 1 40); do HF_HUB_DISABLE_XET=1 .venv/bin/hf download Lightricks/LTX-2.5 \
     --revision 69ecadd4932572caf956135d41cbcdbd697aa442 \
     diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
     text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
     vae/ltx-2.5-video-vae-bf16.safetensors vae/ltx-2.5-audio-vae-bf16.safetensors \
     latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors && break; sleep 15; done
   HF_HUB_DISABLE_XET=1 .venv/bin/hf download Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler \
     --revision 0d85601add8298d431507144d370c9aa00ac7863 ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors
   ```

3. `npm run doctor`의 "LTX-2.5 22B (DFR) 실행 환경 (Lightricks LTX-2)", "가중치 (@69ecadd4)", "영상 생성"이 ✓이면
   된다. 스텝이 정해져 있어(8 + 3) `steps`·`guidance`·`negativePrompt`는 비워 둔다.

## 6. 선택 영상 모델 (Wan2.2 TI2V 5B)

LTX를 쓸 수 없는 작업(회사 소속 작업 등)에만 쓴다. 라이선스는 Apache-2.0이고 로그인·접근 승인이 필요 없다(확인 기록은
[DECISIONS](DECISIONS.md)의 "최종 영상 경로"). 원본 50스텝이라 5초 720p 한 편에 M4 Max에서 약 2시간 걸렸다.

1. 가중치를 받는다. 34.2GB이며, 끊겨도 이어받도록 HTTP 방식으로 받는다. 커밋은 `config/presets.json`의
   `videoModels`의 `revision`과 같다.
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
3. `npm run doctor`의 "Wan2.2 TI2V 5B 실행 환경 (diffusers, 선택)"과 "가중치 (@b8fff731, 선택)"가 ✓이면 된다.
   요청에 `"videoModel": "wan2.2-ti2v-5b-tiled"`(복원만 타일)나 `"wan2.2-ti2v-5b"`를 넣어 고른다.

## 7. 선택 영상 모델 (MiniMax H3)

33B 영상 모델이 소리까지 함께 만든다. 공개 가중치는 짧은 변 768(1344×768), 24fps, 5~15초다. 라이선스는 한국을 제외
지역으로 두어 MiniMax의 서면 승인이 있어야 쓸 수 있다. 개인으로 승인받았다(2026-12-20, 조건은 [DECISIONS](DECISIONS.md)의
"MiniMax H3" 절). 신청 때 동의한 확약(라이선스 준수, 안전장치, 하위 이용자 구속, 기밀 유지, 면책)을 지키는 동안만
유효하다. 회사 소속 작업에는 쓰지 않는다.
문장 인코더(Qwen3-VL 32B)와 영상 모델을 단계마다 따로 올려 통합 메모리 96GB에서 돈다. 로그인·게이트 동의는 필요 없다.

1. 실행 환경을 만든다. `engines/minimax-h3/.venv`(Python 3.13)에 torch 2.14, diffusers 0.43.0, transformers 5.27.1,
   accelerate, peft, imageio-ffmpeg와 HyperFlow 로더를 버전 고정으로 설치한다(torch는 uv 캐시, 나머지는 수백 MB 안쪽).

   ```bash
   scripts/setup_h3.sh
   ```

2. 가중치를 받는다(합계 약 144GB: 문장 인코더 66.7GB, 트랜스포머 66.3GB, VAE 10.4GB, 소리 VAE 0.6GB). t2va·fl2va가
   쓰는 루트 폴더만 받고 `transformer_ref/`(ref2va)와 원래 형식 폴더(`FL2VA/`·`Ref2VA/`)는 받지 않는다. 끊기면 같은
   명령을 다시 실행한다.

   ```bash
   for i in $(seq 1 40); do HF_HUB_DISABLE_XET=1 .venv/bin/hf download MiniMaxAI/MiniMax-H3 \
     --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
     --include "transformer/*" --include "text_encoder/*" --include "vae/*" --include "audio_vae/*" \
     --include "scheduler/*" --include "audio_scheduler/*" --include "tokenizer/*" --include "processor/*" \
     --include "model_index.json" --include "modular_model_index.json" --include "LICENSE" && break; sleep 15; done
   ```

3. `npm run doctor`의 "MiniMax H3 33B 실행 환경 (diffusers Modular, 선택)"과 "가중치 (@12253298, 선택)"가 ✓이면 된다.
   요청에 `"videoModel": "minimax-h3"`를 넣어 고른다. `frames`는 17n+5(5초 124, 10초 243, 15초 345)로 내린다.
   `guidance`·`negativePrompt`는 비워 둔다(CFG 증류).
4. 8스텝 선택지(HyperFlow LoRA, 2.8GB)를 쓰려면 아래로 받고 요청에 `"videoModel": "minimax-h3-hyperflow"`를 넣는다. 스텝 수는
   고정이다. H3와 같은 라이선스라 위 조건을 함께 지킨다.

   ```bash
   HF_HUB_DISABLE_XET=1 .venv/bin/hf download VideoRebirthAI/hyperflow \
     --revision 5bde94d7de3e78dafa2abc43ee2f280a1cb244e8 \
     minimax_h3_hyperflow_8step_v1.0.safetensors hyperflow.json LICENSE NOTICE
   ```
