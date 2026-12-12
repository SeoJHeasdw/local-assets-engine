#!/bin/zsh
# Pixal3D(TencentARC, MIT)를 engines/ 아래에 고정 커밋으로 받는다. 여러 번 실행해도 된다.
# 실행 환경은 TRELLIS 환경(engines/trellis-mac/.venv)을 그대로 쓴다: Pixal3D는 TRELLIS.2 코드베이스라
# 같은 Mac 대체 모듈(Metal flex_gemm·o_voxel 등)이 필요하다. 먼저 scripts/setup_trellis.sh를 실행한다.
# 원본 코드는 고치지 않는다. Mac 우회는 src/local_assets_engine/workers/pixal3d_infer.py가 실행 중에 건다.
set -euo pipefail

ROOT="${0:A:h:h}"
PRESETS="$ROOT/config/presets.json"
read_preset() {
  /usr/bin/python3 -c "import json,sys; m=next(x for x in json.load(open(sys.argv[1]))['meshModels'] if x['id']=='pixal3d'); print(eval(sys.argv[2], {'m': m}))" "$PRESETS" "$1"
}
PIXAL3D_COMMIT="$(read_preset "m['code']['commit']")"
WEIGHTS_REVISION="$(read_preset "m['revision']")"
NAF_COMMIT="$(read_preset "m['naf']['commit']")"
NAF_URL="$(read_preset "m['naf']['weightsUrl']")"
NAF_SHA256="$(read_preset "m['naf']['weightsSha256']")"
MOGE_COMMIT="$(read_preset "m['cameraEstimator']['code']['commit']")"
UTILS3D_COMMIT="$(read_preset "m['cameraEstimator']['utils3d']['commit']")"
MOGE_REPO="$(read_preset "m['cameraEstimator']['repo']")"
MOGE_REVISION="$(read_preset "m['cameraEstimator']['revision']")"

checkout() {
  local url="$1" dir="$2" commit="$3"
  if [[ ! -d "$dir/.git" ]]; then
    git clone "$url" "$dir"
  fi
  if ! git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$dir" fetch --depth 1 origin "$commit"
  fi
  git -C "$dir" checkout -q "$commit"
}

if [[ ! -x "$ROOT/engines/trellis-mac/.venv/bin/python" ]]; then
  print "! TRELLIS 환경이 없습니다. 먼저 scripts/setup_trellis.sh를 실행하세요."
  exit 1
fi

mkdir -p "$ROOT/engines"
checkout https://github.com/TencentARC/Pixal3D.git "$ROOT/engines/pixal3d" "$PIXAL3D_COMMIT"
# NAF(valeoai, Apache-2.0): Pixal3D가 DINOv3 특징을 키우는 업샘플러. torch.hub 원격 로드 대신 고정 사본을 쓴다.
checkout https://github.com/valeoai/NAF.git "$ROOT/engines/naf" "$NAF_COMMIT"
WEIGHTS="$ROOT/engines/naf/weights/naf_release.pth"
mkdir -p "${WEIGHTS:h}"
if [[ ! -f "$WEIGHTS" ]] || [[ "$(shasum -a 256 "$WEIGHTS" | cut -d' ' -f1)" != "$NAF_SHA256" ]]; then
  curl -fL --retry 3 -o "$WEIGHTS.tmp" "$NAF_URL"
  if [[ "$(shasum -a 256 "$WEIGHTS.tmp" | cut -d' ' -f1)" != "$NAF_SHA256" ]]; then
    rm -f "$WEIGHTS.tmp"
    print "! NAF 가중치 sha256이 기록과 다릅니다."
    exit 1
  fi
  mv "$WEIGHTS.tmp" "$WEIGHTS"
fi

# 단일 이미지 가중치만 받는다(약 24GB). 다중 시점(_mv) 가중치 22GB는 쓰지 않는다.
HF_HUB_DISABLE_XET=1 "$ROOT/.venv/bin/hf" download TencentARC/Pixal3D --revision "$WEIGHTS_REVISION" --exclude '*_mv.*'

# 화각 추정(fovDegrees 0): MoGe-1(Microsoft, 코드·가중치 MIT). 패키지는 MoGe-3용 의존성(gradio 등)을 끌고 오므로
# 설치하지 않고 고정 사본을 워커가 실행 중에 sys.path에 넣는다. 가중치는 model.pt 하나(약 1.2GB).
checkout https://github.com/microsoft/MoGe.git "$ROOT/engines/moge" "$MOGE_COMMIT"
checkout https://github.com/EasternJournalist/utils3d-moge.git "$ROOT/engines/utils3d-moge" "$UTILS3D_COMMIT"
HF_HUB_DISABLE_XET=1 "$ROOT/.venv/bin/hf" download "$MOGE_REPO" model.pt --revision "$MOGE_REVISION"

"$ROOT/engines/trellis-mac/.venv/bin/python" - <<'PY'
import importlib.util
for module in ("torch", "transformers", "einops", "o_voxel", "flex_gemm"):
    print("✓" if importlib.util.find_spec(module) else "–", module)
PY
print "Pixal3D 준비 완료. npm run doctor로 확인하세요."
