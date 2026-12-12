#!/bin/zsh
# TRELLIS.2 Apple Silicon 엔진(trellis-mac)을 engines/ 아래에 재현 가능하게 설치한다.
# 여러 번 실행해도 된다. Xcode를 설치한 뒤 다시 실행하면 빠졌던 Metal 가속만 새로 빌드한다.
set -euo pipefail

ROOT="${0:A:h:h}"
ENGINE="$ROOT/engines/trellis-mac"
APPLE="$ENGINE/deps/trellis2-apple"
TRELLIS_MAC_COMMIT="d58628f4f5b9c3de8274cb110074154f4b31cef2"
TRELLIS2_APPLE_COMMIT="17347247c91c36c8cdc1896234983e878a457bba"
# trellis-mac의 setup.sh는 아래 저장소를 최신으로 받는다. 이미 받은 폴더는 건너뛰므로 먼저 고정 커밋으로 받는다.
TRELLIS2_COMMIT="75fbf0183001ed9876c8dbb35de6b68552ee08bd"
METAL_DEPS=(
  mtlbvh:011896cadb12349d1f4e906af41ff96aa5b5fcb7
  mtldiffrast:db3186be168a495f43ea095f7311a18a4de0a74c
  mtlmesh:4a46faae8ab6def6f308c499e22a23020cdacd5b
  mtlgemm:c2e5d3fa15152bc4aef65773cab1ded5a1855d38
)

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

mkdir -p "$ROOT/engines"
checkout https://github.com/shivampkumar/trellis-mac.git "$ENGINE" "$TRELLIS_MAC_COMMIT"
mkdir -p "$ENGINE/deps"

# o-voxel의 setup.py는 C++17로 고정돼 있지만 PyTorch 2.14 헤더는 C++20을 요구한다.
# setup.sh는 이미 받아 둔 deps/를 건너뛰므로 먼저 받아 고쳐 둔다.
checkout https://github.com/pedronaugusto/trellis2-apple.git "$APPLE" "$TRELLIS2_APPLE_COMMIT"
sed -i '' 's/-std=c++17/-std=c++20/g' "$APPLE/o-voxel/setup.py"
checkout https://github.com/microsoft/TRELLIS.2.git "$ENGINE/TRELLIS.2" "$TRELLIS2_COMMIT"
for pair in "${METAL_DEPS[@]}"; do
  checkout "https://github.com/pedronaugusto/${pair%%:*}.git" "$ENGINE/deps/${pair%%:*}" "${pair##*:}"
  # o-voxel과 같은 이유(PyTorch 2.14 헤더는 C++20)로 빌드 플래그만 바꾼다.
  sed -i '' 's/-std=c++17/-std=c++20/g' "$ENGINE/deps/${pair%%:*}/setup.py"
done

# Xcode를 설치했지만 xcode-select가 아직 Command Line Tools를 가리키면 Xcode를 직접 쓴다(sudo 불필요).
if ! xcrun metal --version >/dev/null 2>&1 && [[ -d /Applications/Xcode.app ]]; then
  export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi

# o-voxel은 Eigen 헤더가 필요하다.
if ! brew list eigen >/dev/null 2>&1; then
  brew install eigen
fi
export CPLUS_INCLUDE_PATH="$(brew --prefix eigen)/include/eigen3${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-12.0}"

# trellis-mac의 setup.sh는 패키지를 최신으로 받는다. 확인된 버전으로 고정한다(새 transformers에서 DINOv3 이름이 바뀐 적이 있다).
export UV_CONSTRAINT="$ROOT/scripts/trellis-constraints.txt"
(cd "$ENGINE" && bash setup.sh)

PYTHON="$ENGINE/.venv/bin/python"

# 이 엔진은 TRELLIS의 배경 제거 모델을 BiRefNet으로 바꿔 부른다. BiRefNet의 원격
# 코드가 요구하는 패키지는 trellis-mac의 setup.sh가 설치하지 않으므로 여기서 넣는다.
VIRTUAL_ENV="$ENGINE/.venv" uv pip install einops kornia timm
# CPU 표면 재구성과 원본 투영 굽기. Xcode 없이도 같은 품질 경로를 재현한다.
VIRTUAL_ENV="$ENGINE/.venv" uv pip install scikit-image==0.26.0 point-cloud-utils==0.34.0
# 품질본 UV 펼치기: 휠과 같은 xatlas 소스에 차트 병합 수정을 얹은 빌드. 없으면 휠로 펼친다.
"$ROOT/scripts/setup_xatlas.sh"
reinstall() {
  VIRTUAL_ENV="$ENGINE/.venv" uv pip install --reinstall --no-build-isolation "$1"
}

if xcrun metal --version >/dev/null 2>&1; then
  # 폴더 이름과 설치되는 모듈 이름이 다르다: mtlmesh → cumesh, mtlgemm → flex_gemm
  for pair in mtlbvh:mtlbvh mtldiffrast:mtldiffrast mtlmesh:cumesh mtlgemm:flex_gemm; do
    folder="${pair%%:*}"
    module="${pair##*:}"
    if ! "$PYTHON" -c "import $module" >/dev/null 2>&1; then
      print "Metal 가속 다시 빌드: $folder"
      reinstall "$ENGINE/deps/$folder" || print "  $folder 빌드 실패 — 느린 대체 경로를 씁니다."
    fi
  done
else
  print "! Xcode Metal 컴파일러가 없어 Metal 텍스처 가속을 건너뜁니다. (docs/SETUP.md 2단계)"
fi

if ! "$PYTHON" -c "import o_voxel" >/dev/null 2>&1; then
  print "o_voxel 다시 빌드"
  reinstall "$APPLE/o-voxel"
fi

"$PYTHON" - <<'PY'
import importlib.util

for module in ("torch", "o_voxel", "mtldiffrast", "mtlbvh", "cumesh", "flex_gemm"):
    print("✓" if importlib.util.find_spec(module) else "–", module)
import torch

print("MPS", torch.backends.mps.is_available())
PY
