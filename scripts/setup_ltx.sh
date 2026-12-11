#!/bin/zsh
# LTX-2.5 영상 모델 실행 환경(Lightricks 공식 LTX-2 코드)을 engines/ltx-2에 재현 가능하게 만든다.
# 여러 번 실행해도 된다. 가중치(약 72GB)는 받지 않는다. docs/SETUP.md의 명령으로 따로 받는다.
#
# 공식 코드는 Apple Silicon에서 Apple의 MPSGraph SDPA(mps-sdpa)를 attention 커널로 쓴다.
# 원본 코드는 고치지 않는다. 엔진과 같은 Python 3.13·torch 2.14라 uv 캐시의 torch를 재사용한다.
# transformers는 5.15부터 Gemma 4 문장 인코더를 만들지 못해(ltx-core pyproject 주석) 5.14.1로 고정한다.
set -euo pipefail

ROOT="${0:A:h:h}"
ENGINE="$ROOT/engines/ltx-2"
ENV="$ENGINE/.venv"
PYTHON="$ENV/bin/python"
LTX2_COMMIT="c3a7efb18256cba2d76cc32f5b47811d7c9ad642"

mkdir -p "$ROOT/engines"
if [[ ! -d "$ENGINE/.git" ]]; then
  git clone https://github.com/Lightricks/LTX-2.git "$ENGINE"
fi
if ! git -C "$ENGINE" cat-file -e "$LTX2_COMMIT^{commit}" 2>/dev/null; then
  git -C "$ENGINE" fetch --depth 1 origin "$LTX2_COMMIT"
fi
git -C "$ENGINE" checkout -q "$LTX2_COMMIT"

if [[ ! -x "$PYTHON" ]]; then
  uv venv --python 3.13 "$ENV"
fi

VIRTUAL_ENV="$ENV" uv pip install \
  torch==2.14.0 \
  torchvision==0.29.0 \
  torchaudio==2.11.1 \
  transformers==5.14.1 \
  mps-sdpa==0.2.0 \
  imageio-ffmpeg==0.6.0 \
  -e "$ENGINE/packages/ltx-core" \
  -e "$ENGINE/packages/ltx-pipelines"

"$PYTHON" - <<'PY'
import importlib.metadata as metadata

for package in ("torch", "torchaudio", "transformers", "mps-sdpa", "ltx-core", "ltx-pipelines", "av"):
    print("✓", package, metadata.version(package))
import torch
import mps_sdpa  # noqa: F401
import ltx_pipelines.dfr_pipeline  # noqa: F401

print("MPS", torch.backends.mps.is_available())
PY
