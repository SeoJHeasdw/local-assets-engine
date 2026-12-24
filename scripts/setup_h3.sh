#!/bin/zsh
# MiniMax H3 영상 모델 실행 환경(diffusers Modular 파이프라인)을 engines/minimax-h3/.venv에 재현 가능하게 만든다.
# 여러 번 실행해도 된다. 가중치(약 144GB)는 받지 않는다. docs/SETUP.md의 명령으로 따로 받는다.
#
# H3는 diffusers 0.43.0의 MiniMaxH3Blocks(t2va·fl2va·ref2va)로 돈다. 저장소의 원래 형식(FL2VA/·Ref2VA/)과
# 그 안의 원격 코드는 쓰지 않는다. Qwen3-VL 문장 인코더는 transformers가 제공한다.
# 엔진과 같은 Python 3.13·torch 2.14라 uv 캐시의 torch를 재사용한다.
set -euo pipefail

ROOT="${0:A:h:h}"
ENV="$ROOT/engines/minimax-h3/.venv"
PYTHON="$ENV/bin/python"

mkdir -p "$ROOT/engines/minimax-h3"
if [[ ! -x "$PYTHON" ]]; then
  uv venv --python 3.13 "$ENV"
fi

VIRTUAL_ENV="$ENV" uv pip install \
  torch==2.14.0 \
  torchvision==0.29.0 \
  diffusers==0.43.0 \
  transformers==5.27.1 \
  accelerate==1.16.0 \
  peft==0.22.0 \
  imageio-ffmpeg==0.6.0

# HyperFlow 8스텝 LoRA의 로더(Apache-2.0, 순수 Python 약 90KB). 의존성은 위에서 고정했으므로 이 패키지만 넣는다.
VIRTUAL_ENV="$ENV" uv pip install --no-deps \
  "hyperflow-h3 @ git+https://github.com/Video-Rebirth/hyperflow@1dd2f342aba5ab51da02b62885939655e8e268da"

"$PYTHON" - <<'PY'
import importlib.metadata as metadata

for package in ("torch", "torchvision", "diffusers", "transformers", "accelerate", "peft", "hyperflow-h3",
                "imageio-ffmpeg"):
    print("✓", package, metadata.version(package))
import imageio_ffmpeg
import torch
from diffusers.modular_pipelines import MiniMaxH3Blocks

print("workflows", MiniMaxH3Blocks().available_workflows)
print("MPS", torch.backends.mps.is_available())
print("ffmpeg", imageio_ffmpeg.get_ffmpeg_version())
PY

print "다음: 가중치가 없으면 docs/SETUP.md의 MiniMax H3 내려받기 명령을 실행하고 npm run doctor로 확인합니다."
