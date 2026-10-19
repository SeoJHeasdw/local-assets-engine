#!/bin/zsh
# 품질본 UV 펼치기용 xatlas를 engines/xatlas 아래에 빌드한다. setup_trellis.sh가 부르며 따로 실행해도 된다.
# 소스는 xatlas-python 0.0.11 휠이 묶은 jpcy/xatlas f700c779(MIT)이고, 차트 병합 수정 패치를 얹는다.
# 같은 컴파일러·옵션의 원래판도 함께 만들어 테스트가 두 빌드의 UV 바이트를 비교한다. 근거는 docs/DECISIONS.md.
set -euo pipefail

ROOT="${0:A:h:h}"
OUT="$ROOT/engines/xatlas"
PATCH="$ROOT/scripts/xatlas-f700c779-merge-fast.patch"
XATLAS_COMMIT="f700c7790aaa030e794b52ba7791a05c085faf0c"
typeset -A SHA256=(
  source/xatlas/xatlas.cpp 0ed0283aad005c94738cb0cc4612dba264379d29dea5b3c9b242f2d4752d5df4
  source/xatlas/xatlas.h e7675335ad8ab1c1cc9060ad153cf6b8ba2ee914282044eb5f02c49590218fbd
  LICENSE 2c16d5b1c2808277fe975b4f70f0fd9afc9b3bcf04e6c676665a82cb2d5579e3
)
FLAGS=(-std=c++17 -O3 -DNDEBUG -fPIC -shared)
# xatlas.h의 함수만 내보낸다. 내부·템플릿의 약한 심볼까지 내보내면 휠과 한 프로세스에 올렸을 때
# dyld가 두 빌드의 심볼을 섞어 Bus error가 났다. 링크 단계에서만 거르므로 컴파일된 코드는 같다.
EXPORTS=(
  __ZN6xatlas6CreateEv
  __ZN6xatlas7DestroyEPNS_5AtlasE
  __ZN6xatlas7AddMeshEPNS_5AtlasERKNS_8MeshDeclEj
  __ZN6xatlas11AddMeshJoinEPNS_5AtlasE
  __ZN6xatlas13ComputeChartsEPNS_5AtlasENS_12ChartOptionsE
  __ZN6xatlas10PackChartsEPNS_5AtlasENS_11PackOptionsE
  __ZN6xatlas13StringForEnumENS_12AddMeshErrorE
)

sha256() { shasum -a 256 "$1" | cut -d ' ' -f 1 }

mkdir -p "$OUT/source"
for file in ${(k)SHA256}; do
  target="$OUT/source/${file:t}"
  [[ -f "$target" && "$(sha256 "$target")" == "${SHA256[$file]}" ]] && continue
  curl -fsSL -o "$target.part" "https://raw.githubusercontent.com/jpcy/xatlas/$XATLAS_COMMIT/$file"
  if [[ "$(sha256 "$target.part")" != "${SHA256[$file]}" ]]; then
    rm -f "$target.part"
    print -u2 "! ${file:t}의 SHA-256이 고정값과 다릅니다."
    exit 1
  fi
  mv "$target.part" "$target"
done

describe() {
  print -r -- "{
  \"commit\": \"$XATLAS_COMMIT\",
  \"patchSha256\": \"$(sha256 "$PATCH")\",
  \"compiler\": \"$1\",
  \"flags\": \"${FLAGS[*]}\",
  \"exports\": \"${EXPORTS[*]}\"
}"
}
compiler="$(clang++ --version | head -n 1)"
REFERENCE="$OUT/libxatlas-f700c779.dylib"
MERGE_FAST="$OUT/libxatlas-f700c779-merge-fast.dylib"
built_with=""
[[ -f "$OUT/build.json" ]] && built_with="$(sed -n 's/^  "compiler": "\(.*\)",$/\1/p' "$OUT/build.json")"
# 소스·패치·옵션이 같으면 그대로 둔다. 컴파일러만 바뀐 경우에도 그렇다. 다시 빌드하면 UV 바이트가
# 달라질 수 있어(휠과 다른 이유) 품질 기본값 변경처럼 같은 입력 비교와 승인을 거친다.
if [[ -f "$REFERENCE" && -f "$MERGE_FAST" && -n "$built_with" && "$(<"$OUT/build.json")" == "$(describe "$built_with")" ]]; then
  print "✓ xatlas 병합 수정 빌드가 최신입니다: ${MERGE_FAST#$ROOT/}"
  if [[ "$built_with" != "$compiler" ]]; then
    print "  빌드한 컴파일러($built_with)가 지금($compiler)과 다르지만 그대로 둡니다."
    print "  새 컴파일러로 바꾸려면 같은 입력으로 비교·승인한 뒤 engines/xatlas를 지우고 다시 실행합니다."
  fi
  exit 0
fi

rm -rf "$OUT/merge-fast" "$OUT/build.json"
mkdir -p "$OUT/merge-fast"
cp "$OUT/source/xatlas.cpp" "$OUT/source/xatlas.h" "$OUT/merge-fast/"
patch -s -p1 -d "$OUT/merge-fast" < "$PATCH"
print -l $EXPORTS > "$OUT/exports.txt"
for source target in "$OUT/source" "$REFERENCE" "$OUT/merge-fast" "$MERGE_FAST"; do
  clang++ $FLAGS -Wl,-exported_symbols_list,"$OUT/exports.txt" "$source/xatlas.cpp" -o "$target.part"
  mv "$target.part" "$target"
done
describe "$compiler" > "$OUT/build.json"
print "✓ xatlas 병합 수정 빌드: ${MERGE_FAST#$ROOT/}"
