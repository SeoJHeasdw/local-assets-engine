# 변경 이력

채택·교체·제거를 한 줄씩 적는다. 지금 유효한 결정과 이유는 [DECISIONS](DECISIONS.md), 수치는 [MEASUREMENTS](MEASUREMENTS.md)에 있다.

| 날짜 | 변경 |
| --- | --- |
| 2026-09-16 | 이미지·이미지→3D·설명→3D 엔진과 Electron 앱 시작. 이미지 모델 Z-Image Turbo → FLUX.2 klein 4B 8-bit |
| 2026-09-16 | 프리비즈 레시피, 회색 대역, 앱 배치 편집 |
| 2026-09-17 | 3D를 품질 우선 경로(원본 저장 → 표면 재구성 → UV·PBR 굽기, 100만 면·4096px)로 교체. KDTree 굽기는 `repair-mesh` 복구용으로 남김 |
| 2026-09-17 | 레이어 기반 표면 편집, 버전 이력, 즐겨찾기·태그·컬렉션, 보관 용량 관리 |
| 2026-09-22 | 실사·애니 카테고리, 모델 선택, 완료 시간 예상, 보관함 일괄 정리 |
| 2026-09-23 | 영상 레시피 추가(Wan2.2 TI2V 5B) |
| 2026-10-14 | arkAgent 엔진 계약 연결(`findings`, `errorCode`, `selftest`) |
| 2026-10-16 | `game-asset`·`building-kit` 추가. TRELLIS.2 형상 해상도 기본값 512 → 1024. 출력이 같은 메모리 절감 적용 |
| 2026-10-17 | `terrain-texture`·`scan-mesh`·`tree` 추가 |
| 2026-10-19 | UV 펼치기를 xatlas 병합 수정 빌드로 교체. 영상 기본값을 FastWan 3스텝으로 변경 |
| 2026-10-22 | `market-kit`(Moonlight)·`creature-kit`(maxmax) 추가 |
| 2026-12-11 | 작업 기기를 M4 Max 36GB → M5 Ultra 96GB로 교체. 영상 기본값을 LTX-2.5로 바꾸고 FastWan 제거 |
| 2026-12-12 | 3D 기본값을 Pixal3D 1024 cascade로, 이미지 기본값을 FLUX 3 Image Klein bf16으로 변경. LTX 미리보기·최종 2배 품질 단계 |
| 2026-12-20 | MiniMax H3를 개인 승인 뒤 선택 영상 모델로 연결 |
| 2026-12-24 | HyperFlow 8스텝 선택지 연결. `market-kit` 형상·질감을 새로 만들고 첫 판 제거 |
| 2026-12-25 | `camp-kit` 추가. 크리처 질감·표정, `matchInput` 기본 켬, 먼 거리 단계와 건축 키트 LOD1 |
| 2026-12-26 | Wan2.2, Z-Image Turbo, FLUX.2 klein 8-bit, `repair-mesh`, 진단용 `audit` 옵션 제거. 문서를 현재 결정·측정·이력·남은 일로 분리 |
| 2026-12-27 | 3D 모델은 Pixal3D로 고정하고 출시 전에 한 번만 다시 조사하기로 결정. Direct3D-V3 1.1은 그때 비교하도록 보류 |
