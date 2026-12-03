# CARI4D 기반 단안 영상 사람-물체 상호작용 4D 복원의 재현 및 시간 일관성 개선

2026-2 캡스톤디자인 프로젝트 (오찬세, 응용수학과)

[CARI4D](https://nvlabs.github.io/CARI4D/) (arXiv:2512.11988)의 추론·학습 파이프라인을 BEHAVE 원본 데이터에서 처음부터 재현하고,
물체 자세의 떨림과 뒤집힘을 줄이기 위한 두 가지 방법(학습 입력 자세 정제, 시간·접촉 손실항)을 실험한 코드와 문서를 모은 저장소입니다.

원본 CARI4D 코드는 NVIDIA 라이선스를 따르므로 이 저장소에 포함하지 않았습니다.
원본 저장소에서 수정한 부분은 `upstream_changes/cari4d_modifications.patch`, 새로 추가한 파일은 `upstream_changes/added/`에 있습니다.

## 주요 결과 (BEHAVE Date03, 61개 영상)

| Method | CD-h ↓ | CD-o ↓ | CD-c ↓ | Acc-o ↓ | Jit-o ↓ | Jit-r (°) ↓ |
|---|---|---|---|---|---|---|
| CARI4D 논문 (62개) | 7.74 | 12.05 | 9.23 | 0.75 | - | - |
| 공개 가중치 (재현) | 7.68 | 12.21 | 9.24 | 1.07 | 1.45 | - |
| 직접 학습 기준선 | 7.76 | 12.23 | 9.28 | 1.074 | 1.477 | 46.82 |
| + Track1+2 데이터 | 7.75 | 12.25 | 9.30 | 1.048 | 1.412 | 45.33 |
| + 시간·접촉 손실항 | 8.01 | 12.14 | 9.37 | 0.975 | 1.330 | 44.42 |

단위는 cm (Jit-r만 °). 자세한 내용은 `docs/report/`의 최종보고서를 참고하세요.

## 구성

```
experiments/        실험 코드와 결과 요약
  loss_terms/         시간·접촉 손실항 (trainer_ext.py), 진단·비교 스크립트
  track1_track2_reproduction/  Track1(가시 구간 평활화) / Track2(가림 구간 손 부착)
  track_train_data/   학습 데이터 56개 시퀀스에 Track1+2 적용
  final_eval61*/      Date03 61개 영상 평가 (기준선, Track12, 손실항, 회전 부드러움)
  loss_spike_analysis/  Track12 학습 손실 급등 원인 분석
  midcheck/           학습 중간·최종 체크포인트 점검
train_prep/         학습 데이터 생성 파이프라인 (Slurm sbatch, 래퍼 스크립트)
  pipeline/           시퀀스별 전처리 자동 실행기
  train_full/         기준선 학습 스크립트
  track12_render/     Track1+2 학습 입력 재생성과 재학습
upstream_changes/   원본 CARI4D 저장소 대비 수정 사항(patch)과 추가 파일
docs/               최종보고서, 그림, 진행 기록
```

## 실행 환경

- aurora GPU 클러스터, RTX 3090 × 4, Slurm + Singularity (`cari4d.sif`)
- 원본 CARI4D 저장소에 `git apply upstream_changes/cari4d_modifications.patch` 후 `upstream_changes/added/`를 복사해서 사용
- 데이터(BEHAVE)와 체크포인트는 용량 문제로 포함하지 않음
