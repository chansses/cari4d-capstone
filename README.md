<div align="center">

# CARI4D 기반 단안 영상 사람-물체 상호작용 4D 복원의<br>재현 및 시간 일관성 개선

**2026-2 캡스톤디자인** · 오찬세 (응용수학과 · 소프트웨어융합학과)

[![Report](https://img.shields.io/badge/📄_최종보고서-PDF-red?style=for-the-badge)](<report/26-2_캡스톤_오찬세(2021105262).pdf>)
[![Paper](https://img.shields.io/badge/arXiv-2512.11988-b31b1b?style=for-the-badge)](https://arxiv.org/abs/2512.11988)
[![Project](https://img.shields.io/badge/CARI4D-Project_Page-76b900?style=for-the-badge)](https://nvlabs.github.io/CARI4D/)

![Dataset](https://img.shields.io/badge/Dataset-BEHAVE-blue)
![GPU](https://img.shields.io/badge/GPU-RTX_3090_×4-76b900)
![Framework](https://img.shields.io/badge/PyTorch-Accelerate-ee4c2c)
![Cluster](https://img.shields.io/badge/Slurm-Singularity-lightgrey)

</div>

---

## 📌 한눈에 보기

> 단안 RGB 영상에서 사람과 물체의 3D 상호작용을 시간에 따라 복원하는 **[CARI4D](https://nvlabs.github.io/CARI4D/)** 를
> **BEHAVE 원본 데이터부터 추론·학습까지 직접 재현**하고, 가림 구간에서 물체 자세가 **떨리거나 뒤집히는 문제**를 줄이는 두 가지 방법을 실험했습니다.

| | 내용 | 결과 |
|:-:|---|---|
| 1️⃣ | **추론 재현**: 공개 데모(마스크·메시 미리 포함) 대신 원본 영상부터 전체 파이프라인 실행 | CD-c **9.24 cm** (논문 9.23) |
| 2️⃣ | **학습 재현**: 공개되지 않은 학습 데이터 생성 절차를 직접 구성 → 56개 시퀀스로 CoCoNet 재학습 | CD-c **9.28 cm** (공개 가중치와 같은 수준) |
| 3️⃣ | **실험 1**: 학습 입력 물체 자세 정제 (Track1 가시 구간 평활화 + Track2 가림 구간 손 부착) | 부드러움 소폭 개선, 스플라인 외삽 버그 발견 |
| 4️⃣ | **실험 2**: 대칭을 고려한 시간·접촉 일관성 손실항 4개 추가 | 물체 가속도 **−9.2%**, 떨림 **−10.0%**, 회전 떨림 **−5.1%** |

---

## 🔧 파이프라인과 실험 구성

<p align="center">
  <img src="assets/fig_pipeline.png" width="95%">
</p>

- **위**: CARI4D 추론 단계 (UniDepth → NLF → Hunyuan3D → FoundationPose → **CoCoNet** → 접촉 기반 최적화)
- **아래**: 같은 56개 학습 시퀀스와 같은 설정(31.25k step)에서 **한 가지 요인만 바꿔** 세 모델을 학습하고, 테스트는 모두 정제하지 않은 원본 FoundationPose 입력으로 비교

---

## 📊 주요 결과 (BEHAVE Date03 테스트, 61개 영상)

| Method | CD-h ↓ | CD-o ↓ | CD-c ↓ | Acc-o ↓ | Jit-o ↓ | Jit-r (°) ↓ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CARI4D 논문 (62개, arXiv v4) | 7.74 | 12.05 | 9.23 | 0.75 | – | – |
| 공개 가중치 (재현) | 7.68 | 12.21 | 9.24 | 1.07 | 1.45 | – |
| 직접 학습 기준선 | 7.76 | 12.23 | 9.28 | 1.074 | 1.477 | 46.82 |
| + 실험 1: Track1+2 데이터 | 7.75 | 12.25 | 9.30 | 1.048 | 1.412 | 45.33 |
| **+ 실험 2: 시간·접촉 손실항** | 8.01 | **12.14** | 9.37 | **0.975** | **1.330** | **44.42** |

<sub>단위는 cm (Jit-r만 °). CD = Chamfer Distance (h: 사람, o: 물체, c: 합침), Acc/Jit = 가속도·떨림 오차.
논문 Acc-o 0.75와의 차이는 평가 정규화 방식 차이로 추정됩니다.</sub>

<table>
<tr>
<td width="55%"><img src="assets/fig_results.png"></td>
<td width="45%"><img src="assets/fig_loss3.png"></td>
</tr>
<tr>
<td align="center"><sub>기준선 대비 변화율: 실험 2는 정확도를 거의 유지하며 부드러움 지표를 모두 개선</sub></td>
<td align="center"><sub>세 모델의 학습 손실 (기본 손실항만, 1000-step 이동 평균)</sub></td>
</tr>
</table>

### 💡 알게 된 점
- **손실항이 데이터 정제보다 효과적**: 같은 아이디어(시간 일관성, 손 따라가기)를 입력 데이터가 아니라 학습 목적 함수에 넣었을 때 개선 폭이 2–4배 컸습니다.
- **대칭 물체는 회전 속도 손실도 대칭을 고려해야 함**: 기준선 모델의 프레임 간 회전 오차(평균 15°)는 대부분 구분되지 않는 대칭 해 사이의 전환이었고, 대칭을 고려하면 3.8°로 줄었습니다.
- **Track 정제의 숨은 버그**: 시퀀스 처음과 끝에 붙은 가림 구간에서 스플라인이 외삽으로 발산해 최대 1.9 km 떨어진 자세가 생겼고, 이것이 학습 손실 급등(30–144배)의 원인이었습니다.

---

## 🗂️ 저장소 구성

```
experiments/                    실험 코드와 결과 요약
├── loss_terms/                   시간·접촉 손실항 (trainer_ext.py), 진단·비교 스크립트
├── track1_track2_reproduction/   Track1(가시 구간 평활화) / Track2(가림 구간 손 부착)
├── track_train_data/             학습 데이터 56개 시퀀스에 Track1+2 적용
├── final_eval61*/                Date03 61개 영상 평가 (기준선, Track12, 손실항, 회전 부드러움)
├── loss_spike_analysis/          Track12 학습 손실 급등 원인 분석
└── midcheck/                     학습 중간·최종 체크포인트 점검
train_prep/                     학습 데이터 생성 파이프라인 (Slurm sbatch, 래퍼 스크립트)
├── pipeline/                     시퀀스별 전처리 자동 실행기
├── train_full/                   기준선 학습 스크립트
└── track12_render/               Track1+2 학습 입력 재생성과 재학습
upstream_changes/               원본 CARI4D 대비 수정 사항(patch)과 추가 파일
report/                         📄 최종보고서 (PDF)
assets/                         README 그림
```

---

## ⚙️ 실행 환경

| 항목 | 내용 |
|---|---|
| 하드웨어 | RTX 3090 × 4 (논문: A100 × 8) |
| 클러스터 | Slurm + Singularity (`cari4d.sif`) |
| 학습 설정 | AdamW lr 1e-4, 유효 배치 16 (GPU당 2 × 4 GPU × 누적 2), 31.25k step, 96프레임 창 |
| 학습 시간 | 모델당 약 4–5일 |
| 데이터 | BEHAVE 학습 56개 시퀀스 × 카메라 4대 = 54,740 클립 (HODome 미사용) |

**사용 방법**
```bash
# 원본 CARI4D 저장소에 수정 사항 적용
git clone https://github.com/NVlabs/CARI4D && cd CARI4D
git apply /path/to/cari4d-capstone/upstream_changes/cari4d_modifications.patch
cp -r /path/to/cari4d-capstone/upstream_changes/added/* .
```

> ⚠️ 원본 CARI4D 코드는 NVIDIA 라이선스를 따르므로 이 저장소에 포함하지 않았습니다. BEHAVE 데이터와 체크포인트도 용량 문제로 포함하지 않았습니다.

---

<details>
<summary><b>🐛 재현 과정에서 발견하고 해결한 문제 (펼치기)</b></summary>

| 문제 | 영향 | 대응 |
|---|---|---|
| 영상 프레임 인덱스가 1장씩 밀림 | 모든 프레임의 입력이 어긋남 | 영상 읽기 코드 수정 |
| 텍스처 없는 물체 메시 생성 | 이후 렌더링 단계 실패 | 기본 텍스처 추가 도구 작성 |
| 공개 물체 템플릿의 원점 불일치 | 20개 중 14개가 0.9–1.4 m 어긋남 | 중심을 맞춘 템플릿 생성 |
| 사람 체형 파라미터 개수 불일치 | 학습 로더와 형식 불일치 | 10개 기준으로 정렬 재실행 |
| 마스크·GT가 영상보다 먼저 끝남 | 물체 자세 추정 중단 | 추정 구간을 GT 구간으로 제한 |
| 학습 입력 파일의 분산 저장 | 학습 속도 26 s/step | 클립 단위 재배치 (첫 읽기 59 s → 10.6 s) |
| 체크포인트 재개 시 메모리 부족 | 학습 작업 반복 종료 | CPU 변환 후 재개, 메모리 조정 |

</details>

<details>
<summary><b>📅 진행 일정 (펼치기)</b></summary>
<br>
<p align="center"><img src="assets/fig_timeline.png" width="90%"></p>
</details>

---

## 📚 참고

- X. Xie et al., *CARI4D: Category Agnostic 4D Reconstruction of Human-Object Interaction*, arXiv:2512.11988
- B. L. Bhatnagar et al., *BEHAVE: Dataset and Method for Tracking Human Object Interactions*, CVPR 2022
