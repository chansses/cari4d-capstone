# CARI4D CoCoNet 학습 재현 정리

작성일: 2026-09-29 · 서버: KHU aurora (RTX 3090, 최대 4장 / job 최대 6일)

## 1. 목적

- 나중에 손 접촉을 정밀하게 다루려면 CoCoNet을 고치거나 다시 학습해야 할 수 있다. 그 준비로 학습 파이프라인을 우리 환경에서 끝까지 돌려 본다.
- 확인하려는 것: 직접 학습한 체크포인트로 Date03 테스트를 돌렸을 때, 공개 체크포인트(`step031397.pth`)와 비슷한 결과가 나오는지.

## 2. 현재까지 결과: 추론(테스트) 재현 완료

공개 체크포인트로 Date03 테스트 62개 시퀀스 중 61개를 돌렸다. `Date03_Sub04_tablesmall_lean`은 원본 데이터가 손상돼 제외했다.

| | CD-h (cm) | CD-o (cm) | CD-c (cm) |
|---|---|---|---|
| 논문 Table 1 (CARI4D) | 7.74 | 12.05 | 9.23 |
| 우리 재현 (61개 시퀀스, 90,336 프레임) | 7.68 | 12.21 | 9.24 |

- 결과 파일: `results/final_62seqs/selected-views-62seqs+eval_flat_62-align2gt+20260929-104459.json`
- 기타 지표(같은 파일): rot 32.69°, trans 0.1048 m, v2v 0.0838 m, MPJPE 0.0477 m, contact acc 0.942
- 논문의 Acc-h / Acc-o와는 단위가 같은지 아직 확인하지 못해서 비교에서 뺐다.

## 3. 논문의 학습 조건

출처: arXiv 2512.11988, 부록 6.1 "CoCoNet Details"의 Training details 문단과 본문 4절 Experiment Setup (원문 확인함).

| 항목 | 논문 |
|---|---|
| 학습 데이터 | BEHAVE + HODome. InterCap은 학습에 쓰지 않고 zero-shot 테스트에만 사용 |
| 데이터 양 | 논문에 없음 (시퀀스 수, 프레임 수, 카메라 수 모두 명시 안 됨) |
| 전처리 (3.3절) | UniDepth, NLF, FoundationPose 예측을 GT depth에 맞춘 뒤, 그 포즈로 RGB, depth, 사람과 물체 mask를 렌더링 |
| 옵티마이저 | AdamW, learning rate 1e-4 |
| 학습량 | 38k step, effective batch 16 |
| 시간 윈도우 | t = 96 프레임 |
| 장비와 시간 | A100 80GB 8장, 약 38시간 |
| 테스트 | BEHAVE 테스트 셋 중 첫 몇 프레임에 물체가 잘 보이는 62개 영상 |

- 원문 인용: "We use AdamW optimizer with a learning rate of 1e-4 and an effective batch size of 16 for 38k steps. The training process takes about 38 hours on 8×A100@80GB GPUs."
- 공개 체크포인트 이름이 `step031397`이라 실제로는 약 31.4k step에서 저장한 것으로 보인다.

## 4. 코드상의 학습 설정 (`learning/configs/cari4d-release.yml`)

### 4.1 모델 (HORefine = CoCoNet)

| 항목 | 값 |
|---|---|
| 입력 크기 | 224×224 crop (`input_resize`, `crop_ratio` 1.2) |
| 입력 채널 | `c_in` 6 (xyz map 3채널 + mask) |
| mask 인코더 | DINOv2 ViT-S/14 (`mask_dino_type: dinov2_vits14`), mask 종류 `hum-obj-fullobj` |
| 시공간 attention | `embed_dim_spatial_temporal` 512, `num_attn_layers` 2, `mixed_spatial_temporal` true, dropout 0.05 |
| 회전 표현 | 6D (`rot_rep: 6d`) |
| 예측 head | MLP 512 → 256 → 128 |
| 출력 | 물체 회전과 이동(절대값과 delta 둘 다, `loss_type: l1-absrot-delta-hum`), SMPL 포즈·shape·이동 보정, 손 접촉 2개 값(`cont_out_dim: 2`, 왼손·오른손) |

### 4.2 학습 하이퍼파라미터

| 항목 | 값 | 비고 |
|---|---|---|
| lr | 1e-4 | 논문과 같음 |
| optimizer | `adam` (config) | 논문은 AdamW. `weight_decay` 0이라 사실상 같음 (코드 확인 필요) |
| scheduler | linear, warmup 200 step, `num_training_steps` 250,000 | 주석: GPU 1장 기준, GPU 수만큼 늘어남 |
| batch_size | GPU당 2 | gradient accumulation 없음 → effective batch = 2 × GPU 수 |
| clip_len | 96 (코드 기본값) | 논문 t = 96과 같음 |
| window | 6 | 학습 클립 시작점 간격 (프레임) |
| 카메라 | 학습 시 4대 모두 사용 (`video_data.py:67`) | 테스트는 선택된 카메라 1대 |
| 체크포인트 저장 | 200 step마다 | `experiments/{exp_name}/stepXXXXXX.pth` (파일당 약 1.1GB) |
| validation | 250 step마다, 최대 10 batch | |

### 4.3 loss 가중치

| loss | 가중치 |
|---|---|
| 물체 회전 `w_rot` / 절대 회전 `w_abs_rot` / 절대 이동 `w_abs_trans` | 0.8 / 0.25 / 1 |
| 사람 관절 `w_hum_j` / 이동 `w_hum_t` / 회전 `w_hum_rot` / shape `w_hum_b` | 2.0 / 1 / 1 / 0.1 |
| 접촉 `w_contact` | 0.1 |
| 대칭 물체 처리 | `symm_loss: true` (`behave-symmetries.pkl` 사용) |

### 4.4 데이터 증강 (`video_data.py`)

RGB Gaussian noise, 밝기·대비 변화, blur, JPEG 압축, depth noise, depth 결측(무작위, ROI, 타원) 등.

## 5. 학습 입력 데이터 (시퀀스마다 필요)

`docs/train.md` 기준. 학습 코드가 읽는 경로는 명령줄 인자(`render_root`, `packed_root`, `nlf_root`, `fp_root`)로 지정한다.

| 파일 | 내용 | 만드는 방법 |
|---|---|---|
| `render/{seq}_render.h5` | 카메라 4대 × 프레임별로: 흔들어 놓은(perturbed) 물체 포즈에서 렌더링한 RGB·depth·mask, 실제 관측 crop(RGB+mask, xyz map), `K_roi`, 카메라 extrinsic, 정규화 값 | `prep/render_fp_nlf.py` (예제 시퀀스 하나에 16.6GB) |
| `packed/{seq}_GT-packed.pkl` | GT 물체 포즈, SMPL-H 포즈·이동·shape, 관절, 프레임 목록, 카메라별 가림 비율, 손-물체 거리(`dists_h2o`) | MPI 공개 packed 파일 + `prep/render_dmap_human.py`로 `dists_h2o` 추가 |
| `nlf/{seq}_params.pkl` | 카메라 4대의 NLF SMPL 예측 | `prep/run_nlf_sepK.py` |
| `fp/{seq}_all.pkl` | 카메라별 FoundationPose 물체 포즈 | `prep/fp_filter_2dir.py` |

시퀀스당 전처리 순서 (카메라 4대 모두):
1. UniDepth로 depth 추정
2. `prep/align_monodmap.py`로 UniDepth depth를 BEHAVE 실제 depth에 scale과 shift로 맞춤 → `depth-reg.mp4`
3. NLF (사람)
4. FoundationPose (물체)
5. `prep/render_fp_nlf.py`로 render h5 생성

공통 파일:
- `splits/exclude-views.json`: 학습에서 뺄 시퀀스와 카메라 조합
- `splits/behave-30fps-exclude.json`: 학습에서 뺄 프레임
- `assets/behave-symmetries.pkl`: 물체 대칭 정보
- 물체 템플릿: `data/behave_gt_objects/objects/`

참고: `behave_data/const.py`의 `EXCLUDE_OBJECTS`가 6종(boxtiny, boxsmall, basketball, keyboard, toolbox, yogaball)을 제외 목록으로 둔다. 이 목록이 학습 데이터에 어떻게 쓰이는지는 확인 필요.

## 6. 우리 환경의 데이터 준비 현황

- **공식 BEHAVE split** (`split.json`): 학습 231개 시퀀스 (Date01 35, Date02 34, Date04 22, Date05 39, Date06 34, Date07 67), 테스트 Date03 90개
- **HODome:** 없음 → 공개 체크포인트와 완전히 같은 조건은 불가능
- **다운로드 위치:** `data/behave_train_fresh/download/` (MPI BEHAVE 서버 + HuggingFace)
  - 완료: split, 제외 프레임 목록, packed GT (part1, part2), `objects.zip`, 날짜별 time, `train-demo.zip`
  - 진행 중: 날짜별 color 영상, masks, depth (depth만 350GB 이상, 전체 약 400GB)
- **예제 데이터:** `data/train/`에 풀었음 (Date03_Sub03_chairblack_lift 한 시퀀스)

## 7. 우리 환경에 맞춘 코드 수정 (2026-09-29)

| 파일 | 수정 내용 | 이유 |
|---|---|---|
| `learning/datasets/video_data.py:234` | 템플릿 경로 `/home/xianghuix/datasets/behave` → `BEHAVE_ROOT` | 저자 서버 경로가 하드코딩돼 있었음 |
| `behave_data/utils.py` `load_templates_all` | InterCap, HODome, IMHD 템플릿 파일이 없으면 경고만 하고 건너뜀 | 학습에 쓰지 않는 데이터인데 없으면 멈췄음. 파일이 있으면 동작은 전과 같음 |
| `learning/datasets/video_data.py:273` | `splits/procigen-video-genders.pkl`이 없으면 빈 dict로 대체 | ProciGen 합성 시퀀스(`Subxx`) 성별 조회에만 쓰이는데, 저장소에 없는 파일이라 BEHAVE 학습도 시작 단계에서 멈췄음 (job 108554) |
| `splits/exclude-views.json`, `splits/behave-30fps-exclude.json`, `assets/behave-symmetries.pkl` | `data/train/`의 파일로 심볼릭 링크 | 코드가 이 위치에서 읽음 |

## 7-1. 예제 데이터 학습 측정 결과 (GPU 1장, RTX 3090 24GB)

| job | 설정 | 결과 |
|---|---|---|
| 108554 | batch 2 | 데이터셋 생성 중 `splits/procigen-video-genders.pkl` 없음 → 코드 수정 |
| 108572 | batch 2 | 첫 step forward(DINOv2 xyz+mask 인코더)에서 GPU 메모리 부족 |
| 108573 | batch 1 | step 0 통과, step 1에서 GPU 메모리 부족 (24GB 거의 다 사용) |
| 108575 | batch 1 + `grad_ckpt=true` | 정상 학습. **GPU 메모리 13.4GB**, **step당 약 2.4–2.9초** (200 step에서 체크포인트 저장 약 36초 포함 시 2.9초) |

- gradient checkpointing(`grad_ckpt`) 추가: `learning/training/training_config.py`에 옵션(기본 false), `learning/models/refine_tempnet.py`의 학습되는 xyz+mask DINOv2 인코더와 시공간 attention 블록에 적용. 중간값을 저장하지 않고 backward 때 다시 계산하므로 gradient는 원래와 같다 (두 곳 모두 BatchNorm 없음, dropout 난수 상태 보존).
- 로그의 loss 0.0000: 예제 시퀀스는 카메라 k3의 1416 프레임 전체가 `behave-30fps-exclude.json`에 있어서, k3 클립은 `frame_mask`가 모두 0 → loss 0. 버그 아님.
- GPU 사용률이 가끔 8%까지 떨어짐 → 데이터 로딩(16.6GB h5를 Ceph에서 읽음, `num_workers` 3)이 병목일 수 있음.
- 체크포인트 크기 약 1.1GB, 200 step마다 저장.

## 7-2. 예제 체크포인트로 추론 확인 (job 108588)

목적: 직접 학습한 체크포인트가 추론(Step 5 CoCoNet → Step 6 opt_refineout)과 평가까지 이어지는지 확인. 성능 비교용이 아니다. `train-demo.zip`에는 시퀀스가 하나(chairblack_lift, Date03 테스트 시퀀스)뿐이고, 200 step만 학습했다.

- 스크립트: `scripts/infer_demo_ckpt_sbatch.sh <seq> <kid> <exp_name> <ckpt_file> <tag>`. 기존 `demo_date03_postprocess.sh`의 Step 5/6과 같은 옵션에 `exp_name`, `ckpt_file`만 바꿈
- 결과: Step 5, Step 6, 평가 모두 오류 없이 완료 → 학습 → 추론 → 평가 연결 확인

| Date03_Sub03_chairblack_lift | CD-h (cm) | CD-o (cm) | CD-c (cm) | 물체 trans (cm) | MPJPE (cm) |
|---|---|---|---|---|---|
| 예제 체크포인트 (200 step, 시퀀스 1개) | 15.36 | 23.45 | 17.85 | 22.56 | 13.45 |
| 공개 체크포인트 (step031397) | 6.20 | 11.70 | 8.62 | 7.90 | 3.94 |

- 물체 회전 오차만 예제 체크포인트가 더 작다(6.4° vs 15.1°). 평가하는 시퀀스로 학습했기 때문일 가능성이 있다. 의미 있는 비교는 아니다.

## 7-3. gradient accumulation 추가와 GPU 4장 테스트 (job 108624)

- `training_config.py`에 `grad_accum_steps` 추가 (기본 1 = 기존과 동일). `trainer.py`에서 `Accelerator(gradient_accumulation_steps=...)` + `accelerator.accumulate(model)` 사용. `train_state.step`, 검증, 체크포인트 저장, lr 종료 조건은 optimizer step 기준으로만 센다.
- **learning rate 스케줄:** config는 warmup 200 → 250,000 step에 걸쳐 선형 감소. `accelerate`는 optimizer step마다 scheduler를 GPU 수만큼 진행시킨다. 저자(GPU 8장)는 250,000 ÷ 8 ≈ 31,250 optimizer step에서 lr이 0이 되고, `trainer.py`의 "lr < 1e-7이면 종료" 조건으로 멈춘다. **공개 체크포인트가 step031397인 이유로 보인다** (논문의 38k와 차이).
- **GPU 4장에서 같은 lr 곡선:** `lr_scheduler.kwargs.num_training_steps=125000`, `lr_scheduler.kwargs.num_warmup_steps=100` (= 저자 값 × 4/8)
- **테스트 설정:** GPU 4장 × batch 1 × `grad_accum_steps=4` = effective batch 16, `grad_ckpt=true`, 20분
- **결과:** 분산 학습 + gradient checkpointing + accumulation 정상 동작. GPU당 메모리 14.7GB, 사용률 대부분 75–100%. GPU당 micro-batch 약 2.5초 → optimizer step 1번 약 10초. 종료 SIGTERM은 설정한 20분 timeout 때문.
- 이 테스트 중 발견해 고친 것: 진행 출력이 누적 중에는 건너뛰어지던 문제 (학습에는 영향 없음, 로그만)

## 7-4. 학습 시퀀스 선정 (`splits/behave-train-subset56.json`)

- 공식 학습 split 231개 중, Date03 테스트에 나오는 물체 14종(backpack, boxlarge, boxlong, boxmedium, chairblack, chairwood, monitor, plasticcontainer, stool, suitcase, tablesmall, tablesquare, trashbin, yogamat)에 대해 물체당 4개, 총 56개
- 물체마다 날짜 우선순위를 돌려서 6개 날짜와 6명의 피험자가 고르게 들어가게 함: 날짜별 8–10개, 피험자별 8–10개
- `exclude-views.json`에서 제외된 카메라가 없는 시퀀스를 우선함
- 학습 split에는 테스트 물체의 시퀀스가 177개 있다 (전체 231개 중)

## 8. 진행 계획

1. **예제 데이터로 학습 확인과 step 시간 측정** (진행 중, job 108554)
   - `scripts/train_demo_sbatch.sh`: GPU 1장으로 batch 2를 25분, batch 4를 12분 돌림
   - batch 4가 3090에 들어가면 GPU 4장 × batch 4로 논문의 effective batch 16을 맞출 수 있음
2. **일부 시퀀스로 학습**
   - 학습 split에서 날짜별로, 모든 물체 종류가 들어가게 40–60개를 고름
   - 논문 방식대로 전처리하고, 논문 설정(38k step, effective batch 16)으로 학습
3. **비교:** 학습한 체크포인트로 Date03 61개 시퀀스를 평가하고 2장 표의 CD와 비교
   - HODome이 없고 데이터도 줄였으니 완전히 같은 수치는 기대하기 어려움
   - 비슷하면 학습 재현 성공으로 봄
   - 차이가 크면 시퀀스를 늘려서 데이터 양 때문인지 확인

## 9. 예상 소요 시간 (추정, step 시간 측정 후 갱신)

| 단계 | 예상 |
|---|---|
| 다운로드 | 약 1일 |
| 전처리 | 일부 시퀀스면 1주 안팎, 231개 전체면 몇 주 |
| 학습 | **GPU 4장 측정값 기준:** optimizer step 약 10초. 저자 스케줄대로 lr이 0이 되는 약 31,250 step까지 약 3.6일, 논문의 38k step까지는 약 4.4일 (검증·체크포인트 저장 시간 별도). 이전 추정(GPU 1장 측정값에서 계산): 약 5일: GPU 4장 × batch 1 × gradient accumulation 4 = effective 16. optimizer step 1번 = GPU당 micro-step 4번 × 약 2.6초 → 38,000 × 4 × 2.6초 ≈ 110시간 + 검증과 체크포인트 저장. GPU 간 통신과 데이터 로딩 병목에 따라 더 늘 수 있음. 6일 제한에 가까워 이어서 학습할 준비 필요 |

학습 시간은 데이터 양이 아니라 step 수로 정해진다. 시퀀스를 줄여도 학습 시간은 줄지 않고 전처리 시간만 준다.

## 10. 학습 시간 근거 (로그 기반, 2026-09-30)

9장의 학습 시간을 로그 원본에서 다시 계산했다. 로그 각 줄 앞의 숫자가 unix 시각(초)이라 줄 간격으로 step 시간을 구했다.

### 10.1 측정 자료

| job | 구성 | 로그 |
|---|---|---|
| 108575 | RTX 3090 1장, batch 1, `grad_ckpt`, accumulation 없음 (optimizer step = micro-batch) | `/ceph_data/chanse0727/slurm_logs/cari4d_train_demo_108575.out`, `train_demo_gpu_108575.csv` |
| 108624 | RTX 3090 4장, GPU당 batch 1, accumulation 4 (effective batch 16), `grad_ckpt` | `cari4d_train_demo_108624.out`, `train_demo_gpu_108624.csv` |

데이터는 `train-demo.zip`의 예제 시퀀스 1개 (render h5 16.6GB, 당시 Ceph에서 읽음).

### 10.2 GPU 1장 (108575)

| 구간 | 시각 차이 | step 수 | step당 |
|---|---|---|---|
| step 0 → 100 (초반) | 350초 | 100 | 3.50초 |
| step 100 → 180 (안정) | 190초 | 80 | 2.38초 |
| step 260 → 380 (안정) | 282초 | 120 | 2.35초 |
| step 0 → 220 (초반 포함, 저장 시간 제외) | 601초 | 220 | 2.73초 |

- 체크포인트 저장 (`ckpt_interval: 200`): step 180→200이 85초 (평소 47초) → 저장 1번 약 38초, 파일 약 1.1GB
- 검증 + 시각화 (`val_step_interval: 250`, `vis_every_n_steps: 250`): step 240→260이 87초 (평소 47초) → 1번 약 40초
- 처음 약 100 step은 느리다 (데이터 캐시, CUDA 초기화)
- GPU 사용률: 평균 70%, 50% 미만 기록 11/38

### 10.3 GPU 4장 (108624)

- 학습 시작 → 첫 step 완료: 84초 (모델 로드, 분산 초기화)
- micro-batch 0 → 220 (= optimizer step 0 → 55): 605초 → micro-batch당 2.75초, optimizer step당 11.0초
- 같은 초반 구간에서 GPU 1장은 step당 2.73초 → GPU 4장의 micro-batch 속도는 1장과 거의 같다 (분산 통신 부담이 작음)
- 안정 구간은 1장처럼 micro-batch 약 2.36–2.4초로 보고 optimizer step 약 9.5초로 추정 (20분 제한과 진행 출력 버그 때문에 4장의 안정 구간은 직접 측정하지 못함)
- GPU 메모리: GPU당 14.7GB / 24GB, 사용률 평균 81% (50% 미만 기록 24/132)

→ optimizer step 시간: 9.5초 (안정 구간 추정) ~ 11.0초 (초반 포함 실측)

### 10.4 학습 step 수 (코드 근거)

- `learning/configs/cari4d-release.yml`: `lr: 1e-4`, `lr_scheduler`는 warmup 200 → `num_training_steps: 250000` 선형 감소 (주석: single GPU 기준, GPU 수로 나뉨)
- accelerate는 optimizer step 1번에 scheduler를 GPU 수만큼 진행 → GPU 8장이면 250,000 ÷ 8 = 31,250 optimizer step에 lr = 0
- `learning/training/trainer.py`의 `if lr < 1e-7` 종료 조건 → 약 31,250 step에서 멈춤. 공개 체크포인트 `step031397`과 거의 맞음 (약 150 step 차이의 원인은 미확인)
- 논문 38k step과 다름. GPU 4장에서 같은 lr 곡선은 `num_training_steps=125000`, `num_warmup_steps=100` (그대로 두면 62,500 step까지 가서 2배 걸림)
- `num_epochs: 5000`은 사실상 무한 → 학습 길이는 lr 스케줄로 정해진다

### 10.5 전체 학습 시간 추정 (GPU 4장)

부가 시간: 저장 200 step마다 약 38초 + 검증 250 step마다 약 40초 → 1,000 step당 약 350초 (약 3.5%)

| 목표 | step 9.5초 | step 11.0초 |
|---|---|---|
| 31,250 step (코드 스케줄) | 82.5h + 부가 3.0h ≈ 3.6일 | 95.5h + 3.0h ≈ 4.1일 |
| 38,000 step (논문) | 100.3h + 3.7h ≈ 4.3일 | 116.1h + 3.7h ≈ 5.0일 |

- Slurm 한도 6일(144h) 안이지만 38k를 11초로 잡으면 여유가 하루 → 이어서 학습(resume) 준비 권장
- 논문 대비: 8×A100 38시간에 38k step → step당 약 3.6초. 우리는 약 2.6–3배 느림 (GPU 수 절반, 3090 < A100, gradient checkpointing 재계산)

### 10.6 추정이 틀릴 수 있는 요인

- 측정은 시퀀스 1개. 56개면 데이터 읽기 패턴이 달라진다
- 측정 당시 h5를 Ceph에서 읽었다 (1GB 캐시 없는 읽기 14MB/s). 지금 데이터는 /data (588MB/s)에 있어 빨라질 수 있다. GPU 사용률 70–81%라 로딩 대기가 일부 있었다
- GPU 4장 안정 구간 9.5초는 1장 결과로 추정한 값
- 검증 시간은 검증 세트 크기에 비례한다
- 공용 클러스터라 같은 노드의 다른 job 영향

### 10.7 체크포인트 용량

- 1개 약 1.1GB, 200 step마다 저장 → 모두 남기면 31,250 step에 약 156개, 약 170GB
- 오래된 체크포인트를 지우는 규칙을 정하거나 저장 위치를 /data로 둔다

## 11. 학습 데이터 전처리: 시퀀스 1개 (`Date01_Sub01_backpack_back`, 2026-10-01 ~ 10-05)

목적: 학습용 전처리를 시퀀스 하나로 끝까지 돌려서 단계별 시간과 문제를 확인. 1,408프레임 × 카메라 4대. sbatch와 보조 스크립트는 `/ceph_data/chanse0727/slurm_logs/train_prep/` (저장소 밖). 데이터는 `data/behave_train_fresh/` (`/data` NFS로 링크).

### 11.1 단계별 결과와 시간

| 단계 | job | 시간 | 결과 |
|---|---|---|---|
| 압축 해제 + mask 묶기 | 109130 등 | 약 8.5분 (CPU) | `masks_h5/{seq}_masks_k{0-3}.h5` |
| UniDepth | 109154 | 50분 | |
| UniDepth → GT depth 맞춤 (`align_monodmap.py`) | 109259 | 21.5분 | `unidepth-aligned/{seq}.{k}.depth-reg.mp4` |
| NLF (`run_nlf_sepK.py`) | 109290 | 8분 | 1,408프레임 전부, 카메라별 사람 거리 1.4–3.2m |
| NLF → depth 맞춤 (`align_nlf2unidepth.py`) | 109291 | 8.5분 | `nlf-smplh-gender-sepK-2unidepth-aligned/` |
| 템플릿 중심 정렬 (모든 시퀀스 공통, 1회) | 109971 | 39초 (CPU) | `behave_gt_objects/objects_centered/` (11.3 참고) |
| `dists_h2o` (`render_dmap_human.py`) | 109972 | 4분 | `(1, 1408, 52)`, 관절이 물체 2cm 안에 있는 프레임 148/1408 |
| FoundationPose (`fp_filter_2dir.py`, 카메라별 job) | 109973_0–3 | 카메라당 약 1시간 56분–1시간 59분 | 카메라당 1,408프레임, Traceback 0 |
| FP 4대 병합 (`merge_fp.py`) | 109974 | 5초 (CPU) | `fp/{seq}_all.pkl`, `fp_poses` (1408, 4, 4, 4) |
| FP 정확도 확인 (`check_fp_vs_gt.py`) | 110043 | 1분 (CPU) | 11.4 참고 |
| render h5 (`render_fp_nlf.py`) | 110044 | 40분 (GPU 메모리 최대 7.3GB, 사용률 거의 0%: 한 장씩 렌더링해서 영상 읽기·CPU가 병목) | `render/{seq}_render.h5` 16.9GB, 키 11,265개 = perturb 5,632 + input 5,632 + w2c 1 (카메라마다 1,408개씩), Traceback 0, 템플릿 중심 ≈ 0 (정렬된 템플릿 사용 확인). 확인 영상 `render/{seq}_render.mp4` (예시 20장) |

- FP는 카메라 4대를 한 GPU에서 동시에 돌리면 3090 24GB에서 메모리가 부족했다 (job 109313). 카메라별 job으로 나눠 돌림 (`fp_cam.sbatch --array=0-3%2`, GPU 2장씩).
- FP가 시퀀스당 GPU 약 8시간으로 가장 오래 걸린다. 56개면 약 450 GPU시간.

### 11.2 저자 서버 경로 (코드 수정 없이 singularity bind로 해결)

| 코드에 박힌 경로 | 연결한 폴더 | 쓰는 곳 |
|---|---|---|
| `/home/xianghuix/datasets/behave/objects` | `behave_gt_objects/objects_centered` | FP 템플릿, `render_dmap_human.py`, render h5 템플릿 |
| `/home/xianghuix/datasets/behave/calibs` | `behave_date02_fresh/calibs` | render h5 (`-d` 기본값) |
| `/home/xianghuix/datasets/behave/masks-h5-my` | `behave_train_fresh/masks_h5` | render h5 (`prerender_behave.py:124`) |
| `-o/--outpath` 기본값 `/home/xianghuix/datasets/behave/fp` | `-o data/behave_train_fresh/fp` 인자로 지정 | `behave_video.py:106`이 시작할 때 이 폴더를 만들려다 read-only 오류 |

### 11.3 발견한 문서·코드 불일치

1. **BEHAVE 물체 템플릿이 원점에 정렬돼 있지 않다.**
   - `fp_behave.py:165`는 "이미 원점에 정렬됨"을 가정하고 템플릿을 그대로 읽는다. 하지만 공개 `objects.zip`의 템플릿은 20개 중 14개가 원점에서 0.9–1.4m 떨어져 있다. 나머지 6개(boxlarge, keyboard, monitor, plasticcontainer, stool, suitcase)는 3cm 이하.
   - GT `obj_angles`/`obj_trans`는 정렬된 템플릿 기준이다. 그래서 정렬 안 된 템플릿을 쓰면 `dists_h2o`가 틀리고(관절-물체 최소거리 11cm, 접촉 프레임 0개), FP 자세도 원점이 어긋난다(GT 대비 이동 오차 118cm = 중심 거리).
   - `render_fp_nlf.py:68`도 렌더링 메시에서 중심을 빼므로(`verts - center`) FP 자세가 정렬된 템플릿 기준이어야 한다.
   - 해결: `slurm_logs/train_prep/center_behave_templates.py`로 정렬된 복사본을 만듦. 원본은 그대로 둠. 중심은 BEHAVE 규칙대로 단순화 템플릿(`behave_data/utils.py`의 `_mesh_template`, 예: `chairblack_f2500.ply`)의 정점 평균으로 구함. `.obj`는 정점 줄의 xyz만 바꾸고 나머지 줄은 한 글자도 바꾸지 않음.
2. **공식 packed 파일에 `extrinsics`/`intrinsics`가 없다.**
   - `docs/train.md:144`의 zip에서 받은 packed로 문서의 명령을 실행하면 `render_dmap_human.py:110`에서 `KeyError: 'extrinsics'`가 난다.
   - 저자의 다른 코드(`fp_filter_2dir.py:632`)는 BEHAVE일 때 calibs를 읽는다. 이 방식을 따라 래퍼(`slurm_logs/train_prep/render_dmap_human_behave.py`)를 만듦: 메모리에서만 calibs의 w2c를 넣고, 저장할 때는 그 키를 빼서 파일에는 `dists_h2o`만 추가됨.
   - `dists_h2o`는 강체 변환 하나를 적용한 뒤의 최근접 거리라서, 어떤 w2c를 쓰든 값은 같다. `intrinsics`는 BEHAVE에서 쓰지 않는 렌더링 부분에만 쓰인다.
3. **`dists_h2o`는 거리의 제곱(m²)이다.**
   - pytorch3d `knn_points`가 제곱 거리를 돌려준다. 학습(`trainer.py:503`)과 `opt_refineout.py:280`은 저장값을 그대로 쓴다.
   - `contact_mask_thres = 0.015`는 실제 거리로 약 12.2cm(√0.015)다. 이름은 1.5cm처럼 보이지만 기준이 훨씬 넓다. 재현에서는 바꾸지 않음. 손 접촉 정밀화 작업 때 참고.
5. **NLF 체형 개수가 단계마다 다르다 (학습이 데이터 로딩에서 멈춤, job 110079).**
   - `run_nlf_sepK.py:42`는 `BodyModel(..., num_betas=10)`, `align_nlf2unidepth.py:94`는 `num_betas`를 지정하지 않는다. smplfitter 0.5.0은 지정하지 않으면 모델 파일의 체형을 모두 써서 SMPL-H는 16개가 된다.
   - 학습 로더(`video_data.py:174,176,206`)가 GT 체형(10개)과 NLF 체형을 같은 목록에 넣고 이어 붙여서 `ValueError`. 저자 학습이 돌았으므로 저자 데이터는 10개였다 (smplfitter 버전 차이로 추정).
   - 해결: 래퍼(`slurm_logs/train_prep/align_nlf2unidepth_b10.py`)로 `num_betas` 기본값만 10으로 하고 depth 맞춤을 다시 돌림 (job 110080). 위치 맞춤 결과는 16개일 때와 1mm 수준으로 같음. render h5도 다시 만듦 (job 110082, 35분).
   - 저자 코드의 다른 문제 (수정 안 함): `video_data.py:174,176`이 카메라마다 `nlf_betas`에 GT 평균과 NLF 평균을 두 번 넣는다. 배열 길이가 다른 배열의 두 배가 되어, 392줄에서 프레임 번호로 자를 때 GT 값과 NLF 값이 섞인다. `betas_nlf`가 모델에서 어떻게 쓰이는지는 확인 필요.
   - `align_nlf2unidepth.py:178`은 1m보다 가까운 경우만 걸러서, k1에서 위치가 1.49m 바뀐 프레임이 걸러지지 않았다 (16개, 10개 모두 같음).
4. **`render_dmap_human.py`, `fp_filter_2dir.py`, `render_fp_nlf.py`는 오류가 나도 종료 코드 0으로 끝난다.** sbatch에서 결과 파일과 키 개수로 성공 여부를 판단하도록 함.

### 11.4 FP 정확도 (GT 대비, 카메라 4대, job 110043)

| | 회전 오차 중앙값 | 이동 오차 중앙값 |
|---|---|---|
| 새 FP (정렬된 템플릿) | 14–21° | 8.5–9.2cm |
| 옛 FP (정렬 안 된 템플릿) | 14–19° | 118cm |
| 옛 FP @ Translate(c) | 14–19° | 8.3–9.2cm |

- 옛 FP에 중심 이동만 곱하면 새 FP와 오차 분포가 같다. FP는 안에서 메시를 스스로 중심으로 옮겨 추적하고 저장할 때만 파일 좌표계로 바꾸므로(`fp_filter_2dir.py:154,165`) 정확도는 원점과 무관하다. 다만 FP는 돌릴 때마다 결과가 조금 달라서 프레임별로는 다르다(일치 0–2/1408). 모든 시퀀스를 같은 방식으로 만들려고 정렬된 템플릿으로 다시 돌림.
- 회전 오차 평균 45–61°, 상위 10% 150–165°: 일부 프레임에서 물체가 거의 뒤집힌다. Track1/Track2에서 다룬 회전 비일관성과 같은 현상. 학습 입력은 원래 노이즈가 있는 FP 자세라서 그대로 진행. "두 트랙으로 다듬은 FP로 학습" 실험의 비교 기준.

### 11.5 저장 공간

- render h5: 예제 시퀀스 16.6GB (5절), 이번 시퀀스 16.9GB (1,408프레임). 시퀀스당 약 17GB로 보면 56개 약 0.9TB, 231개 약 3.8TB. `/data` NFS(39TB 여유)에 저장해야 함. Ceph 한도는 1.3TiB.

### 11.6 학습 연결 확인 (job 110088, GPU 1장 15분)

- split `splits/train-1seq-check.json` (이 시퀀스 하나), `slurm_logs/train_prep/train_1seq.sbatch` (예제 학습과 같은 옵션, 경로만 바꿈)
- 학습 예시 876개, 312 step, **step당 2.5초**, GPU 메모리 최대 6.2GB, Traceback 0
- loss (0이 아닌 step, 처음 50 → 마지막 50 평균): 전체 3.67→2.78, 물체 이동 0.229→0.139, 사람 관절 0.401→0.127, 접촉 0.060→0.010, 물체 회전 1.90→1.93 (변화 없음)
- loss 0 step 63개는 k3 clip (`behave-30fps-exclude.json`에서 k3 1,408프레임 전부 제외)
- 학습 코드는 템플릿을 스스로 중심 정렬한다 (`load_templates_all(orig=False)` → `load_template(cent=True)`). 학습에는 템플릿 bind가 필요 없다.

### 11.7 저장 방식 결정과 정리 (2026-10-05)

- 결정: subset 56개를 전처리하고, render 검증이 끝나면 중간 파일을 지워 학습 입력만 남긴다 (추가 약 0.9TB, `/data`).
- 이 시퀀스: 중간 파일(`unidepth/`, `unidepth-aligned/`, `videos/`, `masks_raw/`, `masks_h5/`, 약 10.6GB)과 옛 결과(약 19GB)를 지움. 남은 학습 입력 17GB (render h5 16.9GB, fp, nlf, packed).

### 11.8 자동 파이프라인 첫 묶음 (2026-10-05, runner 2개 병렬, GPU 최대 4장)

`slurm_logs/train_prep/pipeline/run_pipeline.sh` (단계 묶음을 하나씩 제출. QOS 대기열 최대 8개, 배열 task도 하나씩 셈).

**`Date02_Sub02_boxlarge_hand`** (1,323프레임): 282분에 끝남 (압축 해제~NLF 정렬 52분, FP 약 3시간 20분, render 등 30분). render 키 5,292 + 5,292 + 1 정상. 학습 입력 약 15.3GB, 중간 파일 약 11GB (아직 안 지움).

| 카메라 | 회전 오차 중앙값 | 90° 초과 | 첫 프레임 회전 오차 | 가장 긴 90° 초과 구간 | 이동 오차 중앙값 |
|---|---|---|---|---|---|
| k0 | 168° | 55.7% | **180°** | 436프레임 | 11.6cm |
| k1 | **3.2°** | 9.7% | 3° | 41 | 7.5cm |
| k2 | **4.6°** | 24.4% | **80°** | 110 | 8.2cm |
| k3 | **3.8°** | 15.3% | **127°** (6프레임째부터 4°) | 84 | 6.9cm |

- 상자는 FP가 잘 잡는 프레임에서는 저자 예제 수준(3–5°)이다. 틀린 프레임은 대부분 **첫 프레임부터 뒤집힌 회전이 긴 구간으로 이어진 것**이다 (k0은 처음부터 180°, 436프레임 연속). 상자는 180° 돌려도 모양이 거의 같아서 영상만으로는 구분이 어렵다. `behave-symmetries.pkl`에는 대칭이 하나(단위 행렬)만 있어서 학습 loss는 이 뒤집힘을 오류로 본다.
- 백팩(짧게 자주 튐)과 양상이 다르다. 상자에서는 저자 코드의 "첫 프레임은 GT로 고르기"(`fp_filter_2dir.py:548`, 공개 코드에서는 꺼져 있음)가 켜져 있었다면 k0, k2, k3의 긴 뒤집힘 구간이 크게 줄었을 가능성이 높다.

**`Date07_Sub04_chairblack_lift`** (1,428프레임): 327분에 끝남 (FP 약 4시간 50분, k2/k3 차례 대기 포함). render 키 5,712 + 5,712 + 1 정상. 학습 입력 약 16.4GB, 중간 파일 약 10GB (아직 안 지움).

| | 회전 오차 중앙값 | 90° 초과 | 첫 프레임 회전 오차 | 이동 오차 중앙값 |
|---|---|---|---|---|
| **우리 chairblack_lift** (Date07, 학습용) | **2.4–4.8°** | **1.1–3.2%** | 0.8–1.4° | **4.6–6.8cm** |
| 저자 예제 chairblack_lift (Date03) | 2.1–3.6° | 0–6% | 1.2–8.9° | 5.0–9.2cm |
| 우리 backpack_back | 14–21° | 21–33% | 10–160° | 8.5–9.2cm |
| 우리 boxlarge_hand | 3.2–168° (카메라별 차이 큼) | 10–56% | 3–180° | 6.9–11.6cm |

**결론: 같은 물체에서 우리 파이프라인의 FP 품질은 저자 학습 데이터와 같은 수준이다.** 백팩과 상자의 회전 오류는 파이프라인 차이가 아니라 물체 특성(백팩: 무르고 앞뒤 비슷, 상자: 180° 대칭)에서 온다. 상자처럼 첫 프레임부터 뒤집히는 경우는 저자 코드의 "첫 프레임 GT 선택"(꺼져 있음)으로 줄일 수 있으나, 공개 코드 그대로 둔다 (재현 원칙). 56개 확장 시 물체별 FP 품질을 같이 기록할 것.

### 11.9 계획 변경 (2026-10-06)

- **중간 파일 보관:** 10:51부터 runner v3(`run_pipeline_v3.sh`, `--clean` 없음)로 바꿔 영상·unidepth·unidepth-aligned·mask를 남긴다 (56개 기준 약 1.5TB). Track1+2 반영 학습 데이터를 render h5만 다시 만들어 얻기 위함.
- **중간 파일이 지워진 5개** (Date01_Sub01_backpack_back, Date02_Sub02_boxlarge_hand, Date07_Sub04_chairblack_lift, Date02_Sub02_backpack_hand, Date05_Sub06_backpack_twohand): 51개가 끝나면 `pipeline/restore_intermediates.sh`로 압축 해제·UniDepth·depth 맞춤만 다시 한다 (NLF는 결과 파일을 덮어써서 제외, 시퀀스당 GPU 약 1.2시간).
- **다음 실험 순서:** ① 56개 기준선 학습 데이터 → ② 논문 설정으로 학습 → ③ Date03 61개 평가, 논문과 비교 → ④ **결과가 비슷하면** 같은 56개의 FP 자세(`fp/{seq}_all.pkl`)에 Track1+2를 함께 적용해 render h5만 다시 만들고, 같은 설정으로 학습해 기준선과 비교.

### 11.10 실패 2건과 조치 (2026-10-06 오후)

- **Date04_Sub05_backpack (3,920프레임, 다른 시퀀스의 약 3배):** NLF→depth 정렬(`align_nlf2unidepth.py`)이 카메라 4개를 GPU 한 장에서 동시에 돌리는데, 긴 시퀀스에서 2개가 CUDA 메모리 부족 → k0/k1만 저장되고 종료 코드는 0. render에서 `IndexError`(k2 없음). 조치: 래퍼(`align_nlf2unidepth_b10.py`)에서 카메라 프로세스를 하나씩 차례로 실행, `s5_nlf2depth.sbatch`에 카메라 4대 검사 추가, 2대짜리 결과는 `old_partial/`로 옮기고 `pipeline/fix_seq.sh`로 정렬·render·검증 재실행. 이 시퀀스는 FP도 오래 걸림 (k0/k1 7시간 18분).
- **Date04_Sub05_boxlarge:** 검증 job이 계산 노드(aurora-g1)의 `/tmp`가 가득 차서 실패 (데이터는 정상). 조치: 모든 단계의 임시 파일을 Ceph의 job별 폴더(`/ceph_data/chanse0727/job_tmp/<job>`)로 옮기고 끝나면 삭제 (`pipeline/common.sh`), 검증만 재실행.
- 이미 끝난 시퀀스는 render가 카메라 4대를 모두 그려야 통과하므로 NLF 카메라 누락 영향 없음.
- **추가 실패 6건 (10/6 17:00–19:00, 제 수정의 버그):** 순차 실행용 클래스를 래퍼의 `if __name__ == '__main__':` 안에서만 정의해서, spawn 자식이 프로세스 객체를 풀지 못하고 NLF 정렬이 카메라 전부 실패 (진짜 오류는 임시 폴더와 함께 지워짐). 조치: 클래스를 모듈 최상단으로 옮김.
- **FP 실패 (aurora-g4 노드 디스크 가득):** FoundationPose가 메시를 노드 `/tmp/<uuid>.obj`에 쓰고 지우지 않음 (`estimater.py:147`). 조치: 모든 job에서 컨테이너의 `/tmp`를 Ceph의 job 폴더로 bind하고 끝나면 삭제. 노드마다 짧은 CPU job으로 6시간 넘은 내 `/tmp` 파일 정리 (`clean_node_tmp.sbatch`).
- 멈춘 7개 재실행: `pipeline/resume_list.sh` (각자 멈춘 단계부터, 로그 resume.log), backpack은 `fix_seq.sh`.
- **래퍼 수정 확인 (10/6 19–20시):** NLF 정렬 3건 성공 (3,920프레임 backpack 포함, 27분). 
- **Date01_Sub01_boxmedium_hand (20:59):** 데이터 문제 아님. job 흐름 5개가 대기열 8칸을 나눠 쓰는 중 FP 2칸을 1시간 동안 못 잡아 재시도 한도(30번) 초과. 조치: runner v4(재시도 360번 = 12시간)로 runner 3개와 재개 스트림 교체, 이 시퀀스는 v4 재개 스트림에서 FP부터.
- **Date04_Sub05_boxlong 카메라 k3 FP 실패 (10/7 00:16):** 첫 프레임의 물체 mask에 유효 depth가 없어 `guess_translation`이 (0,0,0) → 저자 코드가 "이전 자세"로 대신하려는데 첫 프레임이라 None → TypeError (`estimater.py:268`). 이 시퀀스의 k3는 학습에서 1,419프레임 전부 제외되지만 render h5에는 4대가 필요. 조치: 래퍼 `fp_filter_2dir_wrap.py`(이 경우에만 이미지 중앙 × depth 중앙값으로 임시 중심, 이후 프레임은 매번 재탐색으로 복구), `fp_cam_v2.sbatch`로 k3만 재실행 → 병합 → render → 검증 (`pipeline/fix_seq_v2.sh`). 이 시퀀스로 확인되면 `fp_cam.sbatch`도 래퍼로 바꿀 예정.
- **래퍼 적용 (10/7 07:07):** k3 재실행(job 110673) 성공, 첫 프레임 임시 중심이 실제로 쓰임. 정규 `fp_cam.sbatch`도 `fp_filter_2dir_wrap.py`를 쓰도록 변경 (다음 제출부터).
- **Date02_Sub02_monitor_move FP 실패 (10/8 01:07, job 111033 rc=2):** 이 시퀀스는 GT와 원본 mask가 t0027.000–t0050.233(698프레임)에만 있고 영상은 t0003부터 시작. FP는 영상 첫 프레임부터 돌며 첫 프레임에 mask가 없으면 저자 코드가 "no mask found … exiting"으로 종료. 저자 코드는 `behave_data/const.py`의 `START_END_FRAMES`(Date03만 있음)에 있는 시퀀스만 FP 구간을 자름. 조치: 래퍼 `fp_filter_2dir_wrap2.py`(wrap.py + packed GT가 3.5초 넘어 시작하는 시퀀스는 `START_END_FRAMES`에 GT 구간 등록) → `fp_cam_v3.sbatch` / `pipeline/fix_seq_v3.sh`로 재실행. render는 packed GT에 있는 프레임만 쓰므로 뒤 단계는 같음. 56개 확인 결과(job 111156) GT가 늦게 시작하는 시퀀스는 monitor_move(t0027)와 Date05_Sub06_boxmedium(t0008) 2개.
- **wrap2 적용 (10/8):** monitor_move FP(job 111165)에서 "[wrap2] … FP frame range set to GT range t0027.000 - t0050.233"이 찍히고 오류 없이 진행됨을 확인 → 정규 `fp_cam.sbatch`도 `fp_filter_2dir_wrap2.py`로 변경(다음 제출부터, 이전 파일은 `old_partial/fp_cam.sbatch.wrap1_20261008`). boxmedium은 아직 FP 전이라 그대로 처리됨. 제출 한도(8개) 때문에 4대 한 번에 제출(array 0-3)이 계속 밀려서 fp:0-1, fp:2-3 두 번으로 나눠 제출.
- **monitor_move 재실행 완료 (10/8 09:49):** RENDER_CHECK 698프레임 OK. FP 회전 중앙값 k0–k3 10.4/12.0/11.0/13.0°, 90° 초과 27–36%(모니터는 앞뒤가 비슷한 납작한 물체라 뒤집힘이 잦음), 이동 중앙값 5.7–8.4cm.
