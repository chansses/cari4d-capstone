# CARI4D 학습 재현 정리 (2026.09.29 – 10.06)

> 노션에 붙여 넣기용 문서. 숫자는 모두 로그와 결과 파일로 확인한 값이고, 추정은 "추정"이라고 적었다.
> 자세한 작업 기록: `docs/progress_logs/training_reproduction.md` (11절)

---

## 1. 한눈에 보기

| 항목 | 상태 |
|---|---|
| 추론 재현 | ✅ 완료 (9/29). Date03 61개, CD-h 7.68 / CD-o 12.21 / CD-c 9.24 (논문 7.74 / 12.05 / 9.23) |
| 학습 코드 준비 | ✅ 3090 24GB에서 effective batch 16으로 학습 가능 (gradient checkpointing + accumulation) |
| 학습 데이터 전처리 파이프라인 | ✅ 10단계 자동화, 문서·코드 불일치 6가지 해결 |
| 학습 연결 확인 | ✅ 새로 만든 데이터로 학습이 정상 진행 (2.5초/step, loss 감소) |
| FP 품질 검증 | ✅ 같은 물체(chairblack)에서 저자 학습 데이터와 같은 수준 |
| 56개 학습 데이터 생성 | ⏳ 진행 중 (10/6 19시 기준 7/56, 예상 완료 10/11 저녁–10/12) |
| 기준선 학습 → Date03 평가 | 다음 (예상 10/16–17) |
| Track1+2 반영 실험 | 그다음 (예상 10/21–22) |

---

## 2. 목표와 조건

**목표**
- 손 접촉을 더 정밀하게 다루도록 CoCoNet을 고쳐 다시 학습할 기반 확보
- 논문의 학습 과정이 실제로 재현되는지 확인
- 직접 만든 학습 데이터로, 정제한 FP 자세(Track1/2)로 학습했을 때와 비교

**논문 설정 vs 우리 환경**

| 항목 | 논문 (§6.1, 공개 코드) | 우리 |
|---|---|---|
| 학습 데이터 | BEHAVE + HODome | BEHAVE만 (HODome 없음) |
| 시퀀스 | 명시 없음 | 공식 학습 split 231개 중 56개 (테스트 물체 14종 × 4) |
| GPU | A100 × 8, 약 38시간 | RTX 3090 × 4 (24GB) |
| batch | effective 16 | 1 × GPU 4 × 누적 4 = 16 |
| step | 38k (공개 체크포인트 step 31,397) | lr이 0이 되는 약 31,250까지 |
| 최적화 | AdamW, lr 1e-4, window 96 | 같음 |

- 공개 코드의 lr 스케줄은 GPU 수에 맞춰 줄어 약 31,250 step에서 lr이 0이 된다. 공개 체크포인트가 31,397인 이유로 보인다.
- 56개 선정: Date03 테스트 물체 14종(backpack, boxlarge, boxlong, boxmedium, chairblack, chairwood, monitor, plasticcontainer, stool, suitcase, tablesmall, tablesquare, trashbin, yogamat) × 4개, 날짜 6개·피험자 6명이 고르게 (`splits/behave-train-subset56.json`).

### 데이터 나눔 (BEHAVE 공식 split)

| 구분 | 날짜 | 개수 | 쓰는 곳 |
|---|---|---|---|
| 학습 (train) | Date01, 02, 04, 05, 06, 07 | 공식 231개 중 **56개** (날짜별 9 / 10 / 10 / 10 / 9 / 8) | CoCoNet 학습 |
| 평가 (test) | Date03 | 공식 90개 중 저자가 고른 카메라 시점 목록 62개 → **61개** (1개 원본 손상) | 추론 재현, 학습 결과 비교 |

- 56개는 Date03에 나오는 물체 종류만 맞췄고, 시퀀스는 모두 학습 날짜에서 골랐다. **Date03은 학습에 하나도 없다** → 평가 데이터가 학습에 섞이지 않는다.
- 저자 예제 학습 데이터(`train-demo.zip`)는 Date03_Sub03_chairblack_lift 하나. 학습 코드 연결 확인과 FP 품질 비교(같은 물체끼리)에만 쓰고 학습 데이터에는 넣지 않았다.

---

## 3. 날짜별 진행

### 9/29 — 추론 재현 완료, 학습 코드 테스트
- 추론 재현: Date03 61개 평가가 논문 Table 1과 거의 같음 (1개는 원본 파일 손상으로 제외).
- 학습 데이터 다운로드 시작 (BEHAVE 서버: color, depth, mask, time, packed GT 등 24개 파일).
- 저자 예제 데이터(`train-demo.zip`, 시퀀스 1개)로 학습 테스트:

| job | 설정 | 결과 |
|---|---|---|
| 108554 | batch 2 | `splits/procigen-video-genders.pkl` 없음 → 없으면 빈 값으로 처리하게 수정 |
| 108572 | batch 2 | 첫 step에서 GPU 메모리 부족 |
| 108573 | batch 1 | step 1에서 메모리 부족 |
| 108575 | batch 1 + gradient checkpointing | 정상. GPU 13.4GB, step당 2.4–2.9초 |

- 코드 수정 (학습 동작은 그대로): 템플릿 경로 하드코딩 → `BEHAVE_ROOT`, 없는 InterCap/HODome 템플릿은 건너뜀, gradient checkpointing 옵션 추가.
- 예제 체크포인트(200 step)로 Step 5·6과 평가까지 오류 없이 이어짐 확인 (job 108588).

### 9/30 — GPU 4장 학습 준비, 저장 공간 정리
- gradient accumulation 추가 (`grad_accum_steps`). GPU 4장 테스트(job 108624): GPU당 14.7GB, optimizer step 약 10초 → 전체 학습 약 3.6일(31,250 step)–4.4일(38k).
- Ceph 개인 한도(1.3TiB) 초과로 다운로드가 끊김 → 큰 데이터를 NAS(`/data`)로 옮기고 심볼릭 링크.

### 10/1 — 첫 시퀀스 전처리 (Date01_Sub01_backpack_back, 1,408프레임 × 카메라 4대)
- 실측: 압축 해제+mask 묶기 8.5분, UniDepth 50분, GT depth 맞춤 21.5분, NLF 8분, NLF→depth 맞춤 8.5분.
- FP를 카메라 4대 동시에 GPU 한 장에서 돌리면 메모리 부족(job 109313) → 카메라별 job으로 분리.
- 접촉 거리(dists_h2o) 첫 시도 실패: 저자 서버 경로(`/home/xianghuix/...`)에 쓰려다 read-only 오류.

### 10/4 — 문서·코드 불일치 발견과 해결
- FP 카메라별 결과 병합: 제 스크립트의 파일 이름 오류 수정 (저자 방식대로 패턴으로 찾기).
- 공식 packed 파일에 `extrinsics` 없음 → 래퍼로 메모리에서만 calibs 값 주입.
- **템플릿 원점 문제 발견** (아래 4절). 정렬된 템플릿 복사본 생성, dists_h2o 재계산 (접촉 프레임 0 → 148).
- FP를 정렬된 템플릿으로 다시 실행 (카메라당 약 2시간, GPU 2장씩 약 4시간).

### 10/5 — 검증, 학습 연결, 자동화
- FP 정확도: GT 대비 이동 오차 중앙값 118cm → 9cm (템플릿 정렬 효과 확인).
- render h5 생성 (40분, 16.9GB, 키 11,265개 정상).
- 학습 연결 확인 1차 실패: NLF 체형 개수 불일치(10 vs 16) → 체형 10개 래퍼로 재실행, render 재생성.
- 학습 연결 확인 통과 (job 110088): 312 step, 2.5초/step, loss 감소.
- 저자 예제 데이터와 FP 비교, 같은 물체(chairblack) 시퀀스로 재확인 → 저자 수준.
- 자동 전처리 파이프라인 작성 (QOS 대기열 8개 한도 때문에 단계 묶음을 하나씩 제출하는 runner).
- 첫 묶음: boxlarge_hand 282분, chairblack_lift 327분 (병렬).

### 10/6 — 53개 시작, 운영 문제 해결
- 남은 53개를 runner 3개로 병렬 실행 (GPU 4장 계속 사용).
- runner v2: FP를 4-task 배열로 넣다가 대기열 한도에 막혀 GPU가 놀았음 → 카메라 2개씩 두 번 제출.
- runner v3: 중간 파일을 지우지 않고 보관하도록 변경 (Track1+2 실험 대비, 아래 8절).
- 실패와 조치 (아래 5절): 긴 시퀀스 NLF 정렬 메모리 부족, 계산 노드 `/tmp` 가득, 제 래퍼 버그.

---

## 4. 가장 큰 발견: BEHAVE 템플릿이 원점에 정렬되어 있지 않음

- 저자 코드(`prep/fp_behave.py:165`)는 BEHAVE 물체 템플릿이 "이미 원점에 정렬됨"을 가정하고 그대로 읽는다.
- 공개 `objects.zip`의 템플릿은 **20개 중 14개가 원점에서 0.9–1.4m** 떨어져 있다 (나머지 6개: boxlarge, keyboard, monitor, plasticcontainer, stool, suitcase는 3cm 이하).
- GT 자세(`obj_angles`, `obj_trans`)는 정렬된 템플릿 기준 → 물체 위치가 통째로 어긋남.

| 영향 (backpack) | 정렬 전 | 정렬 후 |
|---|---|---|
| 관절이 물체 2cm 안에 있는 프레임 | 0 / 1408 | 148 / 1408 |
| FP 이동 오차 중앙값 | 118cm (= 중심 거리 1.18m) | 9cm |

- `render_fp_nlf.py:68`도 렌더링 메시에서 중심을 빼므로 FP 자세는 정렬된 템플릿 기준이어야 한다.
- 해결: BEHAVE 규칙(단순화 템플릿 `_mesh_template`의 정점 평균)으로 정렬한 복사본 `behave_gt_objects/objects_centered/`를 만들어 singularity bind로 연결. 원본과 코드는 그대로.
- 학습 코드는 템플릿을 스스로 중심 정렬하므로(`load_template(cent=True)`) 학습에는 영향 없음.

---

## 5. 그 밖의 불일치와 운영 문제

| # | 문제 | 증상 | 조치 |
|---|---|---|---|
| 2 | 공식 packed에 `extrinsics`/`intrinsics` 없음 | 문서 명령대로 dists_h2o 계산 시 KeyError | 저자의 BEHAVE 방식(calibs)대로 메모리에서만 채우는 래퍼. 파일에는 dists_h2o만 추가 |
| 3 | NLF 체형 개수 불일치 | NLF 단계 10개, depth 맞춤 단계는 smplfitter 기본값으로 16개 → 학습 로더 ValueError | depth 맞춤도 10개를 쓰는 래퍼 (위치 결과 차이 1mm 수준) |
| 4 | dists_h2o는 거리의 제곱(m²) | 접촉 기준 0.015 = 실제 약 12cm | 재현에서는 그대로, 접촉 정밀화 때 재검토 |
| 5 | 일부 스크립트는 오류가 나도 종료 코드 0 | 실패를 성공으로 오인 | 결과 파일·render 키 개수로 판정 |
| 6 | 긴 시퀀스(3,920프레임)에서 NLF 정렬 메모리 부족 | 카메라 2대만 저장, render 실패 | 카메라를 하나씩 처리, 카메라 4대 검사 추가 |
| 7 | FoundationPose가 노드 `/tmp/<uuid>.obj`를 지우지 않음 + 노드 디스크 가득 | FP·검증 실패 | 모든 job의 `/tmp`를 Ceph job 폴더로 bind 후 삭제, 노드에 남은 내 파일 정리 |
| 8 | 제 래퍼 버그 (10/6 17–19시) | spawn 자식이 쓸 클래스를 `__main__` 안에서만 정의 → NLF 정렬 6건 실패 | 모듈 최상단으로 이동, 멈춘 시퀀스 재개 |

원칙: **저장소 코드는 고치지 않는다.** 저자 서버 경로는 singularity bind로, 불일치는 래퍼로 해결.

---

## 6. 전처리 파이프라인 (시퀀스 하나, 카메라 4대)

| 단계 | 스크립트 | 자원 | 시간 (1,400프레임 기준) |
|---|---|---|---|
| ① tar 풀기, mask 묶기 | `prep/pack_behave_masks.py` | CPU | 약 8분 |
| ② UniDepth | `prep/unidepth_behave.py` | GPU | 약 50분 |
| ③ GT depth에 맞춤 | `prep/align_monodmap.py` | GPU | 약 21분 |
| ④ NLF (사람) | `prep/run_nlf_sepK.py` | GPU | 약 8분 |
| ⑤ NLF→depth 맞춤 | `prep/align_nlf2unidepth.py` (체형 10개·순차 래퍼) | GPU | 약 10–30분 |
| ⑥ FoundationPose (물체) | `prep/fp_filter_2dir.py` | GPU | **카메라당 약 2시간** |
| ⑦ 카메라 4대 병합 | `merge_fp.py` (제 스크립트) | CPU | 수 초 |
| ⑧ 접촉 거리 | `prep/render_dmap_human.py` (래퍼) | GPU | 약 4분 |
| ⑨ render h5 | `prep/render_fp_nlf.py` | GPU | 약 35–40분 |
| ⑩ 검증 | render 키 개수, FP 정확도 | CPU | 약 1분 |

- 시퀀스당 GPU 약 10시간 (FP가 약 80%), 벽시계 약 5시간.
- 학습이 실제로 읽는 것 (`learning/datasets/video_data.py`): **render h5**(모델 입력, A·B 쌍, FP 자세도 A의 `pose`로 포함) + **packed GT**(정답) + **NLF 정렬 결과**(사람 초기값), 시퀀스당 약 16GB. `fp/*.pkl`과 `masks_h5/`는 학습 중에 읽지 않고 render h5를 만드는 재료다 (Track1+2 실험은 fp를 고친 뒤 render를 다시 만들어야 하는 이유). 중간 파일 약 10GB.
- 스크립트 위치: `/ceph_data/chanse0727/slurm_logs/train_prep/` (`pipeline/` 아래 runner, 단계별 sbatch).

---

## 7. 검증 결과

### 학습 연결 확인 (job 110088, GPU 1장 15분, 시퀀스 1개)

| loss (0이 아닌 step) | 처음 50 | 마지막 50 |
|---|---|---|
| 전체 | 3.67 | 2.78 |
| 물체 이동 | 0.229 | 0.139 |
| 사람 관절 | 0.401 | 0.127 |
| 접촉 | 0.060 | 0.010 |
| 물체 회전 | 1.90 | 1.93 (그대로) |

- 312 step, 2.5초/step, GPU 메모리 최대 6.2GB, 학습 예시 876개, 오류 0.
- 성능 확인이 아니라 연결 확인. 회전 loss는 시퀀스 하나, 300 step(저자 학습의 약 1%)으로는 판단할 수 없음.

### FP 자세 품질 (GT 대비, 카메라 4대)

| 시퀀스 | 회전 오차 중앙값 | 90° 넘게 틀림 | 이동 오차 중앙값 |
|---|---|---|---|
| **우리 chairblack_lift** (Date07) | **2.4–4.8°** | **1–3%** | **4.6–6.8cm** |
| 저자 예제 chairblack_lift (Date03) | 2.1–3.6° | 0–6% | 5.0–9.2cm |
| 우리 backpack_back | 14–21° | 21–33% | 8.5–9.2cm |
| 우리 boxlarge_hand | 3–5° (k0만 168°) | 10–56% | 6.9–11.6cm |

- 같은 물체에서는 저자 학습 데이터와 같은 수준 → 파이프라인 재현 확인.
- 회전 오류는 물체 특성: 백팩(무르고 앞뒤 비슷 → 짧게 자주 튐), 상자(180° 대칭 → 첫 프레임에서 뒤집히면 길게 이어짐).
- 저자 코드에는 "첫 프레임은 GT로 고르기"(`fp_filter_2dir.py:548`)가 꺼진 채 있음. 재현에서는 공개 코드 그대로.

---

## 8. 소요 시간 더블체크 (10/6)

| 항목 | 우리 측정 | 비교 | 판단 |
|---|---|---|---|
| FP | 프레임당 약 4.3초, GPU 사용률 평균 84%, 메모리 8.4GB | 매 프레임 전체 재탐색(`est.register`)을 호출하고 후보 자세 504개를 점수화 (가벼운 `track_one`은 쓰지 않음) | 코드 구조상 정상. GPU가 이미 대부분 바쁘므로 한 장에 2개씩 돌려도 이득이 작음 |
| 학습 | optimizer step 약 10초 (3090 × 4, 누적 4, checkpointing) | 저자 38시간 ÷ 38k ≈ 3.6초 (A100 × 8) | 약 2.8배 차이: GPU 수 절반, GPU 성능 차이, checkpointing 재계산 비용을 생각하면 타당 (추정) |
| UniDepth | 이미지 5,632장에 50분 (장당 약 0.5초, 2048×1536) | — | 정상 범위 |

결론: 이상하게 느린 단계는 없다. 시퀀스당 카메라 4대 × 약 1,400프레임을 매 프레임 전체 재탐색하는 작업량 자체가 크다.

---

## 9. 운영 (aurora / Slurm)

- QOS 제약: 대기열 최대 8개(배열 task도 하나씩), 동시 실행 최대 4개(CPU job 포함), GPU 최대 4장.
- runner(`pipeline/run_pipeline_v3.sh`)가 단계 묶음을 하나씩 제출·대기·확인. runner 3개 병렬 + 멈춘 시퀀스 재개(`resume_list.sh`), 꼬리 단계 재실행(`fix_seq.sh`).
- 세라프(GPU 서버) 유의사항: 빈 job으로 GPU를 잡지 않기, 넓은 `find`/`grep -r` 금지(admin 경고), 마스터 노드에서 계산 금지, `git reset`/`stash` 금지.
- 저장 공간: Ceph 257 / 1,331 GiB, NAS 공용 37TB 여유. 56개 전체 약 1.5TB(중간 파일 포함) → NAS 사용자별 한도는 admin 확인 필요.

---

## 10. 일정 (GPU 4장을 계속 받는다는 가정)

| 단계 | 기간 | 완료 예상 |
|---|---|---|
| 56개 학습 데이터 + 중간 파일 되살리기(5개) | 약 5–5.5일 | 10/11 저녁–10/12 |
| 기준선 학습 | 약 3.6–4.4일 | 약 10/16 |
| Date03 61개 평가 | 약 반나절–1일 | 약 10/17 |
| Track1+2 반영 학습 (render 재생성 약 10시간 + 학습 + 평가) | 약 5일 | 약 10/21–22 |

---

## 11. 다음 실험: Track1/2를 학습에 넣기

### 11-1. 데이터로 넣기 (계획 확정)
- 기준선 결과가 논문과 비슷하면, 같은 56개의 FP 자세에 Track1+2를 함께 적용해 render h5만 다시 만들고 같은 설정으로 학습해 비교.
- 이유: 추론에서 정제한 자세를 CoCoNet을 건너뛰고 Step 6에 바로 넣으면 이동과 물체 모양(cd_obj)이 나빠졌다 → CoCoNet이 정제된 자세를 입력으로 받도록 학습.
- 중간 파일을 보관하기로 해서 render만 다시 하면 됨 (시퀀스당 약 40분).

### 11-2. loss로 넣기 (아이디어, 검토 중)

현재 코드 상태: CoCoNet 학습에는 이미 속도 loss(`w_velo`, `trainer.py:487–498`)가 있지만 공개 설정에서 **0(꺼짐)**이다. 사람 관절과 물체 **이동**의 프레임 간 변화만 GT와 비교하고, 물체 **회전**은 없으며 frame mask도 적용하지 않는다.

| 아이디어 | Track과의 관계 | 내용 | 구현 위치 |
|---|---|---|---|
| A. 회전 시간 일관성 loss | Track1 (떨림 제거) | 예측 회전의 프레임 간 변화(측지 거리)와 각가속도를 GT와 맞춤. 기존 `w_velo`를 켜고 회전 항 추가, frame mask 적용 | `trainer.py` 속도 loss 부분, 설정에 `w_velo_rot` 추가 |
| B. 손-물체 부착 일관성 loss | Track2 (hand-attach) | 접촉 중인 프레임(GT `dists_h2o` 작음)에서 "물체 중심 − 손 관절" 상대 위치(가능하면 상대 자세)가 프레임 사이에 거의 변하지 않도록 벌점. FP visibility가 낮은(가림) 프레임에 가중 | 예측 SMPL 손 관절 + 예측 물체 자세로 계산 |
| C. FP 실패 흉내 증강 | Track1/2가 고치던 오류 | 학습 입력 FP 자세에 무작위 180° 뒤집힘, 구간 멈춤, 떨림을 넣어서 CoCoNet이 고치는 법을 배우게 함 (상자·백팩 문제 대응) | `video_data.py` 증강 |
| D. 가림 구간 가중 | Track2 대상 구간 | FP visibility가 낮은 프레임의 자세 loss 가중치를 높임 | loss의 frame 가중치 |

진행 원칙
- 기준선(공개 설정 그대로)이 먼저. 새 loss는 설정 플래그로 넣고 기본값은 꺼둠.
- 한 번에 하나씩 켜서 비교 (ablation). 평가는 Date03 CD와 함께 시간 지표(가속도, 떨림: `eval_normalize.py`의 acc/jitter)도 봄.
- GT는 학습 loss에만 쓰므로 추론 조건은 그대로.
- 학습 한 번에 약 4일이 걸리므로, 먼저 짧은 학습(예: 수천 step)으로 loss 값과 안정성을 확인한 뒤 본 학습.

---

## 12. 주요 파일 위치

| 무엇 | 경로 |
|---|---|
| 학습 데이터 | `data/behave_train_fresh/` (→ `/data/chanse0727/ceph_moved/CARI4D_data/behave_train_fresh`) |
| 정렬된 템플릿 | `behave_gt_objects/objects_centered/` |
| 전처리 스크립트·runner | `/ceph_data/chanse0727/slurm_logs/train_prep/` (`pipeline/`) |
| runner 로그 | `.../train_prep/logs/pipeline/runner_*.log`, `resume.log`, `fix.log` |
| 작업 기록 | `docs/progress_logs/training_reproduction.md` |
| 학습 시퀀스 목록 | `splits/behave-train-subset56.json` |
