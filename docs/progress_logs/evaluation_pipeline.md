# 평가(Evaluation) 파이프라인 — 자세히 뜯어보기

> jitter/가림(occlusion) 문제를 후처리로 해결한 뒤, 실제로 개선됐는지 정량적으로 확인하기 위한 평가 절차 정리. 코드(`tools/eval_normalize.py`, `tools/eval_base.py`)를 직접 읽고 확인한 내용.

## 1. 어떤 스크립트를 쓰는가

`tools/eval_base.py`의 `ModelEvaluator`는 **학습 중 검증 루프용**이라 (모델을 새로 로드하고 dataloader를 돌림) 저희 용도가 아니다. 실제로 쓸 건 이걸 상속한 `tools/eval_normalize.py`의 `NormalizedEvaluator` — 모델/dataloader 없이 **이미 저장된 `.pth` 예측 결과와 GT를 불러와서 지표만 계산**한다.

```bash
python tools/eval_normalize.py split_file=splits/demo-behave.json result_dir=output/opt/cari4d-release+step031397_demo-hy3d3-optv2
```

- `split_file`: 평가할 시퀀스 목록이 담긴 JSON (`"test"` 배열을 읽음)
- `result_dir`: 예측 `.pth`들이 있는 폴더. **이 폴더 바로 아래 `{시퀀스명}.pth`가 있어야 함** (하위 폴더 X)
- GT는 하드코딩된 `output/gt/{시퀀스명}.pth`에서 자동으로 읽음 (README 안내대로 `behave-test-gt.zip`을 풀어둔 위치)
- 없는 시퀀스는 에러 없이 그냥 스킵되고 경고만 출력됨

주요 옵션 (`learning/training/training_config.py`의 `TrainTemporalRefinerConfig`):
- `eval_normalize` (기본 `False`): GT 반지름 기준으로 오차를 정규화할지
- `align2gt` (기본 `True`): 예측 사람+물체를 첫 프레임에서 Procrustes로 GT에 정렬 후 채점
- `use_hy3d` (기본 `True`): chamfer/F-score 계산 시 GT 메시 대신 Hunyuan3D 메시에서 점을 샘플링
- `eval_input`: `True`로 주면 CoCoNet/후처리 결과(`pr`) 대신 원본 입력(FP+NLF, `data_in`)을 채점 — 베이스라인 비교용

## 2. `result_dir`은 어느 단계 출력을 가리켜야 하나

- **Step 6**(`learning/training/opt_refineout.py`, jitter/가림 후처리) 출력 폴더를 가리키는 게 최종 목표: `output/opt/cari4d-release+step031397_{seq}_postproc-hy3d3-{seq}_postproc/`
- **Step 5**(`run_horefine.py`, CoCoNet) 출력 폴더(`output/coconet/...`)도 같은 `{gt, pr, in}` 포맷으로 저장되므로 그대로 평가 가능 — **후처리 전/후 비교**를 위해 Step5만 vs Step6까지 두 번 돌려서 비교하면 됨

## 3. GT/예측 `.pth` 파일 구조 — 각 값이 정확히 뭘 의미하는가

`output/gt/Date03_Sub03_yogamat.pth`를 직접 로드해서 확인 (`torch.load(..., weights_only=False)`):

```
{gt, pr, in}  # 세 그룹: GT / 예측(prediction) / 입력(input, 정제 전)
```

각 그룹 안의 키 (예: 1344프레임짜리 비디오 기준):

| 키 | shape | 의미 |
|---|---|---|
| `pose_abs` | (T, 4, 4) | **물체**의 그 프레임에서의 **절대** 6D 포즈(회전+이동 4x4 변환행렬), 카메라 좌표계 기준 |
| `smpl_pose` | (T, 156 또는 72) | **사람**의 그 프레임 SMPL 관절 각도 |
| `smpl_t` | (T, 3) | 사람의 그 프레임 전역 이동(translation) |
| `betas` | (T, 10) | 사람 체형 파라미터 |
| `contact_logits` | (T, 2) | 그 프레임에 왼손/오른손이 물체와 접촉 중인지 |
| `pose_symm` | (T, 70, 4, 4) (GT만) | 물체가 대칭 형태일 때, 여러 개의 "정답으로 인정되는" 회전 후보 (예: 상자를 180도 돌려도 똑같이 보이는 경우) |
| `frames` | list[T] | `"{seq_name}/{frame_time}"` 형식의 프레임 식별자 리스트 |

**핵심**: 이건 "프레임 간 변화량(델타)"이 아니라 **각 프레임에서의 절대 포즈**다. "이전 프레임 대비 얼마나 바뀌었나"는 평가 코드가 이 절대값들을 프레임 축으로 미분해서 별도로 계산한다 (아래 4절).

## 4. 지표(metric) 상세 — 절대 오차 vs 시간적 변화 오차

`NormalizedEvaluator.eval_1seq` (`tools/eval_normalize.py:58-`)와 `ModelEvaluator.add_obj_errors` (`tools/eval_base.py:345-`)에서 계산.

### 4-1. 절대 오차 (같은 프레임의 예측 vs GT를 직접 비교)

| 지표 | 계산 | 코드 위치 |
|---|---|---|
| `rot` | 물체 회전의 geodesic distance (rad). `pose_symm`이 있으면 대칭 후보 중 최소 오차 사용 | eval_base.py:359 |
| `transl` | 물체 이동의 유클리드 거리 (m) | eval_base.py:360 |
| `mpjpe` | 사람 관절 22개(J_eval=22)의 평균 위치 오차, 루트(pelvis) 기준 상대좌표로 비교 | eval_normalize.py:171-172 |
| `v2v` | SMPL 메시 정점(vertex) 단위 평균 오차 | eval_normalize.py:170 |
| `mpjae` | 관절 회전(각도)의 geodesic distance 평균 | eval_normalize.py:174-175 |
| `smpl_t` | 사람 전역 이동 오차 | eval_normalize.py:173 |

채점 전에 `align2gt=True`면 예측 전체(사람+물체)를 **첫 프레임 기준으로** GT에 Procrustes 정렬한 뒤 비교 (스케일/전역 좌표계 차이를 상쇄).

### 4-2. 시간적 변화(jitter/가속도) 오차 — **여기가 후처리 효과를 직접 보여주는 지표**

프레임 축으로 유한차분(finite difference)을 취해서 계산 (eval_normalize.py:183-213):

| 지표 | 계산 (t는 프레임 인덱스) | 의미 |
|---|---|---|
| `acc_ht` | `pose_pr[t-1] - 2*pose_pr[t] + pose_pr[t+1]` (2차 미분=가속도) vs 같은 걸 GT로 계산한 것의 차이 | 사람 이동의 가속도가 GT 대비 얼마나 튀는가 |
| `acc_ot` | 위와 동일하되 물체 `pose_abs`의 이동(translation)에 대해 | 물체 이동 가속도 오차 |
| `acc_hj` | 사람 관절(22개) 위치의 가속도 오차 | 관절 단위 튐 |
| `jitter_hj` | `jtrs[t-2] ~ jtrs[t+1]` 4프레임으로 3차 미분(가속도의 변화율) — **GT 없이 예측값 자체만으로 계산** | 예측이 그 자체로 얼마나 떨리는가 |
| `jitter_ot` | 물체 이동에 대해 동일한 3차 미분, **GT 불필요** | 물체 포즈가 그 자체로 얼마나 떨리는가 |

`jitter_hj`/`jitter_ot`는 GT와 무관하게 예측 시퀀스 자체의 매끄러움만 측정하므로, **GT가 없는 새 비디오에도 적용 가능한 지표**라는 점이 중요 (나중에 wild video로 검증할 때 유용).

#### 4-2-1. `acc_ot` 유도 — 왜 "가속도의 차이"가 아니라 "오차 자체의 가속도"인가

코드 그대로 (`eval_normalize.py:190-192`, `pose_abs[:, :3, 3]`은 물체의 프레임별 translation, shape `(T, 3)`):

```python
acc_ot_gt = pose_abs_gt[t-1] - 2*pose_abs_gt[t] + pose_abs_gt[t+1]   # GT translation의 2차 중심차분
acc_ot_pr = pose_abs_pr[t-1] - 2*pose_abs_pr[t] + pose_abs_pr[t+1]   # 예측 translation의 2차 중심차분
acc_ot    = || acc_ot_pr - acc_ot_gt ||_2                            # 두 벡터(3D)의 L2 노름
```

`x[t-1] - 2x[t] + x[t+1]`은 등간격 샘플에서 2차 도함수(가속도)를 근사하는 표준 중심차분 연산자다 (진짜 가속도 단위로 만들려면 `/dt²`을 나눠야 하는데, 코드에는 그 나눗셈이 없다 — 즉 이 값들은 "프레임당" 단위의 비정규화된 가속도 프록시이고, fps가 다른 시퀀스끼리는 그대로 비교하면 안 된다).

**핵심 포인트**: 이 연산자는 선형(linear)이다. 그래서

```
acc_ot_pr - acc_ot_gt
  = (pr[t-1] - 2*pr[t] + pr[t+1]) - (gt[t-1] - 2*gt[t] + gt[t+1])
  = (pr[t-1]-gt[t-1]) - 2*(pr[t]-gt[t]) + (pr[t+1]-gt[t+1])
  = e[t-1] - 2*e[t] + e[t+1]         # e = pr - gt, 프레임별 위치 오차
```

즉 **"예측 가속도와 GT 가속도를 각각 구해서 뺀 값"은 수학적으로 "위치 오차(e = pr-gt) 자체의 2차 미분"과 완전히 같다.** 이게 왜 중요하냐면:

- 예측이 GT 대비 **일정하게(constant) 밀려있거나, 등속으로(linear) drift**하는 정적인 오차라면 — 예를 들어 매 프레임 5cm씩 같은 방향으로 어긋나 있거나, 오차가 시간에 따라 일정한 속도로 커지는 경우 — `e`의 2차 미분은 **0에 가깝다.** 즉 `acc_ot`는 이런 "매끄러운" 오차는 거의 잡아내지 못한다.
- 반대로 예측이 **프레임마다 오차의 크기/방향이 들쭉날쭉 바뀌는 경우** (바로 occlusion 중 FP pose가 프레임별로 튀는 상황이 정확히 이거다) `e`가 프레임 축으로 요동치므로 `e`의 2차 미분이 커지고 `acc_ot`가 커진다.
- 결론: `acc_ot`(그리고 `acc_ht`/`acc_hj`)는 "얼마나 틀렸나"(절대 오차, `transl`/`mpjpe`가 이미 재고 있음)가 아니라 **"틀린 정도가 프레임마다 얼마나 요동치는가"**를 재는, 절대 오차와는 독립적인 축의 지표다. 그래서 4-1의 절대 오차 지표와 4-2의 가속도/지터 지표를 같이 봐야 "정확한데 떨리는지" vs "떨리진 않는데 부정확한지"를 구분할 수 있다.

#### 4-2-2. `jitter_ot` 유도 — GT 없이 예측 궤적만으로 3차 미분

```python
jitter_ot = || pr[t+3] - 3*pr[t+2] + 3*pr[t+1] - pr[t] ||_2
```

`x[t] - 3x[t+1] + 3x[t+2] - x[t+3]`(부호를 뒤집으면 코드와 동일)는 4개 연속 샘플로 3차 도함수(가속도의 변화율=jerk)를 근사하는 표준 전진차분 연산자다. `acc_ot`와 달리 **GT를 아예 쓰지 않고 예측(`pr`) 하나에만 적용**한다 — 그래서 "GT와 얼마나 다르게 흔들리는가"가 아니라 **"예측 궤적 자체가 물리적으로 부자연스럽게(매끄럽지 않게) 움직이는가"**를 잰다. FoundationPose가 occlusion 중 프레임마다 회전을 잘못 튀기는 증상은 GT 없이도 이 지표만으로 바로 드러난다 — 그래서 wild video(GT 없는 실제 촬영 영상)에도 그대로 적용 가능한 유일한 시간축 지표다.

#### 4-2-3. 경계(첫/마지막 프레임) 처리

2차 미분은 `T`프레임 중 양 끝 1개씩을 뺀 `T-2`개, 3차 미분은 양 끝 총 3개를 뺀 `T-3`개만 계산 가능하다. 코드는 이를 **가장 가까운 계산값을 그대로 복제**해서 다시 길이 `T`로 맞춘다:

```python
# acc_* (2차 미분, T-2개) -> 앞뒤로 1개씩 복제해서 T개로
acc_t = np.concatenate([acc_t[0:1], acc_t, acc_t[-1:]], 0)

# jitter_* (3차 미분, T-3개) -> 앞은 2개, 뒤는 1개 복제해서 T개로
jitter_ot = np.concatenate([jitter_ot[0:1].repeat(2), jitter_ot, jitter_ot[-1:]], 0)
```

즉 맨 첫/마지막 프레임의 "가속도/지터" 값은 실측이 아니라 그다음(previous)/그전(next) 안쪽 값을 그대로 가져다 쓴 근사치라는 뜻 — 시퀀스 경계 프레임에서 이 지표를 해석할 때는 이 점을 감안해야 한다.

#### 4-2-4. `experiments/fp_occlusion_interp/verify_interpolation.py`의 `accel()`과의 차이

occlusion 보간 실험의 `verify_interpolation.py`가 쓰는 `accel(x)`는 **이름과 취지만 이 `acc_ot`/`jitter_ot`에서 따왔을 뿐, 코드는 다르다**:

| | `eval_normalize.py` `acc_ot` | `eval_normalize.py` `jitter_ot` | `verify_interpolation.py` `accel()` |
|---|---|---|---|
| 미분 차수 | 2차 (가속도) | 3차 (jerk) | 2차 (가속도) |
| GT 필요 여부 | 필요 (`pr - gt`의 2차 미분) | 불필요 (예측만) | **불필요** (raw/interp 각각 따로 계산, 서로 빼지 않음) |
| 재는 대상 | 위치 **오차**가 프레임마다 얼마나 요동치는가 | 예측 궤적 자체가 얼마나 안 매끄러운가 | 예측 궤적 자체가 얼마나 안 매끄러운가 |

즉 `verify_interpolation.py`의 `accel()`은 `jitter_ot`와 같은 "GT 무관, 예측 자체의 매끄러움" 계열이지만 미분 차수가 3차가 아니라 2차라는 점에서 `jitter_ot`의 정확한 재구현도 아니다 — **`acc_ot`/`jitter_ot`의 설계 아이디어(GT 유무로 두 종류 지표를 나눈다는 것)를 빌려온 단순화된 자체 프록시**로 이해하는 게 맞다. 지난번 chairblack_lift 검증에서 "smoothness(이 `accel()`)는 좋아졌는데 GT 대비 정확도(`transl`/`rot` L2·geodesic)는 나빠졌다"는 결과가 나온 것도, 이 `accel()`이 애초에 GT를 전혀 안 쓰는 지표이기 때문에 GT 정확도와 독립적으로 움직일 수 있다는 걸 다시 확인해주는 사례다.

#### 4-2-5. translation(T)의 정식 rotation(R) 대응 지표 — `experiments/rot_smoothness_metrics/`

`eval_normalize.py`의 `acc_ot`/`jitter_ot`도, `verify_interpolation.py`의 `accel()`/`rot_accel_deg()`도 원래 translation(그리고 `rot_accel_deg`만 예외적으로 rotation) 각각 따로 만들어진 임시 지표였다. **`experiments/rot_smoothness_metrics/`는 이 둘을 하나의 일관된 설계로 다시 정리한 별도 모듈**이다 (`metrics.py`, `compare_raw_vs_interp.py`, `test_verbatim_equivalence.py`) — `tools/`, `learning/`은 전혀 건드리지 않고 읽기만 한다.

**Section 1 (`acc_ot`/`jitter_ot`, translation) — 새로 만든 게 아니라 원본의 글자 그대로 복사본.** `metrics.py`의 `acc_ot()`/`jitter_ot()`는 `eval_normalize.py:190-195`/`210-213`의 텐서 연산을 변수명만 바꿔서 그대로 옮겨 붙인 것이고, `test_verbatim_equivalence.py`가 이걸 증명한다: 같은 랜덤 텐서에 원본 코드 텍스트(dict 기반)와 `metrics.py` 버전을 각각 돌려서 `np.array_equal()`로 **완전히 동일한 결과**인지 assert한다 (재유도가 아니라 비트 단위로 같다는 걸 실행해서 확인).

**Section 2 (`acc_or_deg`/`jitter_or_deg`, rotation) — 파이프라인 어디에도 없던 새 지표, 그리고 4-2-4까지 다룬 `rot_accel_deg`보다 수학적으로 더 정확한 버전.**

`rot_accel_deg`(4-2-4)의 한계부터 짚으면: 그건 상대 회전을 **각도 크기(스칼라)** 하나로 축소해버려서 회전축 방향 정보를 버린다. 그래서 `x[t-1]-2x[t]+x[t+1]`처럼 "속도(벡터)를 한 번 더 차분해서 가속도(벡터)를 얻는다"는 원래 구조를 그대로 재현하지 못했다.

`acc_or_deg`/`jitter_or_deg`는 **so(3) 리대수(Lie algebra)**를 이용해 이 축소를 피한다 — 회전행렬 집합 SO(3)는 벡터공간이 아니라 뺄셈이 안 되지만, 항등원에서의 접공간인 so(3)는 벡터공간이고, 상대회전을 로그맵(축×각도로 표현되는 회전벡터)으로 옮기면 그 안에서는 진짜 벡터 뺄셈이 성립한다:

```python
def rotvec_step(R):
    # 연속한 두 프레임의 상대회전을 so(3) 각속도 "벡터"로 변환: omega(t) = Log(R(t)^T R(t+1))
    rel = R[:-1].transpose(0, 2, 1) @ R[1:]        # (T-1, 3, 3)
    return Rotation.from_matrix(rel).as_rotvec()   # (T-1, 3) - 축*각도, 라디안

def rot_accel(R):
    omega = rotvec_step(R)          # (T-1, 3) - "각속도" 벡터
    return omega[1:] - omega[:-1]   # (T-2, 3) - 각속도의 1차 차분 = "각가속도" 벡터

def rot_jitter(R):
    accel = rot_accel(R)            # (T-2, 3)
    return accel[1:] - accel[:-1]   # (T-3, 3) - 한 번 더 차분 = jerk 벡터
```

여기서 `omega(t+1) - omega(t)`는 벡터끼리의 진짜 뺄셈이다 — translation의 `x[t-1]-2x[t]+x[t+1]`이 "이산 위치의 2차 차분"이듯, 이건 "이산 각속도의 1차 차분"이고 **정확히 같은 레시피**("속도를 한 번 더 미분해서 가속도")를 회전에 그대로 적용한 것이다. `acc_or_deg`는 여기에 GT를 붙인다 (`acc_ot`와 대응, GT 필요):

```python
def acc_or_deg(pred_R, gt_R):
    err = ||rot_accel(pred_R) - rot_accel(gt_R)||  # 두 각가속도 벡터의 차이
    return pad_acc(err * 180/pi)                    # (T,) 도 단위, T-2 -> T 패딩은 acc_ot와 동일
```

`jitter_or_deg`는 `jitter_ot`처럼 GT 없이 예측 하나만으로 3차 차분(jerk) 벡터의 크기를 잰다. 패딩 방식(`T-2→T`는 앞뒤 1개씩 복제, `T-3→T`는 앞 2개·뒤 1개 복제)도 `acc_ot`/`jitter_ot`와 완전히 동일한 컨벤션을 그대로 따른다.

**정리 — 지금까지 나온 rotation 지표 세 가지 비교:**

| | 재는 대상 | 회전 표현 | GT |
|---|---|---|---|
| `geodesic_deg` (4-1 `rot`과 동일 계열) | 절대 오차 (그 순간 얼마나 틀렸나) | 상대회전의 geodesic 각도(스칼라) | 필요 |
| `rot_accel_deg` (4-2-4) | 자체 매끄러움, 축 정보 버림 | 상대회전 각도(스칼라) 1차 차분 | 불필요 |
| `acc_or_deg` / `jitter_or_deg` (이 절) | GT 대비 가속도 오차 / 자체 jerk, 축까지 반영 | so(3) 각속도(벡터) 2·3차 차분 | `acc_or_deg`만 필요 |

**실측치 (`experiments/rot_smoothness_metrics/results/Date03_Sub03_chairblack_lift_rot_smoothness.json`, `compare_raw_vs_interp.py`로 생성) — occluded 구간만:**

| | `acc_or_deg` 평균 | `jitter_or_deg` 평균 |
|---|---|---|
| raw | 96.8° | 175.7° |
| interp | **7.8°** | **7.1°** |

이게 흥미로운 지점이다 — 같은 chairblack_lift, 같은 occluded 구간인데 `verify_interpolation.py`의 `geodesic_deg`(절대 회전 오차)로는 "62.1°→75.2°로 악화"였다. **모순이 아니다** — `geodesic_deg`는 "그 순간 회전값 자체가 GT와 얼마나 다른가"(절대 오차)를 재고, `acc_or_deg`/`jitter_or_deg`는 "회전이 변화하는 패턴(속도·가속도)이 GT와 얼마나 비슷한가"를 잰다. 즉 보간이 **회전이 바뀌는 리듬(가속도 패턴)은 GT와 훨씬 비슷하게 맞췄지만, 그 순간의 절대적인 회전값 자체는 여전히 GT에서 크게 벗어나 있다** — translation에서 이미 나왔던 "smoothness는 개선, 절대 정확도는 악화"라는 구조가 rotation에서도 똑같이 재현되는 것을 이 지표가 더 정밀하게 보여준다.

### 4-3. 그 외

- Chamfer distance / F-score (사람+물체 결합 포인트클라우드 기준, `use_hy3d` 설정에 따라 Hunyuan3D 메시 또는 GT 메시에서 샘플링)
- Contact 정확도 (`cont_all`, `cont_hand`) — 손-물체 접촉 예측이 GT와 얼마나 맞는가

## 5. 결과가 어디에, 어떤 형태로 저장되는가

- `save_output()` (`tools/eval_base.py:247-281`)이 **평가한 모든 시퀀스의 프레임을 한데 모아서** 지표별로 전체 평균을 낸다 (시퀀스별 개별 점수는 콘솔 출력에 안 나옴)
- 요약: `results/{split_file 이름}+{result_dir 이름}+{타임스탬프}.json` (지표별 평균값만)
- 원자료: `results/raw/` 아래 `.pkl` — 프레임별 전체 오차 배열 + 시퀀스 목록이 들어있어서, 필요하면 여기서 시퀀스별로 직접 슬라이싱해서 볼 수 있음

## 6. 원 논문의 평가 범위 — 시퀀스 1개가 아니라 Date03 전체 62개

`splits/` 폴더의 JSON들을 확인:

| 파일 | test 시퀀스 수 | 용도 |
|---|---|---|
| `splits/demo-behave.json` | **1개** (`Date03_Sub03_chairblack_lift`) | README의 데모/튜토리얼 걸음마용 |
| `splits/selected-views-62seqs.json` | **62개** | **논문이 실제로 보고하는 공식 Date03 테스트셋 전체** |

`selected-views-62seqs.json`의 62개 시퀀스는 저희가 HuggingFace `nvidia/CARI4D`에서 받은 GT(62개), Hunyuan3D 메시(65개 중 겹치는 62개), OpenPose 키포인트(81개 중 겹치는 62개)와 정확히 일치한다 — 즉 **이 62개가 논문의 "정식 테스트셋"**이고, 재현/비교 시에는 이 62개 전체 평균으로 봐야 논문 수치와 맞대볼 수 있다.

```bash
python tools/eval_normalize.py split_file=splits/selected-views-62seqs.json result_dir=<62개 시퀀스 .pth가 다 모여있는 폴더>
```

## 7. 62개 전체를 평가할 때 주의할 점 (아직 자동화 안 됨)

`opt_refineout.py`는 시퀀스마다 **각자 다른 이름의 폴더**에 결과를 저장한다 (`output/opt/cari4d-release+step031397_{seq}_postproc-hy3d3-{seq}_postproc/{seq}.pth`, `scripts/demo_date03_postprocess.sh`가 시퀀스별로 `save_name={seq}_postproc`을 넘기기 때문). `eval_normalize.py`는 `result_dir` 하나에 모든 `{seq}.pth`가 평평하게 모여있길 기대하므로:

- 62개를 한 번에 평가하려면, 각 시퀀스의 출력 폴더에서 `.pth`를 심볼릭 링크나 복사로 한 폴더에 모아야 함
- 또는 시퀀스 1개짜리 split_file(`demo-behave.json` 패턴)로 시퀀스마다 개별 실행 후, `results/*.json`들을 직접 평균내는 방법도 가능
- **아직 이 62개 일괄 처리용 래퍼 스크립트는 만들지 않았음** — 여러 시퀀스에 후처리를 적용해본 뒤, 실제로 62개 전체 평가가 필요해지면 그때 작성하면 될 것

## 8. 참고 — 코드에 이미 있던 다른 종류의 "스무딩"

`eval_normalize.py:60-76`에 `smooth=True`를 주면 `smoothnet_obj`/`smoothnet_smpl`(SmoothNet류 사후 스무딩 네트워크로 추정)로 예측을 한 번 더 다듬은 뒤 채점하는 경로가 이미 존재한다. 저희가 만드는 `opt_refineout.py` 기반 후처리와는 별개의, **더 가벼운 대안 스무딩 경로**로 보인다 — 나중에 비교 기준으로 같이 참고할 만하다.
