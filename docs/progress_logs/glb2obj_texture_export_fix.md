# 버그 수정 기록 — `prep/glb2obj.py` 텍스처 익스포트 누락

> CARI4D BEHAVE 재현 · Stage 5(`run_horefine.py`, CoCoNet) 진입 직후 발견/수정. 근본 원인은 Stage 4a(Hunyuan3D 메시 재구성)의 Blender GLB→OBJ 변환 단계에 있었음.

---

## 1. 증상 — Stage 5에서 처음 발견

`run_horefine.py`(CoCoNet)를 처음 돌리자마자 바로 죽음:

```
File "/home/intern/repos/CARI4D/Utils.py", line 121, in load_smpl_obj_uvmap
    meshes = load_objs_as_meshes(files, device='cuda')
File ".../pytorch3d/io/obj_io.py", line 296, in load_objs_as_meshes
    return join_meshes_as_batch(mesh_list)
File ".../pytorch3d/structures/meshes.py", line 1693, in join_meshes_as_batch
    raise ValueError("Inconsistent textures in join_meshes_as_batch.")
ValueError: Inconsistent textures in join_meshes_as_batch.
```

`Utils.py:load_smpl_obj_uvmap()`은 **사람 SMPL 템플릿 메시(텍스처 있음)**와 **물체 메시**를 pytorch3d로 동시에 로드해서 하나의 텍스처 아틀라스로 합친다(`join_meshes_as_scene`). 두 메시 중 하나라도 텍스처가 없으면 pytorch3d가 "두 메시의 텍스처 상태가 다르다"며 거부한다.

---

## 2. 원인 추적 — Stage 4b까지 거슬러 올라감

물체 메시(`meshes-metric/.../Date02_Sub02_yogamat_080_align.obj`)에 실제로 텍스처가 없었다. 이건 사실 **Stage 4b(스케일 추정) 단계에서 이미 알고 있던 문제**였다 — 그때는:

> "Blender의 `glb2obj.py` 변환이 `.mtl`에 `map_Kd`(텍스처 참조)를 안 넣고 내보냈다. `estimate_metric_scale()`이 텍스처 없이도 저장되도록 패치해서 우회했다. FoundationPose는 텍스처 없는 메시도 '단색 대체'로 정상 처리하니 문제없다고 판단."

즉, **"FoundationPose는 괜찮으니 넘어가자"고 우회했던 지점이, 정작 CoCoNet(Stage 5)에서 진짜 문제로 터진 것** — 논문 파이프라인을 순서대로 따라가면서 실제 문제를 찾는다는 이번 재현 작업의 원칙이 그대로 들어맞은 사례.

### 2-1. 진짜 원인 — Blender의 packed 이미지

Blender로 GLB를 직접 열어서 머티리얼 구조를 확인:

```python
IMAGE_DB: Image_0 filepath: '' packed: True source: FILE
```

GLB 포맷은 텍스처 이미지를 **파일이 아니라 GLB 내부에 바이너리로 내장(packed)**해서 저장한다. Blender가 GLB를 임포트하면 이 이미지는 디스크 경로(`filepath`) 없이 메모리에만 존재하는 "packed" 상태의 데이터블록이 된다. OBJ 포맷의 `.mtl`은 텍스처를 **파일 경로**로만 참조할 수 있는데(`map_Kd <path>`), Blender의 OBJ 익스포터는 이미지가 packed 상태면 참조할 경로가 없어서 `map_Kd` 라인 자체를 조용히 빼먹고 지나갔다 — 에러도, 경고도 없이.

---

## 3. 수정 내용 — `prep/glb2obj.py`

익스포트 직전에 packed 이미지를 실제 디스크 파일로 저장(unpack)하는 단계를 추가:

```python
clear_scene()
bpy.ops.import_scene.gltf(filepath=glb_path)
decimate_all_meshes()

# GLB embeds textures as packed (in-memory) image data with no filepath on disk.
# The OBJ exporter can only write a `map_Kd` reference into the .mtl if the image
# datablock has a real file to point to, so unpack every packed image to disk first
# - otherwise the .mtl silently ends up with no texture reference at all.
bpy.data.use_autopack = False
for img in bpy.data.images:
    if img.packed_file is not None:
        img_path = os.path.join(out_subdir, f"{img.name}.png")
        img.filepath_raw = img_path
        img.file_format = 'PNG'
        img.save()
        # img.save() alone leaves the datablock marked "packed", which makes the
        # OBJ exporter fall back to its own default "//textures/<name>" unpack
        # location instead of the path we just saved to. method='REMOVE' discards
        # the packed copy without rewriting the file, so the exporter is forced to
        # use img.filepath (the path we actually wrote) when writing map_Kd.
        img.unpack(method='REMOVE')

bpy.ops.wm.obj_export(...)
```

### 3-1. 여기서도 한 번 더 삽질함

처음엔 `img.save()` 뒤에 `img.unpack(method='WRITE_LOCAL')`을 썼는데, 이게 Blender 자체의 기본 언팩 규칙(현재 작업 디렉토리 기준 `textures/<이름>.png`)으로 **내가 지정한 저장 경로를 덮어써버려서**, 결과물이 엉뚱한 위치(`/home/intern/repos/CARI4D/textures/Image_0.png`, 저장소 루트에 생성됨)를 가리키는 깨진 참조가 됐다. `img.save()`로 내가 원하는 경로에 이미 저장했으므로, 그 다음엔 파일을 다시 쓰지 않고 packed 데이터만 버리는 `method='REMOVE'`로 바꿔서 해결.

---

## 4. 수정 후 재검증 — 사이드 이펙트 하나 더 확인

고친 스크립트로 다시 뽑은 메시가 기존 파일과 **정점(vertex) 개수가 다르게** 나와서(149,800 → 66,648) 지오메트리가 바뀐 게 아닌지 추가로 검증했다.

| 항목 | 기존 (텍스처 깨진 버전) | 수정 후 |
|---|---:|---:|
| 정점 수 | 149,800 | 66,648 |
| 면(face) 수 | 50,000 | 50,000 (동일) |

**결론: 지오메트리는 동일, 파일 표현 방식만 다름.** face-corner 단위로 펼쳐서 비교(`trimesh`가 UV/법선 참조에 따라 위치를 펼치는 방식)하면 두 버전의 3D 위치 값이 `np.allclose`로 완전히 일치했다. 즉 기존 파일은 텍스처가 깨진 상태에서 Blender가 모든 삼각형 모서리마다 정점을 중복 저장하는 비효율적 방식(약 3×면 개수)으로 내보냈던 것이고, 수정 후에는 정점을 제대로 공유하는 정상적인 OBJ 포맷(`v`/`vt`/`vn`를 분리 인덱싱)으로 바뀐 것뿐 — 실제 표면 형태·크기는 변화 없음.

---

## 5. 하위 단계 재실행 범위 — 무엇을 다시 돌렸고, 무엇을 재사용했나

지오메트리가 동일하다는 걸 확인했으므로, Stage 4b·4c를 처음부터 다시 돌릴 필요는 없었다:

| 단계 | 조치 | 이유 |
|---|---|---|
| Stage 4a 원본 메시 (`meshes/.../_align.obj`) | **재생성** (텍스처 포함) | Blender 익스포트를 고쳤으니 새로 뽑아야 함 |
| Stage 4b 스케일 추정 (`meshes-metric/.../_align.obj`) | **캐시 재사용 + 재저장만** | `estimate_metric_scale()`의 캐시된 `_fp-res-refine.json`에서 이미 계산된 `best_scale=0.4873...`를 그대로 읽어서, 텍스처 포함한 새 원본 메시에 다시 적용해 저장만 함 (41번의 FoundationPose 재탐색 스킵, 수 초 만에 끝남) |
| Stage 4c FoundationPose 6D 추적 (`fp-hy3d3-unidepth/*.pkl`, 1381프레임) | **그대로 재사용, 재실행 안 함** | 저장된 `ob_in_cam`은 물체 로컬 좌표계 기준 강체변환(4×4 행렬)이라, 정점 인덱싱 방식이 바뀌어도(지오메트리 자체가 동일하므로) 여전히 유효함 |

재저장 후 검증:
```
verts/faces: (49492, 3) (50000, 3)
extents (m): [0.228862 0.973051 0.288296]   ← 기존 0.229 × 0.973 × 0.288과 일치
visual kind: texture
tex map shape: torch.Size([1, 2048, 2048, 3])   ← 텍스처 정상 포함
```

---

## 6. 정리 — 왜 이게 중요했나

Stage 4b에서는 "텍스처 없어도 FoundationPose는 동작한다"는 게 사실이었지만, 그건 **그 단계 하나만 봤을 때** 맞는 판단이었다. 실제로는 그 텍스처 누락이 파이프라인 뒤쪽(Stage 5, CoCoNet의 사람+물체 통합 렌더링)에서 명시적으로 요구되는 전제조건을 몰래 깨고 있었던 것. 논문이 실제로 쓰는 흐름을 그대로 따라가지 않고 중간에 "이 정도면 되겠지"로 넘어갔다면 발견하지 못했을 문제 — 파이프라인을 순서대로, 임의로 생략하지 않고 실행한다는 원칙이 실제로 버그를 잡아낸 사례.

---

CARI4D BEHAVE 재현 기록 · `prep/glb2obj.py` 텍스처 익스포트 버그 수정 · Stage 4→5 연결 지점에서 발견
