#!/bin/bash
#SBATCH -J inspect_mask
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/inspect_mask_%j.out
# CPU, read-only: object-mask pixel counts at the start of one camera + training exclusion counts per camera.
SEQ=$1; K=$2
source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh
run_sif my "python - <<'PY' 2>&1 | grep -v -i warn
import json, collections
from behave_data.behave_video import load_masks
import h5py
seq, k = '$SEQ', $K
f = h5py.File(f'data/behave_train_fresh/masks_h5/{seq}_masks_k{k}.h5', 'r')
times = sorted({kk.split('-')[0] for kk in f.keys()})
print('mask entries', len(f.keys()), 'times', len(times), 'first', times[:3])
first_vis = None
for i, t in enumerate(times[:400]):
    mh, mo = load_masks(seq, t, k, f)
    n = 0 if mo is None else int((mo > 127).sum())
    if i < 10 or (first_vis is None and n > 0): print(i, t, 'obj pixels', n)
    if first_vis is None and n > 0: first_vis = (i, t)
print('first frame with object pixels:', first_vis)
ex = json.load(open('splits/behave-30fps-exclude.json'))['frames']
c = collections.Counter(x.split('/')[2] for x in ex if x.startswith(seq + '/'))
print('excluded frames per camera:', dict(c))
PY"
step_end $?
