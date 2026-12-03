#!/bin/bash
#SBATCH -J p9_verify
#SBATCH -p batch_ugrad
#SBATCH --qos qos_chanse0727_2026_2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o /ceph_data/chanse0727/slurm_logs/train_prep/logs/pipeline/%x_%j.out
# CPU, read-only: render h5 key count vs FP frames, FP accuracy vs GT, first-frame/flip grouping, sizes. Deletes nothing.
SEQ=$1; source /ceph_data/chanse0727/slurm_logs/train_prep/pipeline/common.sh; step_start
run_sif my "python - <<'PY' 2>&1 | grep -v -i warn
import h5py, joblib
seq='$SEQ'; fp=joblib.load(f'data/behave_train_fresh/fp/{seq}_all.pkl'); n=len(fp['frames'])
f=h5py.File(f'data/behave_train_fresh/render/{seq}_render.h5','r'); ks=list(f.keys())
pert=sum(k.endswith('_perturb_0') for k in ks); inp=sum(k.endswith('_input') for k in ks); w=sum(k.endswith('_w2c') for k in ks)
print(f'RENDER_CHECK frames {n} perturb {pert} input {inp} w2c {w} expected {4*n} each ->', 'OK' if pert==inp==4*n and w==1 else 'MISMATCH')
PY
python $TP/check_fp_vs_gt.py $SEQ \$T/fp - \$T/packed data/behave_date02_fresh/calibs /data/chanse0727/ceph_moved/CARI4D_data/behave_gt_objects/objects 2>&1 | grep -v -i warn | grep -v 'symm-aware'
python $TP/check_fp_firstframe.py $SEQ \$T/fp \$T/packed data/behave_date02_fresh/calibs 2>&1 | grep -v -i warn"
echo "== sizes (this sequence)"; for d in render fp nlf-smplh-gender-sepK nlf-smplh-gender-sepK-2unidepth-aligned packed unidepth unidepth-aligned videos masks_h5; do echo "$d $(du -ch $TD/$d/${SEQ}* 2>/dev/null | tail -1 | cut -f1)"; done; echo "masks_raw $(du -sh $TD/masks_raw/$SEQ | cut -f1)"
grep -q "RENDER_CHECK.*OK" $L/p9_verify_${SLURM_JOB_ID}.out; step_end $?
