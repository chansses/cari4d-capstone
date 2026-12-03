#!/bin/bash
# Regenerate the merged NLF-2unidepth pkl for sequences that were missing one
# camera's alignment output (align_nlf2unidepth.py bug: silently dropped a
# failed kid while still claiming kids=[0,1,2,3] in metadata).
# Existing good per-kid files are skipped automatically; only the missing
# kid actually gets recomputed, then the merge is redone with --redo so the
# 'kids' metadata reflects the fixed code.
set -e
gpu=$1
shift
seqs=("$@")

source /opt/conda/etc/profile.d/conda.sh
conda activate my
export PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D
cd /mnt/user2/chanse0727/chanse/CARI4D
export CUDA_VISIBLE_DEVICES=${gpu}

masks_root=data/behave_date03_fresh/masks_h5
LOG=docs/progress_logs/run_logs/date03_missing_kid_align_fix.log
echo "=== [$(date)] missing-kid re-align fix, gpu=${gpu}, seqs=${seqs[*]} ===" > ${LOG}

for seq in "${seqs[@]}"; do
  kid=$(python -c "import json; print(json.load(open('splits/selected-views-map.json'))['${seq}'][1])")
  video=data/behave_date03_fresh/videos/${seq}.${kid}.color.mp4
  echo "=== [$(date)] re-align ${seq} (cam_id=${kid}) ===" >> ${LOG}
  python prep/align_nlf2unidepth.py --data_source behave -o data/behave_date03_fresh/nlf-smplh-gender-sepK-2unidepth \
    --masks_root ${masks_root} --nlf_path data/behave_date03_fresh/nlf-smplh-gender-sepK \
    --video ${video} --redo >> ${LOG} 2>&1
done

echo "=== [$(date)] ALL DONE missing-kid re-align ===" >> ${LOG}
echo DONE_REALIGN_FIX >> ${LOG}
