# Shared settings for the per-sequence training-data pipeline (sourced by every step sbatch).
REPO=/ceph_data/chanse0727/repos/CARI4D
TD=/data/chanse0727/ceph_moved/CARI4D_data/behave_train_fresh   # real path of data/behave_train_fresh
TP=/ceph_data/chanse0727/slurm_logs/train_prep
L=$TP/logs/pipeline
# run_sif <conda env> <command string>   (runs from repo root inside the container; T=data/behave_train_fresh)
run_sif() {
  singularity exec --nv \
    --bind /ceph_data/chanse0727:/ceph_data/chanse0727 \
    --bind /data/chanse0727:/data/chanse0727 \
    --bind $REPO:/mnt/user2/chanse0727/chanse/CARI4D \
    --bind $TMPDIR:/tmp \
    --pwd /mnt/user2/chanse0727/chanse/CARI4D \
    --env PYTHONPATH=/mnt/user2/chanse0727/chanse/CARI4D \
    --env HF_HOME=/ceph_data/chanse0727/hf_cache \
    --env TORCH_HOME=/ceph_data/chanse0727/torch_cache \
    --env XDG_CACHE_HOME=/ceph_data/chanse0727/home_cache/.cache \
    --env WARP_CACHE_PATH=/ceph_data/chanse0727/warp_cache \
    --env TORCH_EXTENSIONS_DIR=/ceph_data/chanse0727/torch_ext_cache/$1 \
    --env TORCH_CUDA_ARCH_LIST=8.6 --env HF_HUB_OFFLINE=1 --env PYTHONUNBUFFERED=1 --env TMPDIR=$TMPDIR \
    /ceph_data/chanse0727/cari4d.sif bash -c "source /opt/conda/etc/profile.d/conda.sh; conda activate $1; T=data/behave_train_fresh; $2"
}
# per-job temp dir on Ceph (node-local /tmp filled up on aurora-g1 -> heredoc failed); removed in step_end
export TMPDIR=/ceph_data/chanse0727/job_tmp/${SLURM_JOB_ID:-$$}; mkdir -p $TMPDIR
step_start() { echo "== $SLURM_JOB_NAME seq $SEQ host $(hostname) start $(date +%s) $(date)"; }
step_end() { rm -rf "$TMPDIR"; echo "== done rc=$1 $(date +%s) $(date)"; exit $1; }
