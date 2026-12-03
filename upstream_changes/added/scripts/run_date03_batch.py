#!/usr/bin/env python3
"""
Batch-drive scripts/demo_date03_postprocess.sh across many Date03 sequences,
spreading them over a fixed set of GPUs with a concurrency cap.

For each sequence this resolves:
  - kid: from splits/selected-views-map.json
  - the official Hunyuan3D mesh: globbed from data/behave-recon-meshes/behave-seqs/
and then launches demo_date03_postprocess.sh <seq> <kid> <mesh_align_obj> in the
background with CUDA_VISIBLE_DEVICES set, logging to
docs/progress_logs/run_logs/date03_batch/<seq>.log

Skips a sequence if its Step 6 output already exists (resumable across reruns),
or if the raw video/masks for that sequence haven't been extracted yet.

Usage:
  python scripts/run_date03_batch.py --split_file splits/selected-views-62seqs.json \
      --gpus 3,4,5,6,7 --max_parallel 5
  # or a specific subset:
  python scripts/run_date03_batch.py --seqs Date03_Sub03_stool_sit,Date03_Sub03_monitor_move --gpus 3,4

Does NOT launch anything by itself unless run - safe to read/review first.
"""
import argparse
import glob
import json
import os
import os.path as osp
import subprocess
import time

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def resolve_kid(seq, views_map):
    if seq not in views_map:
        return None
    return int(views_map[seq].lstrip('k'))


def resolve_mesh(seq):
    matches = sorted(glob.glob(osp.join(ROOT, 'data/behave-recon-meshes/behave-seqs', f'{seq}_t*_k*_rgba')))
    if not matches:
        return None
    mesh_dir = matches[0]
    mesh_obj = osp.join(mesh_dir, osp.basename(mesh_dir) + '_align.obj')
    return mesh_obj if osp.isfile(mesh_obj) else None


PIPELINE_SCRIPT_MARKERS = (
    'pack_behave_masks.py', 'unidepth_behave.py', 'run_nlf_sepK.py',
    'align_nlf2unidepth.py', 'fp_hy3d_2dir.py', 'run_horefine.py', 'opt_refineout.py',
)


def externally_busy_gpus():
    """GPU ids (as CUDA_VISIBLE_DEVICES strings) actually in use by our pipeline
    scripts right now, found by scanning /proc/<pid>/{cmdline,environ} directly.

    NOT using nvidia-smi's per-GPU memory here: nvidia-smi enumerates GPUs in
    PCI bus order by default, while CUDA_VISIBLE_DEVICES indexes them in CUDA's
    own (possibly different) enumeration order when CUDA_DEVICE_ORDER isn't set
    to PCI_BUS_ID - the two orderings silently disagreeing caused this driver to
    double-book GPUs 3/4/5 once already. Reading each live process's own
    CUDA_VISIBLE_DEVICES avoids that ambiguity entirely.
    """
    busy = set()
    for pid_dir in glob.glob('/proc/[0-9]*'):
        try:
            with open(osp.join(pid_dir, 'cmdline'), 'rb') as f:
                cmdline = f.read().decode(errors='ignore')
            if not any(marker in cmdline for marker in PIPELINE_SCRIPT_MARKERS):
                continue
            with open(osp.join(pid_dir, 'environ'), 'rb') as f:
                environ = f.read().decode(errors='ignore')
            for entry in environ.split('\0'):
                if entry.startswith('CUDA_VISIBLE_DEVICES='):
                    busy.add(entry.split('=', 1)[1].strip())
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue  # process exited mid-scan, or not ours to read
    return busy


def wait_for_free_gpu(gpus, busy_gpus, poll_s=15):
    """Block until one of `gpus` is neither in our own `busy_gpus` set (jobs
    this driver itself launched) nor actually running a pipeline script per
    externally_busy_gpus(), then return it."""
    while True:
        ext_busy = externally_busy_gpus()
        for g in gpus:
            if g in busy_gpus or g in ext_busy:
                continue
            return g
        time.sleep(poll_s)


def already_done(seq):
    pth = osp.join(ROOT, 'output/opt', f'cari4d-release+step031397_{seq}_postproc-hy3d3-{seq}_postproc', f'{seq}.pth')
    return osp.isfile(pth)


def raw_data_ready(seq):
    masks_ok = osp.isdir(osp.join(ROOT, 'data/behave_date03_fresh/masks_raw', seq))
    has_any_video = bool(glob.glob(osp.join(ROOT, 'data/behave_date03_fresh/videos', f'{seq}.*.color.mp4')))
    return masks_ok and has_any_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split_file', default='splits/selected-views-62seqs.json',
                     help='JSON with a "test" list; ignored if --seqs is given')
    ap.add_argument('--seqs', default=None, help='comma-separated explicit sequence list, overrides --split_file')
    ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7', help='comma-separated GPU ids to cycle through')
    ap.add_argument('--max_parallel', type=int, default=4, help='max concurrent sequences (<= number of gpus given)')
    ap.add_argument('--dry_run', action='store_true', help='only print what would be launched, do not run anything')
    args = ap.parse_args()

    if args.seqs:
        seqs = [s.strip() for s in args.seqs.split(',') if s.strip()]
    else:
        seqs = json.load(open(osp.join(ROOT, args.split_file)))['test']

    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    max_parallel = min(args.max_parallel, len(gpus))

    views_map = json.load(open(osp.join(ROOT, 'splits/selected-views-map.json')))

    log_dir = osp.join(ROOT, 'docs/progress_logs/run_logs/date03_batch')
    os.makedirs(log_dir, exist_ok=True)

    todo = []
    for seq in seqs:
        if already_done(seq):
            print(f'[skip] {seq}: already has a Step 6 output')
            continue
        kid = resolve_kid(seq, views_map)
        if kid is None:
            print(f'[skip] {seq}: no entry in selected-views-map.json')
            continue
        mesh_obj = resolve_mesh(seq)
        if mesh_obj is None:
            print(f'[skip] {seq}: no official Hunyuan3D mesh found under data/behave-recon-meshes/')
            continue
        if not raw_data_ready(seq):
            print(f'[skip] {seq}: raw masks/video not extracted yet under data/behave_date03_fresh/')
            continue
        todo.append((seq, kid, mesh_obj))

    print(f'\n{len(todo)} sequence(s) queued, max {max_parallel} in parallel across GPUs {gpus}\n')

    if args.dry_run:
        for seq, kid, mesh_obj in todo:
            print(f'  would run: {seq} kid={kid} mesh={mesh_obj}')
        return

    running = []  # list of (proc, seq, log_path, gpu)
    for seq, kid, mesh_obj in todo:
        while len(running) >= max_parallel:
            running = [(p, s, l, g) for (p, s, l, g) in running if p.poll() is None]
            if len(running) >= max_parallel:
                time.sleep(10)

        busy_gpus = {g for (_, _, _, g) in running}
        gpu = wait_for_free_gpu(gpus, busy_gpus)
        log_path = osp.join(log_dir, f'{seq}.log')
        cmd = (
            f"export CUDA_VISIBLE_DEVICES={gpu}; cd {ROOT}; export PYTHONPATH=$(pwd); "
            f"bash scripts/demo_date03_postprocess.sh {seq} {kid} {mesh_obj}"
        )
        print(f'[launch] {seq} on GPU {gpu} -> {log_path}')
        with open(log_path, 'w') as logf:
            proc = subprocess.Popen(['bash', '-lc', cmd], stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        running.append((proc, seq, log_path, gpu))
        time.sleep(15)  # give nvidia-smi time to reflect the new process's memory use before picking the next gpu

    print('\nAll queued sequences launched. Waiting for the rest to finish...')
    for proc, seq, log_path, gpu in running:
        proc.wait()
        print(f'[done] {seq} (see {log_path})')


if __name__ == '__main__':
    main()
