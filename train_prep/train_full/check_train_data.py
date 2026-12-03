"""Pre-training data check: build the training dataset exactly the way trainer.py does and verify every
split sequence actually made it in (VideoDataset silently skips seqs with a missing render h5 / NLF file),
then read the first / middle / last sample of every sequence through VideoDataset.__getitem__.

Run inside the container from the repo root with the SAME CLI args as the training command, e.g.
  python check_train_data.py config=learning/configs/cari4d-release.yml split_file=... render_root=... ...
"""
import sys, os, json, collections, traceback
sys.path.append(os.getcwd())
from learning.training.trainer import get_config      # the trainer's own config builder
from learning.datasets.video_data import VideoDataset  # the class get_dataset() uses for data_name=video-data

cfg = get_config()
assert cfg.data_name == 'video-data', cfg.data_name
split = json.load(open(cfg.split_file))
seqs = split['train']
print(f'split {cfg.split_file}: {len(seqs)} train seqs, val {split["test"]}')

ds = VideoDataset(cfg, seqs, 'train')
per_seq = collections.defaultdict(list)
for idx, sid in enumerate(ds.seq_indices):
    per_seq[ds.seqs[sid]].append(idx)
missing = [s for s in seqs if s not in per_seq]
print(f'\nDATASET: {len(ds)} examples from {len(per_seq)}/{len(seqs)} seqs')
for s in seqs:
    if s in per_seq:
        kids = collections.Counter(ds.kinect_inds[i] for i in per_seq[s]) if hasattr(ds, 'kinect_inds') and len(ds.kinect_inds) == len(ds) else {}
        print(f'  {s:36s} {len(per_seq[s]):5d} examples  per-kinect {dict(kids)}')
print(f'MISSING ({len(missing)}): {missing}')

bad = []
for s, inds in per_seq.items():
    for i in sorted({inds[0], inds[len(inds) // 2], inds[-1]}):
        try:
            item = ds[i]
            assert isinstance(item, dict) and len(item) > 0
        except Exception:
            bad.append((s, i))
            print(f'GETITEM FAILED {s} idx {i}\n{traceback.format_exc()}')
print(f'\nGETITEM: {3 * len(per_seq)} probes, {len(bad)} failed: {bad}')

val = VideoDataset(cfg, split['test'], 'val')
print(f'VAL: {len(val)} examples from {split["test"]}')
ok = not missing and not bad and len(val) > 0
print('RESULT', 'ALL OK' if ok else 'PROBLEMS FOUND')
sys.exit(0 if ok else 1)
