"""Time VideoDataset.__getitem__ on random training samples (cold NFS reads) + print render h5 layout."""
import sys, os, time, random
sys.path.append(os.getcwd())
import numpy as np, h5py
from learning.training.trainer import get_config
from learning.datasets.video_data import VideoDataset
import json
cfg = get_config(); split = json.load(open(cfg.split_file))
ds = VideoDataset(cfg, split['train'], 'train')
f = h5py.File(os.path.join(cfg.render_root, f'{split["train"][0]}_render.h5'), 'r')
def show(name, obj):
    if isinstance(obj, h5py.Dataset): print(f'H5 {name} shape={obj.shape} dtype={obj.dtype} chunks={obj.chunks} compression={obj.compression}')
f.visititems(show)
random.seed(0); ts = []
for idx in random.sample(range(len(ds)), 30):
    t = time.time(); _ = ds[idx]; ts.append(time.time() - t)
print(f'GETITEM cold: mean {np.mean(ts):.2f}s median {np.median(ts):.2f}s max {np.max(ts):.2f}s')
