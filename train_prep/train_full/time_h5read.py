"""CPU-only: time reading one training clip the way VideoDataset.get_item does it: 96 consecutive per-frame
'{seq}+{frame}_k{kid}_input' pickled blobs + the first frame's '_perturb_0' render blob, from the render h5 on NFS.
Cold read first, then the same clip again (warm, page cache)."""
import sys, time, random, glob, pickle
import numpy as np, h5py
root, clip_len = sys.argv[1], int(sys.argv[2])
files = sorted(glob.glob(f'{root}/*_render.h5'))
random.seed(1); cold, warm, nbytes, topen = [], [], [], []
for fn in random.sample(files, 8):
    t = time.time(); f = h5py.File(fn, 'r'); keys = list(f.keys()); topen.append(time.time() - t)
    kid = random.choice(sorted({k.split('_k')[-1].split('_')[0] for k in keys if k.endswith('_input')}))
    inp = sorted(k for k in keys if k.endswith(f'_k{kid}_input'))
    for _ in range(3):
        i = random.randrange(0, len(inp) - clip_len); clip = inp[i:i + clip_len]
        rk = clip[0].replace('_input', '_perturb_0')
        for lst in (cold, warm):
            t = time.time(); blobs = [f[k][()] for k in clip] + ([f[rk][()]] if rk in f else [])
            _ = [pickle.loads(b) for b in blobs]; lst.append(time.time() - t)
        nbytes.append(sum(len(b) for b in blobs))
    f.close()
print(f'H5 open+list keys: mean {np.mean(topen):.1f}s ({len(keys)} keys in last file)')
print(f'CLIP READ ({clip_len} frames): cold mean {np.mean(cold):.2f}s median {np.median(cold):.2f}s max {np.max(cold):.2f}s | warm mean {np.mean(warm):.2f}s | {np.mean(nbytes)/1e6:.0f} MB/clip')
