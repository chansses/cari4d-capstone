"""Time cold reads of N random training clips (96 consecutive '_input' blobs of one kinect + first frame's perturb blob)
from ONE render h5, the way VideoDataset.get_item reads them. Usage: time_clip_file.py FILE.h5 SEED N"""
import sys, time, random, re, numpy as np, h5py
fn, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = time.time(); f = h5py.File(fn, 'r'); keys = list(f.keys()); topen = time.time() - t
rnd = random.Random(seed); ts = []
for _ in range(n):
    kid = rnd.choice(sorted({re.search(r'_k(\d+)_input$', k).group(1) for k in keys if k.endswith('_input')}))
    inp = sorted(k for k in keys if k.endswith(f'_k{kid}_input'))
    i = rnd.randrange(0, len(inp) - 96); clip = inp[i:i + 96]; rk = clip[0].replace('_input', '_perturb_0')
    t = time.time(); _ = [f[k][()] for k in clip]; _ = f[rk][()] if rk in f else None; ts.append(time.time() - t)
print(f'{fn.split("/")[-2]}/{fn.split("/")[-1]}: open+keys {topen:.1f}s | clip cold read mean {np.mean(ts):.2f}s median {np.median(ts):.2f}s ({n} clips)')
