"""Same output as reorder_h5_v2.py (same keys, byte-identical values, kinect-major / input-then-perturb / frame order;
source read in physical-offset order one kinect at a time). Verification is cheaper: a blake2b hash of every source
value is kept while copying, then the closed DST is reopened and every value is re-read and its hash compared
(v2 re-read the whole source a second time). Also checks dtype/shape per key. Skips if DST already exists.
Usage: reorder_h5_v3.py SRC.h5 DST.h5"""
import sys, re, os, h5py, numpy as np, time, hashlib
src, dst = sys.argv[1], sys.argv[2]
if os.path.exists(dst):
    print(f'{os.path.basename(dst)} exists, skip'); sys.exit(0)
t0 = time.time()
def kinfo(k):
    m = re.match(r'^(.*)_k(\d+)_(input|perturb_\d+)$', k)
    return None if m is None else (int(m.group(2)), 0 if m.group(3) == 'input' else 1, m.group(1))
def h(a):
    return hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=16).hexdigest()
ref = {}
with h5py.File(src, 'r') as f:
    keys = list(f.keys())
    other = [k for k in keys if kinfo(k) is None]
    rest = [k for k in keys if kinfo(k) is not None]
    kids = sorted({kinfo(k)[0] for k in rest})
    groups = [other] + [sorted((k for k in rest if kinfo(k)[0] == kid), key=kinfo) for kid in kids]
    assert sum(map(len, groups)) == len(keys)
    tmp = dst + '.tmp'
    with h5py.File(tmp, 'w') as g:
        for ks in groups:
            buf = {k: f[k][()] for k in sorted(ks, key=lambda k: f[k].id.get_offset() or 0)}
            for k in ks:
                g.create_dataset(k, data=buf[k], dtype=f[k].dtype)
                ref[k] = (f[k].dtype, f[k].shape, h(buf[k]))
            del buf
            print(f'  wrote {len(ks)} keys, {time.time()-t0:.0f}s', flush=True)
with h5py.File(tmp, 'r') as g:
    assert sorted(g.keys()) == sorted(keys)
    for k in g.keys():
        d = g[k]; assert (d.dtype, d.shape, h(d[()])) == ref[k], k
os.rename(tmp, dst)
print(f'{os.path.basename(src)}: {len(keys)} keys reordered + verified identical in {time.time()-t0:.0f}s, '
      f'{os.path.getsize(src)/1e9:.2f} GB -> {os.path.getsize(dst)/1e9:.2f} GB', flush=True)
