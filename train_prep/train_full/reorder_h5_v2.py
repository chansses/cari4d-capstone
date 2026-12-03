"""Same output as reorder_h5.py (same keys, byte-identical values, kinect-major / input-then-perturb / frame order),
but reads the source in its physical file-offset order (forward-only) one kinect at a time and buffers that kinect's
blobs in RAM, instead of reading in sorted-key order (= random NFS reads; v1 hit 2 h for 13 GB). Verifies every value.
Usage: reorder_h5_v2.py SRC.h5 DST.h5"""
import sys, re, os, h5py, numpy as np, time
src, dst = sys.argv[1], sys.argv[2]
t0 = time.time()
def kinfo(k):
    m = re.match(r'^(.*)_k(\d+)_(input|perturb_\d+)$', k)
    return None if m is None else (int(m.group(2)), 0 if m.group(3) == 'input' else 1, m.group(1))
def read_physical(f, ks):
    ks = sorted(ks, key=lambda k: f[k].id.get_offset() or 0)
    return {k: f[k][()] for k in ks}
with h5py.File(src, 'r') as f:
    keys = list(f.keys())
    other = [k for k in keys if kinfo(k) is None]
    rest = [k for k in keys if kinfo(k) is not None]
    kids = sorted({kinfo(k)[0] for k in rest})
    tmp = dst + '.tmp'
    with h5py.File(tmp, 'w') as g:
        groups = [other] + [sorted((k for k in rest if kinfo(k)[0] == kid), key=kinfo) for kid in kids]
        for ks in groups:
            buf = read_physical(f, ks)
            for k in ks:
                g.create_dataset(k, data=buf[k], dtype=f[k].dtype)
            print(f'  wrote {len(ks)} keys, {time.time()-t0:.0f}s', flush=True)
            del buf
    with h5py.File(tmp, 'r') as g:
        assert sorted(g.keys()) == sorted(keys)
        for ks in groups:
            a_all = read_physical(f, ks)
            for k in ks:
                a, b = a_all[k], g[k][()]
                assert (a == b) if np.ndim(a) == 0 else np.array_equal(a, b), k
            del a_all
os.rename(tmp, dst)
print(f'{os.path.basename(src)}: {len(keys)} keys reordered + verified identical in {time.time()-t0:.0f}s, '
      f'{os.path.getsize(src)/1e9:.2f} GB -> {os.path.getsize(dst)/1e9:.2f} GB')
