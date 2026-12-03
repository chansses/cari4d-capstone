"""Copy a render h5 with the SAME keys and byte-identical values, but written in an order that makes a training clip a
sequential read: for each kinect, all '{seq}+{frame}_k{kid}_input' blobs in frame order, then that kinect's
'_perturb_*' blobs; other keys first. (Original layout interleaves kinects and perturb renders, so a 96-frame clip is
~96 scattered ~1MB reads on NFS: ~13.5 s cold vs ~0.2 s for 100 MB sequential.)  Verifies every value after writing.
Usage: reorder_h5.py SRC.h5 DST.h5"""
import sys, re, os, h5py, numpy as np, time
src, dst = sys.argv[1], sys.argv[2]
t0 = time.time()
with h5py.File(src, 'r') as f:
    keys = list(f.keys())
    def kinfo(k):
        m = re.match(r'^(.*)_k(\d+)_(input|perturb_\d+)$', k)
        return None if m is None else (int(m.group(2)), 0 if m.group(3) == 'input' else 1, m.group(1))
    other = [k for k in keys if kinfo(k) is None]
    rest = sorted((k for k in keys if kinfo(k) is not None), key=lambda k: kinfo(k))
    assert len(other) + len(rest) == len(keys)
    tmp = dst + '.tmp'
    with h5py.File(tmp, 'w') as g:
        for k in other + rest:
            d = f[k]
            g.create_dataset(k, data=d[()], dtype=d.dtype)
    with h5py.File(tmp, 'r') as g:
        assert sorted(g.keys()) == sorted(keys)
        for k in keys:
            a, b = f[k][()], g[k][()]
            assert (a == b) if np.ndim(a) == 0 else np.array_equal(a, b), k
os.rename(tmp, dst)
print(f'{os.path.basename(src)}: {len(keys)} keys reordered + verified identical in {time.time()-t0:.0f}s, '
      f'{os.path.getsize(src)/1e9:.2f} GB -> {os.path.getsize(dst)/1e9:.2f} GB')
