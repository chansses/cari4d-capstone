"""Print storage layout of one render h5: dtype/chunking of a blob, and the file offsets of one training clip's 97 blobs
(to check whether a clip is scattered). Usage: h5_layout.py FILE.h5"""
import sys, re, h5py, numpy as np
f = h5py.File(sys.argv[1], 'r'); keys = list(f.keys())
k0 = next(k for k in keys if k.endswith('_input')); d = f[k0]
print('example', k0, d.dtype, d.shape, 'chunks', d.chunks, 'nbytes', d.id.get_storage_size())
kid = re.search(r'_k(\d+)_input$', k0).group(1)
inp = sorted(k for k in keys if k.endswith(f'_k{kid}_input'))[1000:1096]
offs = [(f[k].id.get_offset(), f[k].id.get_storage_size()) for k in inp]
o = np.array([a for a, _ in offs], dtype=np.int64); s = np.array([b for _, b in offs])
print('clip span %.2f GB for %.1f MB of data; median gap between consecutive frames %.1f MB'
      % ((o.max() - o.min()) / 1e9, s.sum() / 1e6, np.median(np.diff(o)) / 1e6))
