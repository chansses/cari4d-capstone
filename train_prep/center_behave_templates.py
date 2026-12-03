"""Write centered copies of the BEHAVE GT object templates (originals untouched).

Why: fp_behave.py:165 loads the BEHAVE template as-is, assuming it "should have already been centered at
origin", but the official templates are not (backpack.obj vertex mean is 1.18 m off origin). GT obj_angles/
obj_trans assume the centered template, so FP and dists_h2o (render_dmap_human.py) put the object in the
wrong place with the raw files.
Center convention = BEHAVE's own (behave_data/utils.py): c = vertex mean of the simplified template _mesh_template[obj]
(_mesh_template + load_scan_centered), subtracted from the original .obj too (load_templates_all).

.obj: only the xyz of 'v' lines is rewritten (text edit, keeps vn/vt/f/mtl/vertex colors byte-identical).
.ply: vertices shifted with trimesh, re-exported in the same (binary) encoding. Other files copied.

Usage: python center_behave_templates.py <src objects dir> <dst dir>
"""
import os, os.path as osp, shutil, sys
import numpy as np
import trimesh
from behave_data.utils import _mesh_template  # authors' simplified-template filename per object

src, dst = sys.argv[1], sys.argv[2]
assert not osp.exists(dst), f'{dst} already exists'
objs = sorted(d for d in os.listdir(src) if osp.isdir(osp.join(src, d)))
print(f'{len(objs)} objects')

for obj in objs:
    s, d = osp.join(src, obj), osp.join(dst, obj)
    os.makedirs(d)
    simp = osp.join(src, _mesh_template[obj])  # e.g. chairblack_f2500.ply, monitor_closed_f1000.ply
    c = np.mean(trimesh.load(simp, process=False).vertices, 0)
    for f in sorted(os.listdir(s)):
        fs, fd = osp.join(s, f), osp.join(d, f)
        if f.endswith('.obj'):
            n_v = 0
            with open(fs) as fin, open(fd, 'w') as fout:
                for line in fin:
                    if line.startswith('v '):
                        p = line.split()
                        xyz = np.array(p[1:4], dtype=np.float64) - c
                        line = 'v ' + ' '.join(f'{x:.6f}' for x in xyz) + (' ' + ' '.join(p[4:]) if len(p) > 4 else '') + '\n'
                        n_v += 1
                    fout.write(line)
            # check: every non-'v' line identical, vertex count unchanged
            a = [l for l in open(fs) if not l.startswith('v ')]
            b = [l for l in open(fd) if not l.startswith('v ')]
            assert a == b, f'{fd}: non-vertex lines changed'
            m0, m1 = trimesh.load(fs, process=False), trimesh.load(fd, process=False)
            assert len(m0.vertices) == len(m1.vertices) and len(m0.faces) == len(m1.faces), fd
            assert np.allclose(m1.vertices, m0.vertices - c, atol=2e-6), f'{fd}: shift mismatch'
            print(f'  {obj}/{f}: {n_v} v lines shifted')
        elif f.endswith('.ply'):
            m = trimesh.load(fs, process=False)
            nv, nf = len(m.vertices), len(m.faces)
            m.vertices = m.vertices - c
            enc = 'ascii' if b'format ascii' in open(fs, 'rb').read(200) else 'binary'
            m.export(fd, encoding=enc)
            m1 = trimesh.load(fd, process=False)
            assert len(m1.vertices) == nv and len(m1.faces) == nf, fd
            print(f'  {obj}/{f}: {enc}, mean after {np.abs(m1.vertices.mean(0)).max():.2e}')
        else:
            shutil.copy2(fs, fd)
    after = np.mean(trimesh.load(osp.join(dst, _mesh_template[obj]), process=False).vertices, 0)
    assert np.abs(after).max() < 1e-6, f'{obj}: simplified template not centered after: {after}'
    print(f'{obj:16s} center {np.round(c, 4)} (|c|={np.linalg.norm(c):.3f} m) from {osp.basename(_mesh_template[obj])} -> mean ~0 OK')
print('all done')
