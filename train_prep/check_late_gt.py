"""List subset-56 sequences whose GT pack starts later than t0003.5 (read-only). Run from repo root."""
import json, os.path as osp, joblib
seqs = json.load(open('splits/behave-train-subset56.json'))
seqs = seqs['train'] if isinstance(seqs, dict) else seqs
late = []
for s in seqs:
    s = s.split('/')[0]
    pk = f'data/behave_train_fresh/packed/{s}_GT-packed.pkl'
    if not osp.isfile(pk): print('no pack', s); continue
    fr = joblib.load(pk)['frames']
    if float(fr[0][1:]) > 3.5: late.append(s); print('LATE', s, fr[0], fr[-1], len(fr))
print('total', len(seqs), 'late', len(late), late)
