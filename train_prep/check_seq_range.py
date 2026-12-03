"""Print frame ranges of GT pack, raw masks and video times for given sequences (read-only). Run from repo root."""
import sys, os, json, joblib
T = 'data/behave_train_fresh'
for seq in sys.argv[1:]:
    p = joblib.load(f'{T}/packed/{seq}_GT-packed.pkl')
    fr = p.get('frames', None)
    print(seq, 'packed keys:', sorted(p.keys())[:30])
    if fr is not None: print('  packed frames', len(fr), fr[0], '->', fr[-1])
    ms = sorted({f.split('-')[0] for f in os.listdir(f'{T}/masks_raw/{seq}') if f.endswith('person_mask.png')})
    print('  masks', len(ms), ms[0], '->', ms[-1])
    tj = json.load(open(f'{T}/videos/{seq}.0.time.json'))
    ts = tj if isinstance(tj, list) else tj.get('times', list(tj.values())[0] if tj else [])
    try: print('  video times k0', len(ts), ts[0], '->', ts[-1])
    except Exception as e: print('  time.json type', type(tj), str(tj)[:200])
