"""Make the newest checkpoint in an exp dir CPU-only (same values), so trainer.py's torch.load(ckpt) without map_location
does not put a copy of it on cuda:0 in every DDP rank (-> OOM on GPU 0 when resuming with 4 GPUs, seen 10/12).
Original kept as <name>.pth.orig (trainer globs *.pth only). Atomic: write tmp, rename. No-op if already CPU-only."""
import sys, os, glob, torch
exp = sys.argv[1]
files = sorted(glob.glob(os.path.join(exp, '*.pth')))
if not files: print('no ckpt, nothing to do'); sys.exit(0)
fn = files[-1]
ck = torch.load(fn, map_location='cpu', weights_only=False)
import zipfile
with zipfile.ZipFile(fn) as z:
    pk = [n for n in z.namelist() if n.endswith('data.pkl')][0]
    cuda_saved = b'cuda:' in z.read(pk)
print(f'{fn}: saved with cuda storages = {cuda_saved}, step = {ck.get("step")}')
if not cuda_saved: print('already CPU-only, nothing to do'); sys.exit(0)
tmp = fn + '.tmp'
torch.save(ck, tmp)
os.rename(fn, fn + '.orig'); os.rename(tmp, fn)
chk = torch.load(fn, map_location='cpu', weights_only=False)
a, b = ck['model'], chk['model']
assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), 'mismatch after re-save'
with zipfile.ZipFile(fn) as z:
    print('cuda: left in pickle after convert:', b'cuda:' in z.read([n for n in z.namelist() if n.endswith('data.pkl')][0]))
print(f'converted to CPU-only: {fn} (original kept as {fn}.orig), model tensors identical: {len(a)}')
