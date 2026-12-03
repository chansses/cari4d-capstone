import re, glob, sys, collections, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import FancyBboxPatch

out = sys.argv[1]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
C_BASE, C_T12, C_LT = "#2a78d6", "#eb6834", "#1f9e6e"

# ---------- 1. loss curves (3 runs) ----------
pat = re.compile(r"^step (\d+) .*tot: ([0-9.]+)")
def parse(files):
    final = {}
    for f in files:
        d = collections.defaultdict(list)
        for line in open(f, errors="ignore"):
            m = pat.match(line)
            if m and float(m.group(2)) > 0:
                d[int(m.group(1))].append(float(m.group(2)))
        for k, v in d.items(): final[k] = np.median(v)   # median over rank lines (robust to single-rank spikes)
    s = np.array(sorted(final)); return s, np.array([final[k] for k in s])
def smooth(s, v, w=1000):
    c = np.convolve(v, np.ones(w)/w, mode="valid"); return s[w-1:], c
base_files = sorted(glob.glob("/ceph_data/chanse0727/slurm_logs/train_prep/train_full/logs/train_v*_*.raw.log"),
                    key=lambda p: int(re.search(r"_(\d+)\.raw", p).group(1)))
runs = [(base_files, "Baseline (original FP)", C_BASE),
        (["/ceph_data/chanse0727/slurm_logs/train_prep/track12_render/logs/train_118190.raw.log"], "Exp.1  Track1+2 data", C_T12),
        (["/ceph_data/chanse0727/repos/CARI4D/experiments/loss_terms/full/logs/train_123111.raw.log"], "Exp.2  temporal/contact loss terms", C_LT)]
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
table = []
for files, name, col in runs:
    s, v = parse(files); xs, ys = smooth(s, v)
    ax.plot(xs, ys, color=col, lw=2, label=name)
    ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    row = [name]
    for st in [1000, 5000, 10000, 20000, 31000]:
        m = (s >= st-200) & (s < st+200); row.append(f"{np.median(v[m]):.3f}" if m.any() else "-")
    table.append(row)
ax.set_yscale("log"); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks([0.2, 0.3, 0.5, 1.0, 1.5]); ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlim(0, 32500)
ax.set_xlabel("optimizer step", color=MUTED); ax.set_ylabel("training loss (base terms, 1000-step moving avg, log)", color=MUTED)
ax.grid(True, which="major", color=GRID, lw=0.6); [ax.spines[k].set_visible(False) for k in ("top", "right")]
ax.legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(f"{out}/fig_loss3.png"); plt.close(fig)
with open(f"{out}/loss3_table.txt", "w") as f:
    f.write("run | 1k | 5k | 10k | 20k | 31k (median of per-step median tot, +-200 step)\n")
    for r in table: f.write(" | ".join(r) + "\n")

# ---------- 2. results: % change vs baseline ----------
metrics = [("CD-human", 7.76, 7.75, 8.01), ("CD-object", 12.23, 12.25, 12.14), ("CD-combined", 9.28, 9.30, 9.37),
           ("Obj. rotation err", 31.19, 32.31, 31.61), ("Obj. translation err", 10.62, 10.51, 10.84),
           ("Human v2v", 8.49, 8.42, 8.68), ("Acc obj. transl.", 1.074, 1.048, 0.975), ("Jitter obj. transl.", 1.477, 1.412, 1.330),
           ("Acc obj. rotation", 27.96, 27.16, 26.58), ("Jitter obj. rotation", 46.82, 45.33, 44.42),
           ("Acc human joints", 1.234, 1.222, 1.205), ("Jitter human joints", 1.875, 1.851, 1.824)]
names = [m[0] for m in metrics][::-1]
d1 = np.array([(m[2]-m[1])/m[1]*100 for m in metrics])[::-1]
d2 = np.array([(m[3]-m[1])/m[1]*100 for m in metrics])[::-1]
y = np.arange(len(names)); h = 0.38
fig, ax = plt.subplots(figsize=(8.5, 5.6), dpi=150)
ax.barh(y+h/2, d1, h, color=C_T12, label="Exp.1  Track1+2 data")
ax.barh(y-h/2, d2, h, color=C_LT, label="Exp.2  loss terms")
for yy, v in zip(y+h/2, d1): ax.text(v + (0.25 if v >= 0 else -0.25), yy, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=7, color=INK)
for yy, v in zip(y-h/2, d2): ax.text(v + (0.25 if v >= 0 else -0.25), yy, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=7, color=INK)
ax.axvline(0, color=INK, lw=0.8); ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.5)
ax.axhspan(-0.5, 5.5, color="#f4f3ef", zorder=-1)
ax.text(-12.4, 5.2, "smoothness", fontsize=8, color=MUTED, va="top"); ax.text(-12.4, 11.2, "accuracy", fontsize=8, color=MUTED, va="top")
ax.set_xlim(-12.5, 6.5)
ax.set_xlabel("change vs. baseline (%)   <- better  |  worse ->   (all metrics: lower is better)", color=MUTED)
ax.grid(True, axis="x", color=GRID, lw=0.6); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig(f"{out}/fig_results.png"); plt.close(fig)

# ---------- 3. pipeline diagram ----------
fig, ax = plt.subplots(figsize=(10, 3.9), dpi=150); ax.set_xlim(0, 10); ax.set_ylim(0, 3.9); ax.axis("off")
def box(x, y, w, hh, txt, fc, ec, fs=8.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x+w/2, y+hh/2, txt, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal")
def arrow(x0, y0, x1, y1, col=MUTED):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
ax.text(0.05, 3.7, "Inference (per sequence, CARI4D paper Sec.3)", fontsize=9, color=INK, fontweight="bold")
stages = ["RGB video\n+ masks", "UniDepth\n(metric depth)", "NLF\n(SMPL-H human)", "Hunyuan3D\nobject mesh\n+ scale", "FoundationPose\n(6D object pose)", "CoCoNet\n(joint refine)", "Contact-aware\noptimization"]
xs = np.linspace(0.05, 8.65, len(stages)); w = 1.25
for i, (x, t) in enumerate(zip(xs, stages)):
    hl = t.startswith("CoCoNet")
    box(x, 2.45, w, 1.0, t, "#fde8dc" if hl else "#eef4fc", C_T12 if hl else C_BASE, bold=hl)
    if i: arrow(xs[i-1]+w, 2.95, x, 2.95)
ax.text(0.05, 1.95, "Training / experiments (this project)", fontsize=9, color=INK, fontweight="bold")
box(0.05, 0.1, 2.3, 1.6, "BEHAVE 56 train seqs\nsame Steps 1-5 prep\n(54,740 clips, ~1.5 TB)", "#f4f3ef", MUTED)
mid = [(1.18, "Baseline CoCoNet  (original FP input, paper losses)", "#eef4fc", C_BASE),
       (0.64, "Exp.1  Track1+2-cleaned FP input, paper losses", "#fde8dc", C_T12),
       (0.10, "Exp.2  original FP input, + rvelo / tvelo / hoi / hoi-v losses", "#e3f4ec", C_LT)]
for yy, t, fc, ec in mid:
    box(3.0, yy, 4.4, 0.46, t, fc, ec, fs=7.8)
    arrow(2.35, 0.9, 3.0, yy+0.23); arrow(7.4, yy+0.23, 7.95, 0.9)
ax.text(5.2, 1.75, "each 31.25k steps, RTX 3090 x4, same 56 seqs", ha="center", fontsize=7.5, color=MUTED)
box(7.95, 0.1, 2.0, 1.6, "Eval: BEHAVE Date03\n61 seqs, Steps 5+6\n(original FP)\nCD + acc/jitter", "#f4f3ef", MUTED)
arrow(xs[5]+w/2, 2.45, 5.2, 1.95, C_T12)
fig.tight_layout(); fig.savefig(f"{out}/fig_pipeline.png"); plt.close(fig)

# ---------- 4. timeline ----------
import datetime as dt
items = [("Inference reproduction (Date03, 62 seqs)", "2026-08-14", "2026-09-29", C_BASE),
         ("Training data prep (56 seqs, auto runner)", "2026-09-29", "2026-10-12", C_BASE),
         ("Baseline training (31.25k steps)", "2026-10-12", "2026-10-20", C_BASE),
         ("Baseline eval (61 seqs)", "2026-10-23", "2026-10-24", C_BASE),
         ("Exp.1 Track1+2 data + render h5", "2026-10-23", "2026-11-01", C_T12),
         ("Exp.1 retraining", "2026-11-01", "2026-11-05", C_T12),
         ("Exp.1 eval + loss-spike analysis", "2026-11-06", "2026-11-12", C_T12),
         ("Exp.2 loss-term design / checks", "2026-11-12", "2026-11-16", C_LT),
         ("Exp.2 training", "2026-11-16", "2026-11-20", C_LT),
         ("Exp.2 eval + comparison", "2026-11-24", "2026-11-25", C_LT)]
fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
for i, (n, a, b, c) in enumerate(items[::-1]):
    a, b = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    ax.barh(i, max((b-a).days, 1), left=matplotlib.dates.date2num(a), color=c, height=0.6)
ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items[::-1]], fontsize=8)
ax.xaxis_date(); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
ax.grid(True, axis="x", color=GRID, lw=0.6); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]
fig.tight_layout(); fig.savefig(f"{out}/fig_timeline.png"); plt.close(fig)
print("done", os.listdir(out)); print(open(f"{out}/loss3_table.txt").read())
