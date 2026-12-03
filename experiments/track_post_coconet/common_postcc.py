"""Shared paths for the post-CoCoNet Track1+2 experiment (FP -> CoCoNet -> Track1+2 -> Step6)."""
import os.path as osp
REPO = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
HERE = osp.join(REPO, 'experiments/track_post_coconet')
TRACK = osp.join(REPO, 'experiments/track1_track2_reproduction')
SEQS = ['Date03_Sub03_chairblack_lift', 'Date03_Sub04_chairwood_lift', 'Date03_Sub03_tablesquare_lift',
        'Date03_Sub04_monitor_move', 'Date03_Sub05_suitcase', 'Date03_Sub05_yogamat']


def step5_pth(seq):
    """Baseline Step5 (run_horefine.py, public checkpoint) output used by the baseline Step6 run."""
    if seq == 'Date03_Sub03_chairblack_lift':
        return osp.join(REPO, 'output/coconet/cari4d-release+step031397_chairblack_lift_fresh/Date03_Sub03_chairblack_lift.pth')
    return osp.join(REPO, f'output/coconet/cari4d-release+step031397_{seq}_postproc/{seq}.pth')


def segments_json(seq):
    return osp.join(TRACK, f'fp_occlusion_interp/data/{seq}_segments.json')
