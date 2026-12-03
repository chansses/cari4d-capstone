"""Run prep/align_nlf2unidepth.py with SMPL-H betas fixed to 10, without editing repo code.

Problem: align_nlf2unidepth.py:94 builds BodyModel('smplh', ...) without num_betas. smplfitter 0.5.0 then uses
every beta in the model file (16 for SMPL-H), while run_nlf_sepK.py:42 uses num_betas=10 and the training
loader (learning/datasets/video_data.py:174-176, 206) concatenates GT betas (10) with NLF betas -> ValueError
when NLF betas are 16. The authors' training ran, so their aligned NLF had 10 betas.
Fix: default num_betas=10 when the caller leaves it unset (same as the NLF stage).

The script uses multiprocessing 'spawn' (align_nlf2unidepth.py:219): children re-import this file as
__mp_main__, so the patch below is applied in every process. The script body is exec'd in this module's
namespace so child_run pickles as __main__.child_run, and its __main__ block runs only in the parent.

Usage: same CLI as prep/align_nlf2unidepth.py, from repo root.
"""
import smplfitter.pt as _sfp

_orig_init = _sfp.BodyModel.__init__


def _init_b10(self, *args, **kwargs):
    # num_betas is the 4th positional parameter (model_name, gender, model_root, num_betas)
    if len(args) < 4 and kwargs.get('num_betas') is None:
        kwargs['num_betas'] = 10
    _orig_init(self, *args, **kwargs)


_sfp.BodyModel.__init__ = _init_b10

# The script starts one 'spawn' child per camera, all on one GPU. On long sequences (e.g. Date04_Sub05_backpack,
# 3920 frames) two children ran out of GPU memory and only k0/k1 were saved (exit code still 0).
# In the parent, run the children one after another: start() waits for the child to finish.
# The class must exist at module level: spawn children unpickle the Process object from __main__ (= this file
# imported as __mp_main__); defining it only under __main__ made every child fail (10/6 17:00-19:00).
import multiprocessing.context as _mpc


class _SequentialSpawnProcess(_mpc.SpawnProcess):
    def start(self):
        super().start()
        self.join()


if __name__ == '__main__':
    _mpc.SpawnContext.Process = _SequentialSpawnProcess

_SCRIPT = 'prep/align_nlf2unidepth.py'
exec(compile(open(_SCRIPT).read(), _SCRIPT, 'exec'), globals())
