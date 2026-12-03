"""Shim: the lossterms ckpt pickles cfg as a structured OmegaConf of __main__.ExtConfig (trainer_ext.py was run as a script).
Run run_horefine.py unchanged with ExtConfig present in its __main__ namespace so torch.load can unpickle cfg."""
import sys, runpy, os.path as osp
ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from trainer_ext import ExtConfig
sys.argv[0] = osp.join(ROOT, 'run_horefine.py')
runpy.run_path(sys.argv[0], init_globals={'ExtConfig': ExtConfig}, run_name='__main__')
