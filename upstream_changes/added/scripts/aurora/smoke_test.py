import sys, importlib, torch
env = sys.argv[1]
print('==', env, sys.executable, torch.__version__)
print('device', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
x = torch.randn(2000, 2000, device='cuda'); print('matmul ok', bool((x @ x).sum() != 0))
for name in ['pytorch3d', 'nvdiffrast.torch', 'imgaug', 'chumpy', 'h5py', 'hdf5plugin', 'videoio', 'smplfitter', 'kornia', 'timm']:
    try:
        importlib.import_module(name); print('import ok', name)
    except Exception as e:
        print('IMPORT FAIL', name, repr(e)[:150])
try:
    from pytorch3d.ops import knn_points
    a = torch.rand(1, 100, 3, device='cuda'); b = torch.rand(1, 100, 3, device='cuda')
    print('pytorch3d cuda ok', knn_points(a, b, K=1).dists.shape)
except Exception as e:
    print('PYTORCH3D CUDA FAIL', repr(e)[:200])
try:
    import nvdiffrast.torch as dr
    ctx = dr.RasterizeCudaContext()
    pos = torch.tensor([[[-.5, -.5, 0, 1], [.5, -.5, 0, 1], [0, .5, 0, 1]]], device='cuda')
    tri = torch.tensor([[0, 1, 2]], device='cuda', dtype=torch.int32)
    rast, _ = dr.rasterize(ctx, pos, tri, resolution=[64, 64]); print('nvdiffrast ok', tuple(rast.shape))
except Exception as e:
    print('NVDIFFRAST FAIL', repr(e)[:200])
if env == 'hy3d':
    try:
        import estimater; print('estimater import ok')
    except Exception as e:
        print('ESTIMATER FAIL', repr(e)[:300])
