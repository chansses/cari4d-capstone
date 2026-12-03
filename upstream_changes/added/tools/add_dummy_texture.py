# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""
Some Hunyuan3D paint outputs come back with no texture at all (the paint
pipeline silently fails to produce one for certain objects). FoundationPose
already tolerates textureless meshes internally (substitutes a pure color),
but CoCoNet's Utils.load_smpl_obj_uvmap requires every mesh in the joined
scene to carry a real TexturesUV, since it reads tex_map/uv/uv_idx straight
out of the joined scene for its differentiable renderer.

This patches a textureless aligned mesh in place by giving it a solid-color
TexturesUV, using the mean color of the RGBA crop that was fed into Hunyuan3D
as the fill color. Round-trips entirely through pytorch3d (load -> attach
texture -> save) so the file is guaranteed re-loadable by the same loader
CoCoNet uses, instead of hand-editing the OBJ index scheme.
"""
import argparse
import os.path as osp

import numpy as np
import torch
from PIL import Image
from pytorch3d.io import load_objs_as_meshes, save_obj
from pytorch3d.renderer import TexturesUV


def mean_rgba_color(png_path):
    img = np.array(Image.open(png_path).convert('RGBA'))
    alpha = img[:, :, 3]
    fg = img[alpha > 0][:, :3]
    return fg.mean(axis=0) / 255.0  # (3,) in [0, 1]


def add_dummy_texture(obj_path, rgba_crop_path, tex_size=8):
    torch.set_default_tensor_type('torch.FloatTensor')
    mesh = load_objs_as_meshes([obj_path], device='cpu')[0]
    if mesh.textures is not None:
        print(f'{obj_path} already has a texture, not touching it')
        return

    color = mean_rgba_color(rgba_crop_path)
    print(f'mean color from {rgba_crop_path}: {color}')

    verts = mesh.verts_packed()
    faces = mesh.faces_packed()
    n_verts = verts.shape[0]

    verts_uvs = torch.full((1, n_verts, 2), 0.5)
    faces_uvs = faces[None]  # reuse vertex indices as their own uv indices
    tex_map = torch.tensor(color, dtype=torch.float32).view(1, 1, 1, 3).expand(1, tex_size, tex_size, 3).contiguous()

    save_obj(
        obj_path,
        verts, faces,
        normals=mesh.verts_normals_packed(),
        faces_normals_idx=mesh.faces_normals_packed(),
        verts_uvs=verts_uvs[0],
        faces_uvs=faces_uvs[0],
        texture_map=tex_map[0],
    )
    print(f'saved dummy-textured mesh -> {obj_path}')

    # verify round-trip
    mesh2 = load_objs_as_meshes([obj_path], device='cpu')[0]
    assert isinstance(mesh2.textures, TexturesUV), 'round-trip did not produce a TexturesUV'
    print('round-trip check OK: reloaded mesh has TexturesUV')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--obj_path', required=True)
    parser.add_argument('--rgba_crop', required=True)
    args = parser.parse_args()
    add_dummy_texture(args.obj_path, args.rgba_crop)
