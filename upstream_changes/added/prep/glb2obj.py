# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
"""
Blender headless script: convert every *.glb in a directory to a decimated .obj.

Called by prep/run_hy3d_recon.py:run_glb2obj() as:
    blender -b -P prep/glb2obj.py -- <glb_dir> <outdir>

For each <glb_dir>/<name>.glb, produces <outdir>/<name>/<name>.obj (+ .mtl + texture),
matching the path run_glb2obj() expects to find and rename to the final "_align.obj".

Decimation target is intentionally generous (50k tris) - this is a raw Hunyuan3D
output mesh, not yet the final aligned/simplified template; downstream stages
(FoundationPose) only need a reasonably sized mesh to register/track against.
"""
import os
import sys
import glob

import bpy


def parse_args():
    argv = sys.argv
    if "--" not in argv:
        raise RuntimeError("Usage: blender -b -P glb2obj.py -- <glb_dir> <outdir>")
    argv = argv[argv.index("--") + 1:]
    if len(argv) != 2:
        raise RuntimeError(f"Expected exactly 2 args after '--', got {argv}")
    return argv[0], argv[1]


def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes):
        if block.users == 0:
            bpy.data.meshes.remove(block)


def decimate_all_meshes(target_tris=50000):
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    total_tris = sum(len(o.data.polygons) for o in mesh_objs)
    if total_tris <= target_tris or total_tris == 0:
        return
    ratio = target_tris / total_tris
    for obj in mesh_objs:
        bpy.context.view_layer.objects.active = obj
        mod = obj.modifiers.new(name="Decimate", type='DECIMATE')
        mod.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=mod.name)


def process_glb_file_with_decimation(glb_path, outdir):
    name = os.path.splitext(os.path.basename(glb_path))[0]
    out_subdir = os.path.join(outdir, name)
    os.makedirs(out_subdir, exist_ok=True)
    obj_path = os.path.join(out_subdir, f"{name}.obj")

    clear_scene()
    bpy.ops.import_scene.gltf(filepath=glb_path)
    decimate_all_meshes()

    # GLB embeds textures as packed (in-memory) image data with no filepath on disk.
    # The OBJ exporter can only write a `map_Kd` reference into the .mtl if the image
    # datablock has a real file to point to, so unpack every packed image to disk first
    # - otherwise the .mtl silently ends up with no texture reference at all.
    bpy.data.use_autopack = False
    for img in bpy.data.images:
        if img.packed_file is not None:
            img_path = os.path.join(out_subdir, f"{img.name}.png")
            img.filepath_raw = img_path
            img.file_format = 'PNG'
            img.save()
            # img.save() alone leaves the datablock marked "packed", which makes the
            # OBJ exporter fall back to its own default "//textures/<name>" unpack
            # location instead of the path we just saved to. method='REMOVE' discards
            # the packed copy without rewriting the file, so the exporter is forced to
            # use img.filepath (the path we actually wrote) when writing map_Kd.
            img.unpack(method='REMOVE')

    bpy.ops.wm.obj_export(
        filepath=obj_path,
        export_selected_objects=False,
        export_materials=True,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=True,
    )
    print(f"glb2obj: {glb_path} -> {obj_path}")
    return obj_path


def main():
    glb_dir, outdir = parse_args()
    glb_files = sorted(glob.glob(os.path.join(glb_dir, "*.glb")))
    if not glb_files:
        print(f"glb2obj: no .glb files found in {glb_dir}")
        return
    for glb_path in glb_files:
        process_glb_file_with_decimation(glb_path, outdir)


if __name__ == "__main__":
    main()
