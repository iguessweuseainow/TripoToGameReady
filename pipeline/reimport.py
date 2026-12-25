import hashlib
import json
import os
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

root = Path(__file__).resolve().parent
os.chdir(root)


def audit(key):
    start = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    path = root / ("model_" + key + ".glb")
    bpy.ops.import_scene.gltf(filepath=str(path))
    obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    m = obj.data
    m.calc_loop_triangles()
    m.calc_tangents()
    faces = np.array([p.vertices[:] for p in m.polygons])

    def to_gltf(arr):
        return np.array([(a[0], a[2], -a[1]) for a in arr], "f")

    v = to_gltf([v.co[:] for v in m.vertices])
    n = to_gltf([l.normal[:] for l in m.loops])
    tang = to_gltf([l.tangent[:] for l in m.loops])
    t = np.column_stack([tang, [-l.bitangent_sign for l in m.loops]]).astype("f")
    uv = np.array([p.uv[:] for p in m.uv_layers.active.data], "f")
    uv[:, 1] = 1 - uv[:, 1]
    tris = v[faces]
    flat = tris.reshape(-1, 3)
    old = np.load(key + "_uv.npz")
    print("vertex check", np.max(np.abs(flat - old["v"])), flush=True)
    if not np.array_equal(flat, old["v"]):
        raise ValueError("Blender import changed triangle corner positions")
    np.savez(
        key + "_import.npz",
        v=flat,
        f=np.arange(faces.size, dtype="i").reshape(-1, 3),
        n=n,
        uv=uv,
        t=t,
    )
    welded, ids = np.unique(flat, axis=0, return_inverse=True)
    ft = ids.ravel().reshape(-1, 3)
    edges = np.vstack([ft[:, [0, 1]], ft[:, [1, 2]], ft[:, [2, 0]]])
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    uv3 = uv.reshape(-1, 3, 2)
    a = uv3[:, 1] - uv3[:, 0]
    b = uv3[:, 2] - uv3[:, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    geo = np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
    )
    # glTF splits vertices at UV seams. Use the same exact-position indices
    # as the edge check and pre-bake audit, without editing the imported mesh.
    topology = bpy.data.meshes.new("Imported topology audit")
    topology.from_pydata(welded.tolist(), [], ft.tolist())
    topology.update()
    bm = bmesh.new()
    bm.from_mesh(topology)
    bpy.data.meshes.remove(topology)
    if len(bm.verts) != len(welded) or len(bm.faces) != len(faces):
        raise ValueError("Topology audit changed the vertex or face count")
    info = dict(
        file=path.name,
        bytes=path.stat().st_size,
        sha256=hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
        triangles=len(faces),
        export_vertices=len(m.vertices),
        welded_vertices=len(welded),
        boundary=int(sum(counts == 1)),
        multi_edges=int(sum(counts > 2)),
        nonmanifold_vertices=sum(not v.is_manifold for v in bm.verts),
        inconsistent_edges=sum(e.is_manifold and not e.is_contiguous for e in bm.edges),
        collapsed=int(sum(geo < 1e-12)),
        duplicate=len(faces) - len(np.unique(np.sort(ft, axis=1), axis=0)),
        uv_zero=int(sum(abs(area) < 1e-12)),
        uv_outside=int(np.any((uv3 < 0) | (uv3 > 1), axis=(1, 2)).sum()),
        uv_area=float(np.abs(area).sum() / 2),
        uv_flipped_relative_majority=int(min(sum(area < 0), sum(area > 0))),
        images=[(i.name, list(i.size)) for i in bpy.data.images if i.type == "IMAGE"],
        materials=len(m.materials),
        elapsed=time.time() - start,
    )
    bm.free()
    print("AUDIT", info, flush=True)
    json.dump(info, open(key + "_verified.json", "w"), indent=2)


for k in sys.argv[sys.argv.index("--") + 1 :]:
    audit(k)
