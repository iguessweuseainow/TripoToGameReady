import os
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

os.chdir(Path(__file__).resolve().parent)
out = {}
for key in ("clean",):
    z = np.load(key + "_uv.npz")
    p = z["v"]
    f = z["f"]
    v, i = np.unique(p, axis=0, return_inverse=True)
    t = i.ravel()[f]
    tree = BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True, epsilon=0)
    hits = [
        (a, b)
        for a, b in tree.overlap(tree)
        if a < b and not set(t[a]).intersection(t[b])
    ]
    print("crossings", len(hits), hits[:10])
    import bmesh

    m = bpy.data.meshes.new("test")
    m.from_pydata(v.tolist(), [], t.tolist())
    m.update()
    bm = bmesh.new()
    bm.from_mesh(m)
    print(
        "nonmanifold vertices edges",
        sum(not x.is_manifold for x in bm.verts),
        sum(not x.is_manifold for x in bm.edges),
    )
    if (
        hits
        or any(not e.is_manifold for e in bm.edges)
        or any(not v.is_manifold for v in bm.verts)
        or min(f.calc_area() for f in bm.faces) <= 1e-12
    ):
        raise ValueError("Invalid geometry before baking")
