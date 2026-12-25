import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np

root = Path(__file__).resolve().parent
os.chdir(root)
sys.path.append(os.environ["GAME_READY_DEPS"])
import xatlas


def build(key):
    start = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    a = np.load(key + ".npz")
    v = a["v"].astype("f")
    f = a["f"].astype("i")
    # Opposed coincident face pairs from QEM cause dark bake speckle. Drop both.
    _, ix, counts = np.unique(
        np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    keep = counts[ix.ravel()] == 1
    f = f[keep]
    # Heal only exact zero-area remnant faces and remove edge-disconnected flecks before unwrapping.
    V, ids = np.unique(v[f.ravel()], axis=0, return_inverse=True)
    f = ids.ravel().reshape(-1, 3)
    tri = V[f].astype("d")
    bad = np.flatnonzero(
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        < 1e-13
    )
    for k in bad:
        pts = V[f[k]]
        lens = np.linalg.norm(pts - pts[[1, 2, 0]], axis=1)
        h = int(lens.argmin())
        assert lens[h] < 1e-5
        f[f == f[k, h]] = f[k, (h + 1) % 3]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    V, ids = np.unique(V[f.ravel()], axis=0, return_inverse=True)
    v = V
    f = ids.ravel().reshape(-1, 3).astype("i")
    print("removed collinear face remnants", len(bad), flush=True)
    m = bpy.data.meshes.new(key)
    m.from_pydata(v.tolist(), [], f.tolist())
    m.update()
    for face in m.polygons:
        face.use_smooth = True
    m.calc_loop_triangles()
    atlas = xatlas.Atlas()
    atlas.add_mesh(v * 1000, f.astype("u4"))
    co = xatlas.ChartOptions()
    co.max_iterations = 2
    co.fix_winding = True
    po = xatlas.PackOptions()
    po.resolution = 3400
    po.padding = 10
    po.bilinear = True
    atlas.generate(chart_options=co, pack_options=po)
    remap, ix, uv = atlas[0]
    assert np.array_equal(remap[ix], f)
    sys.path.insert(0, str(root))
    from repair import repair

    tex = repair(uv[ix].reshape(-1, 2).copy(), key, 4096)
    uv = tex.copy()
    ix = np.arange(len(tex))
    tex[:, 1] = 1 - tex[:, 1]
    layer = m.uv_layers.new(name="BakeUV")
    layer.data.foreach_set("uv", tex.ravel())
    m.calc_tangents()
    normal = np.array([l.normal[:] for l in m.loops], "f")
    tangent = np.array([(*l.tangent, -l.bitangent_sign) for l in m.loops], "f")
    np.savez(
        key + "_uv.npz",
        v=v[f.ravel()],
        f=np.arange(f.size, dtype="i").reshape(-1, 3),
        uv=uv[ix].reshape(-1, 2),
        n=normal,
        t=tangent,
    )
    print("atlas", key, atlas.chart_count, len(f), flush=True)
    json.dump(
        dict(
            seconds=time.time() - start,
            charts=atlas.chart_count,
            width=atlas.width,
            height=atlas.height,
            packing=atlas.utilization,
            dropped_coincident_faces=int((~keep).sum()),
        ),
        open(key + "_uv.json", "w"),
    )


for k in ["final"]:
    build(k)
