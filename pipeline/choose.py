import json
import os
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

os.chdir(Path(__file__).resolve().parent)
start = time.time()


def evaluate(v, t):
    tree = BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True, epsilon=0)
    hits = [
        (a, b)
        for a, b in tree.overlap(tree)
        if a < b and not set(t[a]).intersection(t[b])
    ]
    mesh = bpy.data.meshes.new("Audit")
    mesh.from_pydata(v.tolist(), [], t.tolist())
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    result = dict(
        crossings=len(hits),
        bad_vertices=sum(not v.is_manifold for v in bm.verts),
        bad_edges=sum(not e.is_manifold for e in bm.edges),
        bad_winding=sum(not e.is_contiguous for e in bm.edges),
        zero_area=sum(x.calc_area() <= 1e-12 for x in bm.faces),
    )
    bm.free()
    bpy.data.meshes.remove(mesh)
    return result


def clean(v, f):
    for i in range(6):
        _, inv, c = np.unique(
            np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        if (c == 1).all():
            break
        f = f[c[inv.ravel()] == 1]
    adj = [[] for _ in f]
    edges = {}
    for idx, (a, b, c) in enumerate(f):
        for pair in [(a, b), (b, c), (c, a)]:
            edges.setdefault(tuple(sorted(pair)), []).append(idx)
    for ids in edges.values():
        if len(ids) == 2:
            x, y = ids
            adj[x].append(y)
            adj[y].append(x)
    unseen = set(range(len(f)))
    groups = []
    while unseen:
        queue = [unseen.pop()]
        part = []
        while queue:
            x = queue.pop()
            part.append(x)
            for y in adj[x]:
                if y in unseen:
                    unseen.remove(y)
                    queue.append(y)
        groups.append(part)
    groups.sort(key=len, reverse=True)
    keep = np.sort([i for g in groups if len(g) > 12 for i in g])
    v, idx = np.unique(v[f[keep].ravel()], axis=0, return_inverse=True)
    return v, idx.ravel().reshape(-1, 3).astype("i"), list(map(len, groups))


results = []
paths = sorted(Path(".").glob("test*.npz"), key=lambda x: abs(int(x.stem[4:]) - 16000))
if "--" in sys.argv and sys.argv[-1] == "retry":
    paths = sorted(Path(".").glob("extra*.npz"))
for p in paths:
    z = np.load(p)
    v, f, groups = clean(z["v"], z["f"])
    diag = evaluate(v, f)
    row = dict(file=p.name, components=groups, triangles=len(f), **diag)
    print(row, flush=True)
    results.append(row)
    if sum(diag.values()) == 0:
        np.savez("final.npz", v=v, f=f)
        json.dump(
            dict(
                selected=p.name,
                triangles=len(f),
                trials=results,
                seconds=time.time() - start,
            ),
            open("selection.json", "w"),
            indent=2,
        )
        break
else:
    json.dump(
        dict(trials=results, seconds=time.time() - start),
        open("rejected.json", "w"),
        indent=2,
    )
