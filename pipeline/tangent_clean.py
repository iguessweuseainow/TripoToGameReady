import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np

root = Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0, str(root))
from repair import conflicts

sys.path.append(os.environ["GAME_READY_DEPS"])
from PIL import Image, ImageDraw

start = time.time()
d = np.load("final_uv.npz")
v, i = np.unique(d["v"], axis=0, return_inverse=True)
f = i.ravel().reshape(-1, 3)
edges = {}
adj = [[] for _ in f]
for idx, (a, b, c) in enumerate(f):
    for pair in [(a, b), (b, c), (c, a)]:
        other = edges.setdefault(tuple(sorted(pair)), idx)
        adj[idx].append(other)
        adj[other].append(idx)
unseen = set(range(len(f)))
groups = []
while unseen:
    queue = [unseen.pop()]
    part = []
    while queue:
        face = queue.pop()
        part.append(face)
        for nb in adj[face]:
            if nb in unseen:
                unseen.remove(nb)
                queue.append(nb)
    groups.append(part)
groups.sort(key=len, reverse=True)
assert all(len(g) <= 12 for g in groups[1:]), (
    "Inspect separate islands before proceeding"
)
keep = np.sort(groups[0])
v, inv = np.unique(v[f[keep].ravel()], axis=0, return_inverse=True)
f = inv.ravel().reshape(-1, 3)
uv = d["uv"].reshape(-1, 3, 2)[keep].copy()
u = uv[:, 1] - uv[:, 0]
w = uv[:, 2] - uv[:, 0]
bad = np.where(abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) < 1e-12)[0]
initial_bad = np.flatnonzero(np.linalg.norm(d["t"][:, :3], axis=1) < 0.99) // 3
bad = np.union1d(bad, np.where(np.isin(keep, initial_bad))[0]).astype(int)
grid = Image.new("L", (4096, 4096))
draw = ImageDraw.Draw(grid)
for triangle in uv * 4096:
    draw.polygon(list(map(tuple, triangle)), fill=1)
# Dedicated UV islands for every rejected chart face. Keep a 10-texel gutter.
for idx in bad:
    tri = v[f[idx]].astype("d")
    x = tri[1] - tri[0]
    x /= np.linalg.norm(x)
    n = np.cross(x, tri[2] - tri[0])
    n /= np.linalg.norm(n)
    plane = (tri - tri[0]) @ np.stack([x, np.cross(n, x)], axis=1)
    plane -= plane.min(0)
    plane *= max(10 / np.ptp(plane, axis=0).max(), 2 / np.ptp(plane, axis=0).min())
    width, height = np.ceil(plane.max(0)).astype(int) + 22
    blocked = np.asarray(grid).astype("i")
    sat = np.pad(blocked, ((1, 0), (1, 0))).cumsum(0, dtype="i").cumsum(1, dtype="i")
    score = (
        sat[height:, width:]
        - sat[height:, :-width]
        - sat[:-height, width:]
        + sat[:-height, :-width]
    )
    assert score.min() == 0
    yy, xx = np.unravel_index(score.argmin(), score.shape)
    uv[idx] = (plane + [xx + 10, yy + 10]) / 4096
    draw.rectangle((xx, yy, xx + width - 1, yy + height - 1), fill=1)
assert len(conflicts(uv, 8192)) == 0
m = bpy.data.meshes.new("Verified art")
m.from_pydata(v.tolist(), [], f.tolist())
m.update()
isolated = set(bad.tolist())
for face in m.polygons:
    face.use_smooth = face.index not in isolated
m.calc_loop_triangles()
uvb = uv.reshape(-1, 2).copy()
uvb[:, 1] = 1 - uvb[:, 1]
m.uv_layers.new(name="UVMap").data.foreach_set("uv", uvb.ravel())
m.calc_tangents()
N = np.array([l.normal[:] for l in m.loops], "f")
T = np.array([(*l.tangent, -l.bitangent_sign) for l in m.loops], "f")
assert np.isfinite(T).all() and (np.linalg.norm(T[:, :3], axis=1) > 0.99).all()
np.savez(
    "clean_uv.npz",
    v=v[f.ravel()],
    f=np.arange(f.size, dtype="i").reshape(-1, 3),
    uv=uv.reshape(-1, 2),
    n=N,
    t=T,
)
out = dict(
    seconds=time.time() - start,
    components=list(map(len, groups)),
    new_islands=keep[bad].tolist(),
    original_triangles=len(keep),
    overlap_pairs=0,
)
print(out, flush=True)
json.dump(out, open("cleanup.json", "w"), indent=2)
