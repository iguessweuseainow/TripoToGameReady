import time

import fast_simplification as fs
import numpy as np
from source import original

start = time.time()
p, f, n, uv, t = original()
# Partition by face center; lock open edges of each chunk.
axis = int(np.ptp(p, axis=0).argmax())
base = p[:, axis].min()
span = np.ptp(p[:, axis])
groups = np.memmap("sections.bin", mode="w+", dtype="uint8", shape=(len(f),))
for i in range(0, len(f), 150000):
    sl = slice(i, i + 150000)
    groups[sl] = np.minimum(
        31, (np.mean(p[f[sl], axis], axis=1) - base) * 32 / span
    ).astype("u1")


def weld(p, f):
    points, idx = np.unique(np.asarray(p, dtype="f"), axis=0, return_inverse=True)
    tris = idx.ravel()[f].astype("i")
    ok = (
        (tris[:, 0] != tris[:, 1])
        & (tris[:, 0] != tris[:, 2])
        & (tris[:, 1] != tris[:, 2])
    )
    return points, tris[ok]


def reduce(p, f, k, lock=False):
    return fs.simplify(p, f, target_count=k, agg=6, preserve_border=lock)


verts = []
faces = []
count = 0
for i in range(32):
    a, inv = np.unique(f[groups == i], return_inverse=True)
    v, ft = weld(p[a], inv.reshape(-1, 3))
    if len(ft) == 0:
        continue
    if len(ft) > 100:
        v, ft = reduce(v, ft, max(100, len(ft) // 31), True)
    verts.append(v.astype("f"))
    faces.append(ft + count)
    count += len(v)
    print(i, len(ft), round(time.time() - start, 2), flush=True)
v, ft = weld(np.vstack(verts), np.vstack(faces))
np.savez("stage.npz", v=v, f=ft)
print("stage", len(ft), flush=True)
if len(ft) > 90000:
    v, ft = reduce(v, ft, 90000)
if len(ft) < 21000:
    raise ValueError("Too little geometry for this dense-mesh preset")
np.savez("proxy.npz", v=v.astype("f"), f=ft)
