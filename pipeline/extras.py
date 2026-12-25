import json
import time

import fast_simplification as fs
import numpy as np

start = time.time()
z = np.load("proxy.npz")
for target, agg in [
    (15500, 5),
    (14300, 5),
    (18100, 5),
    (18500, 7),
    (19900, 4),
    (15800, 4),
    (14900, 7),
    (20200, 6),
]:
    v, f = fs.simplify(
        z["v"], z["f"], target_count=target, agg=agg, preserve_border=False
    )
    v = v.astype("f")
    _, inv, c = np.unique(
        np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    f = f[c[inv.ravel()] == 1]
    for step in range(8):
        a, b, c = v[f].astype("d").transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        ix = np.flatnonzero(area < 1e-12)
        if not len(ix):
            break
        for face in f[ix]:
            pts = v[face]
            ls = np.linalg.norm(pts - pts[[1, 2, 0]], axis=1)
            i = ls.argmin()
            if ls[i] < 1e-5:
                f[f == face[i]] = face[(i + 1) % 3]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    v, ids = np.unique(v[f.ravel()], axis=0, return_inverse=True)
    f = ids.ravel().reshape(-1, 3)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    print(
        target,
        len(f),
        "edge issues",
        np.sum(cnt != 2),
        "Euler",
        len(v) - len(f) // 2,
        flush=True,
    )
    np.savez("extra" + str(target) + ".npz", v=v, f=f.astype("i"))
json.dump(dict(seconds=time.time() - start), open("trials.json", "w"))
