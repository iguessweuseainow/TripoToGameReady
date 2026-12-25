import json
import os
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
os.chdir(root)
info = json.load(open("source_info.json"))


def original():
    j = json.load(open("layout.json"))

    def unpack(i):
        a = j["accessors"][i]
        view = j["bufferViews"][a["bufferView"]]
        channels = {"VEC3": 3, "VEC4": 4, "VEC2": 2, "SCALAR": 1}[a["type"]]
        dtype = {5126: "f4", 5125: "u4", 5120: "i1", 5123: "u2"}[a["componentType"]]
        stride = view.get("byteStride", channels * np.dtype(dtype).itemsize)
        raw = np.memmap(
            "decoded.bin",
            mode="r",
            dtype=dtype,
            offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
            shape=(a["count"], stride // np.dtype(dtype).itemsize),
        )[:, :channels]
        return np.clip(raw.astype("f") / 127, -1, 1) if a.get("normalized") else raw

    a, b, c, d, e = info["ids"]
    return unpack(a), unpack(b).reshape(-1, 3), unpack(c), unpack(d), unpack(e)


def scene_for(p, f):
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    s = EmbreeScene()
    m = TriangleMesh(s, p, f.view(np.int32))
    s.run(np.array([[0, 0, 2]], "f"), np.array([[0, 0, -1]], "f"))
    return s, m


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def lookup(a, uv):
    h, w = a.shape[:2]
    x, y = (uv * [w, h] - 0.5).T
    i = np.floor(x).astype("i")
    k = np.floor(y).astype("i")
    u = (x - i)[:, None].astype("f")
    v = (y - k)[:, None].astype("f")
    return ((1 - u) * a[k % h, i % w] + u * a[k % h, (i + 1) % w]) * (1 - v) + (
        (1 - u) * a[(k + 1) % h, i % w] + u * a[(k + 1) % h, (i + 1) % w]
    ) * v


def sample(asset, ids, w, tex):
    p, f, n, uv, t = asset
    ix = f[ids]

    def interp(arr):
        return np.einsum("ij,ijk->ik", w, arr[ix])

    xy = interp(uv)
    alb, orm, normal = [lookup(a, xy) / 255 for a in tex]
    N = norm(interp(n))
    if t is not None and t.shape[1] == 4:
        tang = interp(t)
        T = tang[:, :3]
        sgn = np.sign(tang[:, 3:])
    else:
        v = p[ix]
        uvs = uv[ix]
        u = uvs[:, 1] - uvs[:, 0]
        v2 = uvs[:, 2] - uvs[:, 0]
        sgn = np.sign(u[:, 0] * v2[:, 1] - u[:, 1] * v2[:, 0])[:, None]
        T = ((v[:, 1] - v[:, 0]) * v2[:, 1:] - (v[:, 2] - v[:, 0]) * u[:, 1:]) * sgn
    T = norm(T - N * (N * T).sum(1, keepdims=True))
    B = np.cross(N, T) * sgn
    a = normal * 2 - 1
    return alb, orm, norm(N * a[:, 2:] + T * a[:, :1] + B * a[:, 1:2])
