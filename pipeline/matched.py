import json
import sys
import time

import numpy as np
from PIL import Image
from source import info, norm, original, sample, scene_for

start = time.time()
name = sys.argv[1]
if name == "source":
    asset = original()
    maps = [t["file"] for t in info["textures"]]
else:
    a = np.load(name + "_import.npz")
    asset = [a[k] for k in ["v", "f", "n", "uv", "t"]]
    maps = [name + "_" + s + ".png" for s in ["color", "orm", "normal"]]
p, f, n, uv, t = asset
s, m = scene_for(p, f)
tex = [np.asarray(Image.open(x).convert("RGB")) for x in maps]
print("scene", name, time.time() - start, flush=True)


def dot(a, b):
    return np.maximum(np.sum(a * b, axis=1, keepdims=True), 0.0001)


def shade(alb, orm, N, V):
    c = alb**2.2
    metal = orm[:, 2:]
    a = np.clip(orm[:, 1:2], 0.21, 1) ** 4
    F0 = 0.04 * (1 - metal) + c * metal
    rgb = c * (0.32 - 0.16 * metal) + F0 * 0.16
    NdotV = dot(N, V)
    for d, power in [
        ([-0.62, 0.55, 0.72], 2.45),
        ([0.7, 0.1, -0.7], 2.15),
        ([0.15, -0.45, 0.9], 0.8),
        ([-0.3, -0.4, -0.8], 1.25),
    ]:
        L = norm(np.array(d, "f"))
        H = norm(L + V)
        nl = dot(N, L)
        nh = dot(N, H)
        D = a / (np.pi * (nh**2 * (a - 1) + 1) ** 2)
        k = (np.sqrt(np.sqrt(a)) + 1) ** 2 / 8
        spec = F0 * D / (4 * (NdotV * (1 - k) + k) * (nl * (1 - k) + k))
        rgb += power * nl * (c * (1 - metal) / np.pi + spec)
    return np.clip(rgb / (1 + rgb * 0.54), 0, 1) ** (1 / 2.2)


lo = p.min(0)
hi = p.max(0)
mid = (lo + hi) * 0.5
span = (hi - lo).max() * 1.1
offset = 90 if info["axis"] == 0 else 0
for view, ang, w, h in [
    ("front", 0, 640, 640),
    ("oblique", 32, 640, 640),
    ("back", 180, 640, 640),
]:
    a = np.deg2rad(ang + offset)
    axis = np.array([0.0, 1.0, 0.0], "f")

    def turn(v):
        return (
            v * np.cos(a)
            + np.cross(axis, v) * np.sin(a)
            + axis * np.dot(axis, v) * (1 - np.cos(a))
        )

    V = turn(np.array([0, 0, 1], "f"))
    X = turn(np.array([1, 0, 0], "f"))
    Y = turn(np.array([0, 1, 0], "f"))
    V = V.astype("f")
    X = X.astype("f")
    Y = Y.astype("f")
    out = np.full((h, w, 3), [65, 71, 79], dtype="uint8")
    clay = out.copy()
    for row in range(0, h, 30):
        y, x = np.mgrid[row : min(row + 30, h), :w]
        o = (
            np.array(mid)
            + V * 2
            + (x.ravel()[:, None] + 0.5 - w / 2) * X * span / h
            + (h / 2 - y.ravel()[:, None] - 0.5) * Y * span / h
        ).astype("f")
        hit = s.run(o, np.tile(-V, (len(o), 1)), output=1)
        use = hit["primID"] >= 0
        if not use.any():
            continue
        ids = hit["primID"][use]
        u = hit["u"][use]
        v = hit["v"][use]
        weights = np.stack([1 - u - v, u, v], axis=1)
        alb, orm, N = sample(asset, ids, weights, tex)
        N = np.nan_to_num(N)
        Ng = norm(np.einsum("ij,ijk->ik", weights, n[f[ids]]))
        for image, colors in [
            (out, shade(alb, orm, N, V)),
            (
                clay,
                shade(
                    np.full_like(alb, 0.7), np.tile([1, 0.64, 0], (len(ids), 1)), Ng, V
                ),
            ),
        ]:
            image[row : row + len(y)].reshape(-1, 3)[use] = np.clip(
                colors * 255 + 0.5, 0, 255
            ).astype("u1")
    for suffix, data in [("lit", out), ("clay", clay)]:
        im = Image.fromarray(data)
        im.save(name + "_" + view + "_" + suffix + ".png")

    print(name, view, time.time() - start, flush=True)
json.dump({"seconds": time.time() - start}, open(name + "_render.json", "w"))
