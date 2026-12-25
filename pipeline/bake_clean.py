import json
import time

import numpy as np
from PIL import Image
from source import info, lookup, norm, original, sample, scene_for

begin = time.time()
high = original()
s, m = scene_for(*high[:2])
textures = [np.asarray(Image.open(t["file"]).convert("RGB")) for t in info["textures"]]
print("Acceleration ready", time.time() - begin, flush=True)
key = "clean"
low = np.load(key + "_uv.npz")
P, F, N, UV, T = [low[k] for k in ["v", "f", "n", "uv", "t"]]


def pad(valid, dests, iterations):
    for i in range(iterations):
        near = np.zeros_like(valid)
        near[1:] |= valid[:-1]
        near[:-1] |= valid[1:]
        near[:, 1:] |= valid[:, :-1]
        near[:, :-1] |= valid[:, 1:]
        ys, xs = np.where(near & ~valid)
        for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            a = np.clip(ys + dy, 0, len(valid) - 1)
            b = np.clip(xs + dx, 0, len(valid) - 1)
            take = valid[a, b] & (~valid[ys, xs])
            y, x = ys[take], xs[take]
            for dest in dests:
                dest[y, x] = dest[a[take], b[take]]
            valid[y, x] = True


def transfer(size, labels):
    st = time.time()
    covered_mask = np.zeros((size, size), bool)
    valid = np.zeros((size, size), bool)
    imgs = [
        np.memmap(
            "clean_" + tag + ".pixels", mode="w+", shape=(size, size, 3), dtype="u1"
        )
        for tag in labels
    ]
    error = []
    failed = 0
    far = 0
    rescued = 0
    covered = 0
    duplicates = 0
    tv = UV.reshape(-1, 3, 2) * size - 0.5
    lower = np.ceil(tv.min(1)).astype("i").clip(0, size)
    upper = np.floor(tv.max(1)).astype("i").clip(0, size - 1)
    for start_y in range(0, size, 128):
        stop = start_y + 128
        occ = np.full((128, size), -1, "i")
        weights = np.zeros((128, size, 2), "f")
        for i in np.flatnonzero((lower[:, 1] < stop) & (upper[:, 1] >= start_y)):
            a, b, c = tv[i]
            e = b - a
            d = c - a
            det = e[0] * d[1] - e[1] * d[0]
            if abs(det) < 1e-8:
                continue
            x0, y0 = lower[i]
            x1, y1 = upper[i]
            y0 = max(y0, start_y)
            y1 = min(y1, stop - 1)
            if x1 < x0 or y1 < y0:
                continue
            y, x = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
            u = ((x - a[0]) * d[1] - (y - a[1]) * d[0]) / det
            v = ((y - a[1]) * e[0] - (x - a[0]) * e[1]) / det
            r, c = np.where((u >= 0) & (v >= 0) & (u + v <= 1))
            yy, xx = r + y0 - start_y, c + x0
            duplicates += int(
                np.sum(
                    (occ[yy, xx] >= 0)
                    & (u[r, c] > 1e-6)
                    & (v[r, c] > 1e-6)
                    & (1 - u[r, c] - v[r, c] > 1e-6)
                )
            )
            occ[yy, xx] = i
            weights[yy, xx, 0] = u[r, c]
            weights[yy, xx, 1] = v[r, c]
        for row in range(0, 128, 8):
            y, x = np.where(occ[row : row + 8] >= 0)
            if not len(y):
                continue
            y += row
            covered += len(y)
            covered_mask[y + start_y, x] = True
            ix = F[occ[y, x]]
            u, v = weights[y, x].T
            w = np.stack([1 - u - v, u, v], axis=1)

            def interp(arr):
                return np.einsum("ij,ijk->ik", w, arr[ix])

            pos = interp(P)
            normals = norm(interp(N))
            tangents = interp(T)
            tan = norm(
                tangents[:, :3]
                - normals * np.sum(normals * tangents[:, :3], axis=1, keepdims=True)
            )
            bit = np.cross(normals, tan) * np.sign(tangents[:, 3:])
            best = np.full(len(y), 1e4, "f")
            idx = np.zeros(len(y), "i")
            weights_hi = np.zeros((len(y), 3), "f")

            def cast(sub, dirs):
                hit = s.run(
                    (pos[sub] - dirs * 1e-6).astype("f"),
                    dirs.copy().astype("f"),
                    output=1,
                )
                distance = np.abs(hit["tfar"] - 1e-6)
                ok = (hit["primID"] >= 0) & (distance < best[sub])
                out = sub[ok]
                best[out] = distance[ok]
                idx[out] = hit["primID"][ok]
                a = hit["u"][ok]
                b = hit["v"][ok]
                weights_hi[out] = np.stack([1 - a - b, a, b], axis=1)

            ids = np.arange(len(y))
            for direction in [normals, -normals]:
                cast(ids, direction)
            missing = np.where(best >= 0.013)[0]
            if len(missing):
                for delta in (tan, -tan, bit, -bit):
                    for sign in [1, -1]:
                        cast(
                            missing,
                            norm(sign * normals[missing] + delta[missing] * 0.55),
                        )
                rescued += int((best[missing] < 0.013).sum())
            ok = best < 0.013
            failed += int((~ok).sum())
            far += int(np.sum(best[ok] > 0.003))
            error.append(best[ok])
            yy = y[ok] + start_y
            xx = x[ok]
            valid[yy, xx] = True
            if labels == ["color"]:
                xy = np.einsum("ij,ijk->ik", weights_hi[ok], high[3][high[1][idx[ok]]])
                imgs[0][yy, xx] = np.clip(lookup(textures[0], xy) + 0.5, 0, 255).astype(
                    "u1"
                )
            else:
                _, rm, highN = sample(high, idx[ok], weights_hi[ok], textures)
                lowN = np.stack(
                    [np.sum(highN * z[ok], 1) for z in [tan, bit, normals]], axis=1
                )
                lowN[:, 2] = np.maximum(0.025, lowN[:, 2])
                for dest, values in zip(imgs, [rm, norm(lowN) * 0.5 + 0.5]):
                    dest[yy, xx] = np.clip(
                        np.nan_to_num(values) * 255 + 0.5, 0, 255
                    ).astype("u1")
        if start_y % 1024 == 0:
            print("strip", size, start_y, round(time.time() - st, 2), flush=True)
    Image.fromarray((covered_mask & ~valid).astype("u1") * 255).save(
        "clean_miss_" + str(size) + ".png"
    )
    pad(valid, imgs, size // 256)
    for tag, im in zip(labels, imgs):
        if tag == "normal":
            im[~valid] = [128, 128, 255]
        Image.fromarray(im).save(key + "_" + tag + ".png", compress_level=5)
    dist = np.concatenate(error)
    stats = dict(
        seconds=time.time() - st,
        size=size,
        covered=covered,
        overlap_pixels=duplicates,
        additional_hits=rescued,
        misses_before_padding=failed,
        unresolved_after_padding=int((covered_mask & ~valid).sum()),
        far_hits=far,
        hit_percent_of_longest_extent=np.percentile(
            dist * 100, [50, 95, 99, 100]
        ).tolist(),
    )

    json.dump(stats, open("clean_transfer_" + str(size) + ".json", "w"), indent=2)
    print(stats, flush=True)


for size, labels in [(4096, ["orm", "normal"]), (8192, ["color"])]:
    transfer(size, labels)
json.dump(dict(total=time.time() - begin), open("clean_transfer_time.json", "w"))
