import json

import numpy as np


def conflicts(uv, res):
    tri = uv.reshape(-1, 3, 2).astype("d") * res
    low = tri.min(1)
    high = tri.max(1)
    cells = {}
    pairs = []
    for i, (a, b) in enumerate(zip((low / 64).astype(int), (high / 64).astype(int))):
        for x in range(a[0], b[0] + 1):
            for y in range(a[1], b[1] + 1):
                block = cells.setdefault((x, y), [])
                pairs.extend((j, i) for j in block)
                block.append(i)
    if not pairs:
        return np.empty((0, 2), dtype=int)
    pairs = np.unique(np.asarray(pairs, dtype="i"), axis=0)
    for idx in [0, 1]:
        other, face = tri[pairs[:, 1 - idx]], tri[pairs[:, idx]]
        e = face[:, [1, 2, 0]] - face
        ax = np.stack([-e[:, :, 1], e[:, :, 0]], axis=2)
        ax /= np.maximum(1e-18, np.linalg.norm(ax, axis=2, keepdims=True))
        origin = face[:, 0:1]
        a = np.einsum("ijk,ilk->ijl", ax, face - origin)
        b = np.einsum("ijk,ilk->ijl", ax, other - origin)
        overlap = np.minimum(a.max(2), b.max(2)) - np.maximum(a.min(2), b.min(2))
        pairs = pairs[(overlap > 1e-5).all(1)]
    return pairs


def repair(uv, key, size):
    pairs = conflicts(uv, size)
    before = len(pairs)
    moved = []
    u = uv.reshape(-1, 3, 2)
    from PIL import Image, ImageDraw

    im = Image.new("L", (size, size), 0)
    pen = ImageDraw.Draw(im)
    for tri in u * size:
        pen.polygon(list(map(tuple, tri)), fill=1)
    while len(pairs):
        counts = np.bincount(pairs.ravel())
        idx = int(counts.argmax())
        tri = u[idx] * size
        lo = np.floor(tri.min(0)).astype(int)
        w, h = np.ceil(tri.max(0)).astype(int) - lo + 18
        S = (
            np.pad(np.asarray(im, dtype="i"), ((1, 0), (1, 0)))
            .cumsum(0, dtype="i")
            .cumsum(1, dtype="i")
        )
        block = S[h:, w:] - S[h:, :-w] - S[:-h, w:] + S[:-h, :-w]
        if block.min() > 0:
            raise ValueError(("no free patch", idx, w, h))
        y, x = np.unravel_index(block.argmin(), block.shape)
        u[idx] += (np.array([x + 9, y + 9]) - lo) / size
        pen.rectangle((x, y, x + w - 1, y + h - 1), fill=1)
        pairs = pairs[(pairs != idx).all(axis=1)]
        moved.append(idx)
    after = len(conflicts(uv, size))
    print("strict uv overlaps", before, after, "moved", len(moved), flush=True)
    assert after == 0
    json.dump(
        dict(initial_pairs=before, translated=moved, final_pairs=after),
        open(key + "_repair.json", "w"),
    )
    return uv
