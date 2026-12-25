import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
from mathutils.bvhtree import BVHTree

os.chdir(Path(__file__).resolve().parent)
out = {}
for key in ("clean",):
    z = np.load(key + "_import.npz")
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
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from repair import conflicts

    uv = z["uv"].reshape(-1, 3, 2)
    if hits or len(conflicts(uv, 8192)) or not np.isfinite(uv).all():
        raise ValueError("Intersection or invalid imported UV layout")
    raw = Path("model_" + key + ".glb").read_bytes()
    l = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20 : 20 + l])
    hashes = {}
    for j, suffix in enumerate(["color", "orm", "normal"]):
        a = g["bufferViews"][g["images"][j]["bufferView"]]
        start = l + 28 + a["byteOffset"]
        assert (
            raw[start : start + a["byteLength"]]
            == Path(key + "_" + suffix + ".png").read_bytes()
        )
        hashes[suffix] = hashlib.sha256(
            raw[start : start + a["byteLength"]]
        ).hexdigest()
    out[key] = {
        "nonadjacent_intersection_pairs": len(hits),
        "examples": hits[:10],
        "verified_embedded_png_sha256": hashes,
    }
    print(key, len(hits))
json.dump(out, open("clean_crossings.json", "w"), indent=2)
