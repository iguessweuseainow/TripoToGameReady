import json
import struct
import sys
import time
from pathlib import Path

import numpy as np


def deliver(name):
    start = time.time()
    z = np.load(name + "_uv.npz")
    raw = np.concatenate([z[k] for k in ["v", "n", "uv", "t"]], axis=1).astype("f")
    assert np.isfinite(raw).all()
    data, ind = np.unique(raw, axis=0, return_inverse=True)
    scene = dict(
        asset={
            "version": "2.0",
            "generator": "Static art benchmark | lossless PNG package",
        },
        scene=0,
        scenes=[{"nodes": [0]}],
        nodes=[{"name": "Optimized", "mesh": 0}],
        meshes=[
            {
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                            "TANGENT": 3,
                        },
                        "indices": 4,
                        "material": 0,
                    }
                ]
            }
        ],
        accessors=[],
        bufferViews=[],
        images=[],
        textures=[],
        materials=[
            dict(
                name="Optimized | Traditional PBR",
                pbrMetallicRoughness={
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                },
                normalTexture={"index": 2},
            )
        ],
    )
    buf = bytearray()

    def write(a):
        i = len(scene["bufferViews"])
        scene["bufferViews"].append(
            dict(buffer=0, byteOffset=len(buf), byteLength=len(a))
        )
        buf.extend(a)
        buf.extend(b"\0" * (-len(buf) % 4))
        return i

    for a, ty in zip(
        [
            data[:, :3],
            data[:, 3:6],
            data[:, 6:8],
            data[:, 8:],
            ind.ravel().astype("u2"),
        ],
        ["VEC3", "VEC3", "VEC2", "VEC4", "SCALAR"],
    ):
        acc = dict(
            bufferView=write(a.tobytes()),
            componentType=5123 if ty == "SCALAR" else 5126,
            count=len(a),
            type=ty,
        )
        if not scene["accessors"]:
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        scene["accessors"].append(acc)
    for suffix in ["color", "orm", "normal"]:
        scene["images"].append(
            dict(
                bufferView=write(Path(name + "_" + suffix + ".png").read_bytes()),
                mimeType="image/png",
                name=name + "_" + suffix,
            )
        )
        scene["textures"].append(dict(source=len(scene["textures"])))
    scene["buffers"] = [{"byteLength": len(buf)}]
    j = json.dumps(scene, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    path = Path("model_" + name + ".glb")
    path.write_bytes(
        struct.pack("<4sIIII", b"glTF", 2, len(j) + len(buf) + 28, len(j), 0x4E4F534A)
        + j
        + struct.pack("<II", len(buf), 0x004E4942)
        + buf
    )
    print(name, path.stat().st_size, time.time() - start, flush=True)


for key in sys.argv[1:]:
    deliver(key)
