"""Read embedded maps and validate the decoded Studio preset before simplification."""

import hashlib
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

path = Path(sys.argv[1])
doc = json.loads(Path("layout.json").read_text())
primitive = doc["meshes"][0]["primitives"][0]
attr = primitive["attributes"]
ids = [
    attr["POSITION"],
    primitive["indices"],
    attr["NORMAL"],
    attr["TEXCOORD_0"],
    attr["TANGENT"],
]
material = doc["materials"][0]
pbr = material["pbrMetallicRoughness"]
slots = (
    pbr["baseColorTexture"],
    pbr["metallicRoughnessTexture"],
    material["normalTexture"],
)
textures = []
with path.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stream.seek(12)
    start = struct.unpack("<I", stream.read(4))[0] + 28
    for name, slot, size in zip(("base", "orm", "normal"), slots, (8192, 4096, 4096)):
        image = doc["images"][doc["textures"][slot["index"]]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        stream.seek(start + view.get("byteOffset", 0))
        blob = stream.read(view["byteLength"])
        with Image.open(io.BytesIO(blob)) as pic:
            if (
                pic.format not in ("PNG", "JPEG")
                or pic.size != (size, size)
                or pic.mode != "RGB"
            ):
                raise ValueError(f"Expected {size} square RGB JPEG or PNG for {name}")
            pic.verify()
        filename = name + (".png" if pic.format == "PNG" else ".jpg")
        Path(filename).write_bytes(blob)
        textures.append(
            dict(file=filename, size=pic.size, sha256=hashlib.sha256(blob).hexdigest())
        )

info = dict(source=path.name, sha256=digest, textures=textures, ids=ids)
Path("source_info.json").write_text(json.dumps(info))
from source import original

p, f, n, uv, t = original()
if (
    len(f) < 100000
    or f.max() >= len(p)
    or not all(np.isfinite(x).all() for x in (p, n, uv, t))
):
    raise ValueError(
        "Expected a dense, finite, indexed mesh with at least 100K triangles"
    )
span = np.ptp(p, axis=0)
if not 0.78 < max(span) < 1.15:
    raise ValueError("Expected a normalized Studio asset (longest extent close to one)")
info.update(triangles=len(f), vertices=len(p), axis=int(np.argmin(span[[0, 2]])))
Path("source_info.json").write_text(json.dumps(info, indent=2))
print(path.name, info["triangles"], "triangles", digest)
