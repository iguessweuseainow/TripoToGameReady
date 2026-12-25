"""Fail the job rather than deliver a broken mesh. Keep both maps and audit internal."""

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read(name):
    return json.loads(Path(name + ".json").read_text())


def plate(output):
    board = Image.new("RGB", (3 * 640, 4 * 680), "#191e26")
    draw = ImageDraw.Draw(board)
    for row, (model, mode) in enumerate(
        [("source", "lit"), ("clean", "lit"), ("source", "clay"), ("clean", "clay")]
    ):
        for col, view in enumerate(("front", "oblique", "back")):
            x, y = col * 640, row * 680
            draw.text(
                (x + 12, y + 8), f"{model}   /   {mode}   /   {view}", font_size=21
            )
            with Image.open(f"{model}_{view}_{mode}.png") as im:
                board.paste(im, (x, y + 40))
    board.save(output, quality=95, subsampling=0)


def verify():
    source = read("source_info")
    model = read("clean_verified")
    bakes = [read("clean_transfer_" + str(size)) for size in (4096, 8192)]
    checks = [
        "boundary",
        "multi_edges",
        "nonmanifold_vertices",
        "inconsistent_edges",
        "collapsed",
        "duplicate",
        "uv_zero",
        "uv_outside",
    ]
    errors = {k: model[k] for k in checks if model[k]}
    if errors or not 0 < model["triangles"] < min(20000, source["triangles"]):
        raise ValueError(f"Mesh rejected: {errors}, {model['triangles']} triangles")
    if any(
        m["overlap_pixels"] or m["unresolved_after_padding"] or not m["covered"]
        for m in bakes
    ):
        raise ValueError(f"Texture transfer rejected: {bakes}")
    if sorted(size for _, size in model["images"]) != [
        [4096, 4096],
        [4096, 4096],
        [8192, 8192],
    ]:
        raise ValueError("Unexpected embedded textures in Blender")
    with np.load("clean_import.npz") as mesh:
        if not all(np.isfinite(mesh[k]).all() for k in ("v", "n", "uv", "t")):
            raise ValueError("Invalid attributes after import")
    result = Path("delivery")
    result.mkdir()
    report = dict(
        source=source,
        export=model,
        selection=read("selection"),
        bakes=bakes,
        uv=read("cleanup"),
        crossings=read("clean_crossings"),
    )
    (result / "audit.json").write_text(json.dumps(report, indent=2))
    plate(result / "comparison.jpg")
    shutil.copyfile(model["file"], result / "optimized.glb")
    print(source["triangles"], "->", model["triangles"], "triangles")


if __name__ == "__main__":
    verify()
