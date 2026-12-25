# TripoToGameReady

Turn a dense, textured Tripo Studio export into an optimized static GLB, a side-by-side comparison and a JSON audit. Processing runs on CPU. It uses the model you supply and needs no AI account, API key or generation credits.

**Experimental preset.** The development benchmark reduced four static meshes from 2.69–3.32 million triangles each to 14,234–15,984. Their front silhouette overlap with the originals was 98.67–99.39% under matched cameras. This measures projected shape in one view. Inspect the texture borders, silhouette and highlight changes in the comparison before using an output in a game.

## What you can try

Start with a trusted static Tripo HD Studio GLB exported at the highest traditional PBR texture setting. The current importer expects a single untransformed mesh node, one indexed triangle primitive and one opaque material. It supports the Studio EXT_meshopt_compression layout with float positions and UVs, signed normalized byte normals and tangents, 32-bit indices, an 8192² RGB base color and 4096² RGB metallic-roughness and tangent normal images. The preset expects normalized assets with at least 100,000 triangles.

Other layouts, rigs, animations, separate moving parts, emission, transparency, material extensions and custom material factors are outside this first preset. The reducer can drop tiny disconnected islands. Some models need manual topology or UV repair. A failed check stops the job.

## GitHub Actions preview

The manual workflow runs on a GitHub-hosted Linux machine. Its first hosted run still needs validation.

1. Put the workflow on the default branch of a repository where you have write access. Use a private project for private art. Anyone with access to a repository can read its committed source assets.
2. Commit a trusted GLB under `assets/`, for example `assets/input.glb`. The preset accepts a checked-in file under 100 MiB. The local ignore rules exclude models, so use `git add -f assets/input.glb` for a file you intend to share with the repository.
3. Open **Actions → Optimize Studio GLB → Run workflow**. Select the branch containing the model and enter its path. The workflow only runs on manual dispatch.
4. Download the **game-ready** artifact from the completed run. It expires after three days. Check the log for elapsed time and peak RAM.

## Local run

Use matching 64-bit Python and Blender Python versions. The Linux workflow targets Python 3.11 and Blender 4.5.3. The development machine used Blender's bundled Python and locally installed wheels. Install Node.js 22 or newer with npm. Set `BLENDER` to the full executable path if Blender is outside PATH.

```sh
python -m pip install --only-binary=:all: --target .deps -r requirements.txt
npm ci --ignore-scripts
python optimize.py /path/to/asset.glb output
```

Use a fresh output directory for each run. The input stays in place. Work files are temporary. The 8K bake is CPU and RAM intensive. Run one asset at a time.

## What to inspect

- **optimized.glb** contains a fresh UV atlas, 8K base color, 4K metallic-roughness and 4K tangent normals.
- **comparison.jpg** shows the source and reimported result from the front, an oblique angle and the back. Compare both lit and gray geometry rows. The labels assume an upright asset.
- **audit.json** records the source and output hashes, triangle counts, candidate selection, UV checks, transfer misses and embedded texture checks.

The scripts simplify the mesh in sections, weld and reduce a proxy, then test several candidates around 16K triangles. Blender checks the selected geometry, xatlas generates UV charts, and Embree projects source textures onto the reduced mesh. Blender then imports the packaged result for geometry, UV and image verification. Procedural cleanup can soften small surface features. The report supports visual review.

The project currently covers static mesh optimization. Rigging, animation, collision, engine integration and engine-specific texture budgets are separate steps.
