"""Run the static Studio GLB preset. Only publish files from a verified run."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def optimize(model, destination, blender):
    model = model.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    if model.suffix.lower() != ".glb" or model.stat().st_size > 512 * 1024**2:
        raise ValueError("Supply one Studio GLB up to 512 MiB")
    if not shutil.which(blender) or not shutil.which("node"):
        raise RuntimeError("Set BLENDER to the Blender executable and put Node on PATH")
    if not (ROOT / "node_modules/three").exists():
        raise RuntimeError("Install the decoder with npm ci --ignore-scripts")
    deps = Path(os.environ.get("GAME_READY_DEPS", ROOT / ".deps")).resolve(strict=True)
    os.environ["PYTHONPATH"] = str(deps)
    if sys.flags.optimize:
        raise RuntimeError("Python optimizations disable required integrity checks")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        work = Path(folder)
        for script in (ROOT / "pipeline").glob("*.py"):
            shutil.copyfile(script, work / script.name)

        def run(*args):
            print("Running", Path(args[0]).name, *args[1:], flush=True)
            subprocess.run(args, cwd=work, check=True)

        def python(step, *args):
            run(sys.executable, step + ".py", *args)

        def blender_step(step, *args):
            # Share only the explicitly installed packages with Blender.
            os.environ["GAME_READY_DEPS"] = str(deps)
            run(
                blender,
                "-b",
                "--factory-startup",
                "-t",
                "4",
                "--python-exit-code",
                "1",
                "-P",
                work / (step + ".py"),
                "--",
                *args,
            )

        run("node", ROOT / "pipeline/decode.mjs", model)
        python("inspect_input", model)
        python("stage")
        python("select_candidates")
        blender_step("choose")
        if not (work / "selection.json").exists():
            python("extras")
            blender_step("choose", "retry")
        if not (work / "selection.json").exists():
            raise RuntimeError("No clean mesh candidate. Inspect the source topology.")
        blender_step("atlas")
        blender_step("tangent_clean")
        blender_step("preaudit")
        python("matched", "source")
        python("bake_clean")
        python("package", "clean")
        blender_step("reimport", "clean")
        blender_step("clean_check")
        python("matched", "clean")
        python("review")
        (work / "delivery").rename(destination)
        print("Saved", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "output", type=Path, help="New directory for the checked GLB and report"
    )
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    args = parser.parse_args()
    optimize(args.input, args.output, args.blender)
