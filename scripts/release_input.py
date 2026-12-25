"""Stage one trusted private release attachment without committing the GLB."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


MAX_SIZE = 512 * 1024**2


def fetch(path, dest=subprocess.PIPE):
    return subprocess.run(
        [
            "gh",
            "api",
            path,
            "-H",
            "Accept: application/octet-stream"
            if dest != subprocess.PIPE
            else "Accept: application/vnd.github+json",
        ],
        check=True,
        stdout=dest,
    ).stdout


def select_asset(files):
    models = [a for a in files if a["name"].lower().endswith(".glb")]
    if len(models) != 1:
        raise ValueError("Attach exactly one .glb to this release.")
    asset = models[0]
    if not 0 < asset["size"] <= MAX_SIZE:
        raise ValueError("Use a nonempty GLB up to 512 MiB.")
    if asset["state"] != "uploaded":
        raise ValueError("Wait for the GLB upload to finish before publishing.")
    return asset


def main():
    repo = "repos/" + os.environ["GITHUB_REPOSITORY"]
    release_id = int(os.environ["RELEASE_ID"])
    if json.loads(fetch(repo)).get("private") is not True:
        raise SystemExit("Release processing requires a private repository.")
    for delay in (0, 3, 6, 12):
        time.sleep(delay)
        release = json.loads(fetch(f"{repo}/releases/{release_id}"))
        assets = release["assets"]
        if any(
            a["name"].lower().endswith(".glb") and a["state"] == "uploaded"
            for a in assets
        ):
            break
    asset = select_asset(assets)
    target = Path("assets/input.glb")
    target.parent.mkdir(exist_ok=True)
    if target.parent.is_symlink() or target.is_symlink():
        raise ValueError("Expected a regular local asset directory.")
    with target.open("xb") as file:
        fetch(f"{repo}/releases/assets/{int(asset['id'])}", file)
    if target.stat().st_size != asset["size"]:
        raise ValueError("Incomplete release download")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if asset.get("digest") and asset["digest"] != "sha256:" + digest:
        raise ValueError("Release digest mismatch")
    print(f"Verified GLB · {target.stat().st_size:,} bytes · SHA-256 {digest}")


if __name__ == "__main__":
    main()
