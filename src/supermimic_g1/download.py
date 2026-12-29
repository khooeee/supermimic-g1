"""Fetches what the repo does not include: the recorded motion and the robot's shell.

The recordings may not be shared in changed form, so each user downloads their own copy.
"""

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FOLDER = Path(__file__).parents[2] / "downloads"
CLIPS = (
    "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/"
    "ce1572906efe6157840e8474d5a0d7aa87481e74/g1"
)
SHELL = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
    "0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_g1/assets"
)


def clip_file(name: str) -> Path:
    return _fetch(f"{CLIPS}/{name}.csv", FOLDER / "clips" / f"{name}.csv")


def shell_folder(names: list[str]) -> Path:
    folder = FOLDER / "shell"
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda name: _fetch(f"{SHELL}/{name}", folder / name), names))
    return folder


def _fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return path
