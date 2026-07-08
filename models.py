"""Fetch the MediaPipe Tasks model bundles on demand.

MediaPipe 0.10.x dropped the old `mp.solutions` API in favour of the Tasks API,
which needs `.task` model files. We download them once into `models/` (they're
git-ignored). Same pattern as the placeholder song: it just works on first run.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path
from typing import Tuple

MODELS_DIR = Path(__file__).parent / "models"

FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
HAND_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

FACE_PATH = MODELS_DIR / "face_landmarker.task"
HAND_PATH = MODELS_DIR / "hand_landmarker.task"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # honours http(s)_proxy env vars
    tmp.replace(dest)


def ensure_models(need_hands: bool = True) -> Tuple[str, str | None]:
    """Return (face_model_path, hand_model_path), downloading whatever's missing.

    If ``need_hands`` is False the hand model is skipped and None is returned for it.
    """
    if not FACE_PATH.exists():
        _download(FACE_URL, FACE_PATH)
    hand_path = None
    if need_hands:
        if not HAND_PATH.exists():
            _download(HAND_URL, HAND_PATH)
        hand_path = str(HAND_PATH)
    return str(FACE_PATH), hand_path


if __name__ == "__main__":
    face, hand = ensure_models(need_hands=True)
    print(f"face model: {face}")
    print(f"hand model: {hand}")
    if not (FACE_PATH.exists() and HAND_PATH.exists()):
        sys.exit("Model download failed.")
    print("Models ready.")
