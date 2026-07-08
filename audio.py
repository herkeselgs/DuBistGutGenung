"""Audio playback for the doom-scroll alert.

Primary backend is pygame (handles mp3/wav, non-blocking, stoppable). If pygame
isn't available we fall back to a per-OS command-line player. Playback is fire
-and-forget with a `stop()` so the caller can cut it off when you look back up.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

try:
    import pygame

    _HAVE_PYGAME = True
except Exception:  # pragma: no cover - optional dependency
    _HAVE_PYGAME = False


class AudioPlayer:
    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        if not Path(self.path).exists():
            raise FileNotFoundError(f"Audio file not found: {self.path}")
        self._proc: Optional[subprocess.Popen] = None
        self._backend = "none"

        if _HAVE_PYGAME:
            try:
                pygame.mixer.init()
                pygame.mixer.music.load(self.path)
                self._backend = "pygame"
            except Exception:
                self._backend = "cmd"
        else:
            self._backend = "cmd"

    # ------------------------------------------------------------------ #
    def play(self) -> None:
        """Start playback from the beginning. No-op if already playing."""
        if self.is_playing():
            return
        if self._backend == "pygame":
            pygame.mixer.music.play()
            return
        self._play_cmd()

    def stop(self) -> None:
        if self._backend == "pygame":
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
            return
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = None

    def is_playing(self) -> bool:
        if self._backend == "pygame":
            try:
                return bool(pygame.mixer.music.get_busy())
            except Exception:
                return False
        return self._proc is not None and self._proc.poll() is None

    # ------------------------------------------------------------------ #
    def _play_cmd(self) -> None:
        cmd = _os_play_command(self.path)
        if cmd is None:
            print(f"[audio] No player available; would play: {self.path}", file=sys.stderr)
            return
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=isinstance(cmd, str),
            )
        except Exception as exc:  # pragma: no cover
            print(f"[audio] Failed to launch player: {exc}", file=sys.stderr)


def _os_play_command(path: str):
    if sys.platform == "darwin" and shutil.which("afplay"):
        return ["afplay", path]
    if sys.platform.startswith("win"):
        # `start` handles whatever default app is registered for the file type.
        return f'start /min "" "{path}"'
    for player in ("paplay", "aplay", "ffplay", "mpg123", "cvlc"):
        exe = shutil.which(player)
        if exe:
            if player == "ffplay":
                return [exe, "-nodisp", "-autoexit", "-loglevel", "quiet", path]
            if player == "cvlc":
                return [exe, "--play-and-exit", "--intf", "dummy", path]
            return [exe, path]
    return None
