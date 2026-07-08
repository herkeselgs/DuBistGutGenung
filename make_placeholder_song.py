"""Generate a gentle placeholder tune so the app runs before you add the real song.

This writes `assets/du_bist_gut_genung.wav`. It is NOT the actual "Du Bist Gut
Genung" track (that's copyrighted) — just a soft, encouraging little melody so you
can test end-to-end. Drop in the real file to replace it (see README).
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

SAMPLE_RATE = 44100
AMPLITUDE = 0.35


def _note(freq: float, duration: float) -> list[float]:
    n = int(SAMPLE_RATE * duration)
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        # Simple attack/decay envelope so notes don't click.
        env = min(1.0, t / 0.02, (duration - t) / 0.06)
        env = max(0.0, env)
        # Fundamental plus a soft octave for warmth.
        sample = math.sin(2 * math.pi * freq * t) + 0.25 * math.sin(4 * math.pi * freq * t)
        out.append(AMPLITUDE * env * sample / 1.25)
    return out


# A calm, resolving phrase (C major-ish): "du - bist - gut - ge - nung".
NOTES = [
    (523.25, 0.32),  # C5
    (587.33, 0.32),  # D5
    (659.25, 0.32),  # E5
    (587.33, 0.24),  # D5
    (523.25, 0.55),  # C5 (resolve)
    (392.00, 0.65),  # G4 (warm low ending)
]


def build_samples() -> list[float]:
    samples: list[float] = []
    for freq, dur in NOTES:
        samples.extend(_note(freq, dur))
        samples.extend([0.0] * int(SAMPLE_RATE * 0.04))  # tiny gap
    return samples


def write_wav(path: Path) -> None:
    samples = build_samples()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        frames = b"".join(
            struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32767)) for s in samples
        )
        wav.writeframes(frames)


def main() -> Path:
    out = Path(__file__).parent / "assets" / "du_bist_gut_genung.wav"
    write_wav(out)
    print(f"Wrote placeholder tune to {out}")
    return out


if __name__ == "__main__":
    main()
