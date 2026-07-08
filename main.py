"""Play "Du Bist Gut Genung" when the webcam catches you doom scrolling.

Run:
    python main.py

Keys (while the preview window is focused):
    q / Esc  quit
    c        recalibrate your neutral (upright) head posture
    m        mute/unmute the alert audio

See README.md for how to drop in the real song and tune sensitivity.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import Optional

ASSETS_DIR = Path(__file__).parent / "assets"
SONG_STEM = "du_bist_gut_genung"


def find_song() -> Optional[str]:
    """Locate a song file `assets/du_bist_gut_genung.*`, preferring mp3."""
    candidates = sorted(glob.glob(str(ASSETS_DIR / f"{SONG_STEM}.*")))
    if not candidates:
        return None
    for ext in (".mp3", ".ogg", ".wav"):
        for c in candidates:
            if c.lower().endswith(ext):
                return c
    return candidates[0]


def ensure_song() -> str:
    song = find_song()
    if song:
        return song
    print("No song found in assets/ — generating a placeholder tune...")
    import make_placeholder_song

    return str(make_placeholder_song.main())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Doom-scroll detector that shames you with a song.")
    p.add_argument("--camera", type=int, default=0, help="Webcam index (default 0).")
    p.add_argument("--song", type=str, default=None, help="Path to the song file to play.")
    p.add_argument("--no-hands", action="store_true", help="Disable scroll-flick (hand) detection.")
    p.add_argument("--trigger-seconds", type=float, default=None,
                   help="Sustained heads-down time before it fires (default 5).")
    p.add_argument("--sensitivity", type=float, default=None,
                   help="Head-down sensitivity 0.05-0.30; lower = more sensitive (default 0.14).")
    p.add_argument("--no-window", action="store_true", help="Run headless (no preview window).")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # Import heavy deps here so --help works without them installed.
    try:
        import cv2
    except ImportError:
        print("OpenCV is required. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    from detector import DetectorConfig, DoomScrollDetector
    from audio import AudioPlayer
    from models import ensure_models

    # Download the MediaPipe Tasks model bundles on first run.
    try:
        face_model, hand_model = ensure_models(need_hands=not args.no_hands)
    except Exception as exc:
        print(f"Could not obtain MediaPipe models: {exc}", file=sys.stderr)
        return 1

    song_path = args.song or ensure_song()
    try:
        player = AudioPlayer(song_path)
    except Exception as exc:
        print(f"Could not initialize audio ({exc}); continuing muted.", file=sys.stderr)
        player = None

    cfg = DetectorConfig()
    if args.trigger_seconds is not None:
        cfg.trigger_seconds = args.trigger_seconds
    if args.sensitivity is not None:
        cfg.down_drop_fraction = max(0.03, args.sensitivity)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open webcam #{args.camera}.", file=sys.stderr)
        return 1

    muted = False
    print("Watching for doom scrolling. Sit upright for a moment to calibrate. Press 'q' to quit.")

    with DoomScrollDetector(
        cfg,
        use_hands=not args.no_hands,
        face_model_path=face_model,
        hand_model_path=hand_model or "models/hand_landmarker.task",
    ) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the webcam feed.", file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)  # mirror for a natural selfie view
            state = detector.process(frame)

            if state.doom_detected and player and not muted:
                player.play()
            if player and not state.alert_active and player.is_playing():
                player.stop()  # you looked back up — reward by killing the shame song

            if not args.no_window:
                _draw_overlay(cv2, frame, state, muted)
                cv2.imshow("Du Bist Gut Genung - doom scroll detector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    detector.recalibrate()
                    print("Recalibrating neutral posture — sit upright.")
                if key == ord("m"):
                    muted = not muted
                    if muted and player:
                        player.stop()
                    print("Muted." if muted else "Unmuted.")

    cap.release()
    if not args.no_window:
        cv2.destroyAllWindows()
    if player:
        player.stop()
    return 0


def _draw_overlay(cv2, frame, state, muted: bool) -> None:
    h, w = frame.shape[:2]
    green = (80, 220, 80)
    amber = (0, 200, 255)
    red = (60, 60, 235)
    white = (240, 240, 240)

    if state.calibrating:
        _text(cv2, frame, "Calibrating... sit upright & look at the screen", (20, 40), white)
        _bar(cv2, frame, 20, 60, 300, 18, state.calibration_progress, amber)
        return

    # Status line.
    if state.alert_active:
        status, color = "DOOM SCROLLING DETECTED", red
    elif state.looking_down:
        status, color = "heads down...", amber
    elif not state.face_present:
        status, color = "no face detected", white
    else:
        status, color = "you're good", green
    _text(cv2, frame, status, (20, 40), color)

    # Doom meter.
    meter_color = red if state.doom_fraction > 0.75 else amber if state.doom_fraction > 0.4 else green
    _text(cv2, frame, "doom", (20, 62), white, scale=0.5)
    _bar(cv2, frame, 80, 50, 260, 16, state.doom_fraction, meter_color)

    # Secondary readouts.
    info = f"scroll {state.scroll_rate:.1f}/s   down {int(state.down_intensity * 100)}%"
    if muted:
        info += "   [muted]"
    _text(cv2, frame, info, (20, h - 20), white, scale=0.5)


def _text(cv2, frame, msg, org, color, scale=0.7) -> None:
    cv2.putText(frame, msg, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, msg, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _bar(cv2, frame, x, y, w, h, frac, color) -> None:
    frac = max(0.0, min(1.0, frac))
    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), 1)
    cv2.rectangle(frame, (x, y), (x + int(w * frac), y + h), color, -1)


if __name__ == "__main__":
    raise SystemExit(main())
