"""Doom-scroll detection from a webcam.

The core idea: when you doom scroll you (1) hold your head tilted *down* toward a
phone in your lap/hand for a sustained stretch, and (2) make a repetitive vertical
"flick" motion with your thumb/finger. We watch for both.

Signals
-------
* Head-down posture (primary) via the MediaPipe **FaceLandmarker** task. We measure
  the vertical distance between the eye line and the chin, normalized by face width.
  When you tilt your head down this ratio shrinks (the face foreshortens). We
  calibrate a neutral baseline while you sit upright, then flag "looking down" when
  the ratio drops meaningfully below it. Being calibration-relative, it needs no
  magic absolute angles and is robust to how far you sit from the camera.

* Scroll flicks (secondary/booster) via the MediaPipe **HandLandmarker** task. We
  track the index fingertip's vertical motion and count direction reversals with
  enough amplitude. A high flick rate is a strong "scrolling" tell and makes the
  detector trip faster.

These feed a decaying "doom score" that builds while you're heads-down (faster if
you're also flick-scrolling) and recovers when you look back up. Cross the trigger
threshold and `doom_detected` fires once, with a cooldown so it doesn't nag.

Note: MediaPipe 0.10.x removed the old `mp.solutions` API; this uses the current
Tasks API (`mediapipe.tasks.python.vision`), which needs the `.task` model files
downloaded by ``models.ensure_models`` (see main.py).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError(
        "mediapipe>=0.10 is required. Install deps with `pip install -r requirements.txt`."
    ) from exc


# FaceLandmarker / HandLandmarker use the canonical MediaPipe landmark topology,
# so these indices match the old FaceMesh/Hands ones.
_CHIN = 152
_RIGHT_EYE_OUTER = 33   # subject's right eye, appears on the left of a mirrored frame
_LEFT_EYE_OUTER = 263   # subject's left eye
_INDEX_FINGERTIP = 8    # HandLandmarker landmark

_DEFAULT_FACE_MODEL = "models/face_landmarker.task"
_DEFAULT_HAND_MODEL = "models/hand_landmarker.task"


@dataclass
class DetectorConfig:
    # --- Head-down detection ---
    calibration_seconds: float = 1.5      # how long we sample a neutral baseline
    down_drop_fraction: float = 0.14      # ratio must drop this fraction below baseline
    # --- Doom score dynamics (units are ~seconds of sustained scrolling) ---
    trigger_seconds: float = 5.0          # sustained heads-down time needed to trip
    recover_multiplier: float = 1.2       # how much faster the score decays when you look up
    scroll_boost_max: float = 1.4         # extra score build rate at full scroll intensity
    release_fraction: float = 0.30        # score falls below trigger*this -> alert clears
    cooldown_seconds: float = 6.0         # quiet period after an alert clears
    # --- Scroll-flick detection ---
    flick_amplitude: float = 0.025        # min normalized vertical travel to count a reversal
    flick_window: float = 4.0             # seconds of flick history to keep
    flick_rate_target: float = 1.5        # flicks/sec that counts as "full intensity" scrolling


@dataclass
class DetectionState:
    face_present: bool = False
    calibrating: bool = True
    calibration_progress: float = 0.0     # 0..1
    looking_down: bool = False
    down_intensity: float = 0.0           # 0..1, how far below baseline the ratio is
    scroll_rate: float = 0.0              # flicks per second
    doom_score: float = 0.0               # 0..trigger_seconds (roughly)
    doom_fraction: float = 0.0            # doom_score / trigger_seconds, clamped 0..1
    alert_active: bool = False            # currently in an alert (song should play)
    doom_detected: bool = False           # True only on the frame the alert first fires


class DoomScrollDetector:
    """Stateful, frame-by-frame doom-scroll detector.

    Call :meth:`process` once per webcam frame (BGR image). It returns a
    :class:`DetectionState`. Watch ``state.doom_detected`` for the rising edge.
    """

    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        use_hands: bool = True,
        face_model_path: str = _DEFAULT_FACE_MODEL,
        hand_model_path: str = _DEFAULT_HAND_MODEL,
    ):
        self.cfg = config or DetectorConfig()
        self.use_hands = use_hands

        self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=face_model_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
            )
        )
        self._hand_landmarker = None
        if use_hands:
            self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(
                mp_vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=hand_model_path),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=1,
                )
            )

        # Calibration state.
        self._baseline_ratio: Optional[float] = None
        self._calib_samples: list[float] = []
        self._calib_start: Optional[float] = None

        # Scroll-flick tracking.
        self._flick_times: Deque[float] = deque()
        self._last_finger_y: Optional[float] = None
        self._last_extreme_y: Optional[float] = None
        self._flick_direction: int = 0  # -1 up, +1 down, 0 unknown

        # Doom-score / alert bookkeeping.
        self._score: float = 0.0
        self._alert_active: bool = False
        self._cooldown_until: float = 0.0
        self._last_time: Optional[float] = None

        # detect_for_video needs strictly-increasing timestamps (ms).
        self._last_ts_ms: int = -1

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def recalibrate(self) -> None:
        """Forget the neutral baseline and sample a fresh one."""
        self._baseline_ratio = None
        self._calib_samples.clear()
        self._calib_start = None

    def process(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> DetectionState:
        now = time.monotonic() if now is None else now
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now

        h, w = frame_bgr.shape[:2]
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(frame_bgr[:, :, ::-1]),  # BGR -> RGB
        )
        ts_ms = self._next_ts_ms(now)

        state = DetectionState()

        # --- Head pose from FaceLandmarker --------------------------------
        face_result = self._face_landmarker.detect_for_video(mp_image, ts_ms)
        ratio: Optional[float] = None
        if face_result.face_landmarks:
            state.face_present = True
            lm = face_result.face_landmarks[0]
            ratio = _vertical_face_ratio(lm, w, h)

        # --- Calibration ---------------------------------------------------
        if self._baseline_ratio is None:
            state.calibrating = True
            if ratio is not None:
                if self._calib_start is None:
                    self._calib_start = now
                self._calib_samples.append(ratio)
                elapsed = now - self._calib_start
                state.calibration_progress = min(1.0, elapsed / self.cfg.calibration_seconds)
                if elapsed >= self.cfg.calibration_seconds and self._calib_samples:
                    self._baseline_ratio = float(np.median(self._calib_samples))
            # While calibrating we don't accumulate a doom score.
            return state

        # --- Looking-down decision ----------------------------------------
        if ratio is not None and self._baseline_ratio:
            drop = (self._baseline_ratio - ratio) / self._baseline_ratio
            state.down_intensity = float(np.clip(drop / self.cfg.down_drop_fraction, 0.0, 1.0))
            state.looking_down = drop >= self.cfg.down_drop_fraction

        # --- Scroll-flick detection (optional booster) --------------------
        state.scroll_rate = self._update_scroll(mp_image, ts_ms, now)

        # --- Doom score integration ---------------------------------------
        self._update_score(state, dt, now)

        return state

    def close(self) -> None:
        if self._face_landmarker is not None:
            self._face_landmarker.close()
            self._face_landmarker = None
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
            self._hand_landmarker = None

    def __enter__(self) -> "DoomScrollDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _next_ts_ms(self, now: float) -> int:
        ts = int(now * 1000)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def _update_scroll(self, mp_image, ts_ms: int, now: float) -> float:
        if self._hand_landmarker is None:
            return 0.0
        result = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
        if result.hand_landmarks:
            y = result.hand_landmarks[0][_INDEX_FINGERTIP].y
            self._register_finger_y(y, now)

        # Expire old flicks and compute rate.
        cutoff = now - self.cfg.flick_window
        while self._flick_times and self._flick_times[0] < cutoff:
            self._flick_times.popleft()
        return len(self._flick_times) / self.cfg.flick_window

    def _register_finger_y(self, y: float, now: float) -> None:
        if self._last_finger_y is None:
            self._last_finger_y = y
            self._last_extreme_y = y
            return

        direction = 1 if y > self._last_finger_y else -1
        self._last_finger_y = y

        if self._flick_direction == 0:
            self._flick_direction = direction
            self._last_extreme_y = y
            return

        if direction != self._flick_direction:
            # Direction reversed: count a flick if the swing was big enough.
            if self._last_extreme_y is not None and abs(y - self._last_extreme_y) >= self.cfg.flick_amplitude:
                self._flick_times.append(now)
            self._flick_direction = direction
            self._last_extreme_y = y
        else:
            # Extend the current extreme.
            if direction > 0:
                self._last_extreme_y = max(self._last_extreme_y or y, y)
            else:
                self._last_extreme_y = min(self._last_extreme_y or y, y)

    def _update_score(self, state: DetectionState, dt: float, now: float) -> None:
        cfg = self.cfg
        if state.looking_down:
            scroll_boost = cfg.scroll_boost_max * min(1.0, state.scroll_rate / cfg.flick_rate_target)
            build_rate = state.down_intensity * (1.0 + scroll_boost)
            self._score += dt * build_rate
        else:
            self._score -= dt * cfg.recover_multiplier

        self._score = float(np.clip(self._score, 0.0, cfg.trigger_seconds * 1.5))

        release_level = cfg.trigger_seconds * cfg.release_fraction
        if self._alert_active:
            if self._score <= release_level:
                self._alert_active = False
                self._cooldown_until = now + cfg.cooldown_seconds
        else:
            in_cooldown = now < self._cooldown_until
            if self._score >= cfg.trigger_seconds and not in_cooldown:
                self._alert_active = True
                state.doom_detected = True  # rising edge, this frame only

        state.doom_score = self._score
        state.doom_fraction = min(1.0, self._score / cfg.trigger_seconds)
        state.alert_active = self._alert_active


# ---------------------------------------------------------------------- #
# Geometry helpers
# ---------------------------------------------------------------------- #
def _vertical_face_ratio(landmarks, w: int, h: int) -> float:
    """Eye-line-to-chin vertical distance normalized by face width.

    Shrinks as the head tilts down (the face foreshortens), so a drop below the
    calibrated neutral value indicates the user is looking down. ``landmarks`` is a
    sequence of objects with normalized ``.x``/``.y`` in [0, 1].
    """
    def px(idx: int) -> Tuple[float, float]:
        p = landmarks[idx]
        return p.x * w, p.y * h

    rx, ry = px(_RIGHT_EYE_OUTER)
    lx, ly = px(_LEFT_EYE_OUTER)
    _, chin_y = px(_CHIN)

    eye_center_y = (ry + ly) / 2.0
    face_width = math.hypot(lx - rx, ly - ry)
    if face_width < 1e-6:
        return 0.0
    return (chin_y - eye_center_y) / face_width
