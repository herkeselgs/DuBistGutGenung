"""Headless sanity checks for the doom-score + scroll-flick logic.

Stubs out mediapipe (heavy, camera-oriented) so we can drive DoomScrollDetector's
pure state machine directly without a webcam. Run: python test_logic.py
"""
import sys
import types

# --- Stub the mediapipe Tasks API so `import detector` succeeds without the real
#     package (and without needing the .task model files or a GPU). We only drive
#     the pure score/flick logic here, so the landmarkers can be no-ops. ---
class _FakeLandmarker:
    @classmethod
    def create_from_options(cls, *a, **k): return cls()
    def detect_for_video(self, *a, **k): return types.SimpleNamespace()
    def close(self): pass


fake_mp = types.ModuleType("mediapipe")
fake_mp.Image = object
fake_mp.ImageFormat = types.SimpleNamespace(SRGB=1)

fake_tasks = types.ModuleType("mediapipe.tasks")
fake_python = types.ModuleType("mediapipe.tasks.python")
fake_python.BaseOptions = lambda **k: types.SimpleNamespace(**k)
fake_vision = types.ModuleType("mediapipe.tasks.python.vision")
fake_vision.FaceLandmarker = _FakeLandmarker
fake_vision.HandLandmarker = _FakeLandmarker
fake_vision.FaceLandmarkerOptions = lambda **k: types.SimpleNamespace(**k)
fake_vision.HandLandmarkerOptions = lambda **k: types.SimpleNamespace(**k)
fake_vision.RunningMode = types.SimpleNamespace(VIDEO=2)

fake_python.vision = fake_vision
fake_tasks.python = fake_python
fake_mp.tasks = fake_tasks
sys.modules["mediapipe"] = fake_mp
sys.modules["mediapipe.tasks"] = fake_tasks
sys.modules["mediapipe.tasks.python"] = fake_python
sys.modules["mediapipe.tasks.python.vision"] = fake_vision

from detector import DetectorConfig, DoomScrollDetector, DetectionState  # noqa: E402

failures = []


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        failures.append(name)


def make_detector():
    cfg = DetectorConfig(trigger_seconds=5.0, cooldown_seconds=6.0)
    det = DoomScrollDetector(cfg, use_hands=False)
    det._baseline_ratio = 1.0  # skip calibration
    return det, cfg


def drive(det, *, looking_down, seconds, scroll_rate=0.0, start=0.0, step=0.1):
    """Feed synthetic frames straight into the score integrator."""
    edges = []
    t = start
    n = int(round(seconds / step))
    for _ in range(n):
        t += step
        s = DetectionState()
        s.face_present = True
        s.looking_down = looking_down
        s.down_intensity = 1.0 if looking_down else 0.0
        s.scroll_rate = scroll_rate
        dt = step
        det._last_time = t - dt  # so _update_score sees the right dt
        det._update_score(s, dt, t)
        if s.doom_detected:
            edges.append(round(t - start, 2))
    return t, edges


print("Test 1: sustained heads-down fires at ~trigger_seconds")
det, cfg = make_detector()
end_t, edges = drive(det, looking_down=True, seconds=8.0)
check("fired exactly once", len(edges) == 1)
check(f"fired near 5s (got {edges})", edges and 4.5 <= edges[0] <= 5.6)

print("Test 2: brief glances never fire")
det, _ = make_detector()
t = 0.0
fired = False
for _ in range(6):
    t, e = drive(det, looking_down=True, seconds=2.0, start=t)   # 2s down
    fired = fired or bool(e)
    t, e = drive(det, looking_down=False, seconds=3.0, start=t)  # 3s up (recovers)
    fired = fired or bool(e)
check("never fired on 2s-on/3s-off glances", not fired)

print("Test 3: scroll flicks make it fire faster")
det, _ = make_detector()
_, edges = drive(det, looking_down=True, seconds=8.0, scroll_rate=1.5)
check(f"fired earlier with scrolling (got {edges})", edges and edges[0] < 4.5)

print("Test 4: looking back up clears the alert (with cooldown)")
det, cfg = make_detector()
t, edges = drive(det, looking_down=True, seconds=8.0)
check("alert active after firing", det._alert_active)
t, _ = drive(det, looking_down=False, seconds=6.0, start=t)  # look up -> drains
check("alert cleared after looking up", not det._alert_active)
check("cooldown armed", det._cooldown_until > t - 0.001)

print("Test 5: scroll-flick counter counts real reversals, ignores jitter")
det, _ = make_detector()
now = 0.0
# 5 clean oscillations (amplitude 0.10 >> flick_amplitude 0.025).
for i in range(5):
    now += 0.1; det._register_finger_y(0.30, now)
    now += 0.1; det._register_finger_y(0.60, now)
big = len(det._flick_times)
# Tiny jitter well under the amplitude gate shouldn't add flicks.
det2, _ = make_detector()
n2 = 0.0
for i in range(10):
    n2 += 0.1; det2._register_finger_y(0.50, n2)
    n2 += 0.1; det2._register_finger_y(0.505, n2)
check(f"counted the big oscillations (got {big})", big >= 4)
check(f"ignored sub-threshold jitter (got {len(det2._flick_times)})", len(det2._flick_times) == 0)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All logic checks passed.")
