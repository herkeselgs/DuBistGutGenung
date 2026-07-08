# Du Bist Gut Genung — Doom-Scroll Detector 📵🎵

Plays **"Du Bist Gut Genung"** through your speakers when your webcam catches you
doom scrolling — a gentle (or annoying, your call) nudge to look back up.

It watches for the two tell-tale signs of a doom-scroll spiral:

1. **Heads-down posture** — your head tilted down toward a phone for a sustained
   stretch (the primary signal, via face tracking).
2. **Scroll flicks** — the repetitive vertical thumb/finger motion of scrolling
   (a booster signal, via hand tracking; makes it trip faster).

These feed a decaying **"doom meter."** It fills while you're heads-down (faster if
you're also flick-scrolling) and drains when you look back up. Fill it and the song
plays. Look up and the song stops — positive reinforcement built in.

## How it works

| Piece | Tech |
|-------|------|
| Webcam capture & preview | OpenCV |
| Head-down detection | MediaPipe **FaceLandmarker** (Tasks API) — eye-line-to-chin distance, normalized by face width, compared to a calibrated upright baseline |
| Scroll-flick detection | MediaPipe **HandLandmarker** (Tasks API) — counts vertical direction reversals of the index fingertip |
| Doom meter + trigger | decaying score with a threshold + cooldown (`detector.py`) |
| Audio | pygame, with per-OS command-line fallbacks (`audio.py`) |

> Uses MediaPipe's current **Tasks API** (`mediapipe.tasks`); the older
> `mp.solutions` API was removed in MediaPipe 0.10.x. The two `.task` model
> bundles are **downloaded automatically** into `models/` on first run
> (`models.py`) — no manual setup.

The head-down check is **calibration-relative**: it samples your neutral posture for
~1.5 s at startup, so it doesn't depend on how far you sit from the camera. Press `c`
anytime to recalibrate.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.9+ and a webcam. On the first run it downloads two small
MediaPipe model files into `models/` (~11 MB total).

> **macOS note:** you may see a burst of `objc[...] Class SDL... is implemented in
> both ...` lines and a `AVCaptureDeviceTypeExternal is deprecated` warning at
> startup. Both are harmless — OpenCV and pygame each ship their own copy of SDL2.
> The app runs fine.

## The song

The real track is copyrighted, so it isn't included. Drop your own file in and the
app finds it automatically:

```
assets/du_bist_gut_genung.mp3      # or .ogg / .wav
```

Until you do, the app **auto-generates a placeholder tune** (`assets/du_bist_gut_genung.wav`)
so you can test everything end-to-end. Replace it whenever you like. You can also
point at any file explicitly with `--song /path/to/song.mp3`.

## Run

```bash
python main.py
```

Sit upright for a second while it calibrates, then look "down at your phone" to test.

**Keys** (preview window focused): `q`/`Esc` quit · `c` recalibrate · `m` mute.

### Options

```
--camera N            webcam index (default 0)
--song PATH           path to the song file
--trigger-seconds S   sustained heads-down time before it fires (default 5)
--sensitivity F       head-down sensitivity 0.05–0.30; lower = more sensitive (default 0.14)
--no-hands            disable scroll-flick detection (head posture only)
--no-window           run headless, no preview window
```

Examples:

```bash
python main.py --sensitivity 0.10 --trigger-seconds 3   # touchy & quick to fire
python main.py --song ~/Music/du_bist_gut_genung.mp3    # use the real track
python main.py --no-hands                               # head posture only
```

## Privacy

Everything runs locally. Frames stay on your machine — nothing is recorded,
uploaded, or sent anywhere.

## Tuning tips

- **Fires too easily / too rarely?** Adjust `--sensitivity` (head-down threshold)
  and `--trigger-seconds` (how long you must stay heads-down).
- **Hand tracking flaky** because the phone's below the frame? Add `--no-hands`;
  head posture alone is enough.
- Finer control (decay rate, cooldown, flick amplitude) lives in `DetectorConfig`
  in `detector.py`.
```
