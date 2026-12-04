# PROJECT NAVVAANI  
✋ AI-Based-Sign-Language-to-Speech-Conversion-System-for-Speech-Impaired-Individuals
### Real-time assistive communication for speech-impaired individuals

---

## Overview

This project converts hand gestures captured by a webcam into audible speech in real-time.
It uses **MediaPipe** for hand landmark detection, a **rule-based + ML classifier** for gesture
recognition, and **pyttsx3 / gTTS** for multilingual text-to-speech output.

---

## Project Structure

```
gesture_speech/
├── gesture_engine.py    # Core: landmark extraction + classification + buffering
├── tts_engine.py        # Async TTS (pyttsx3 offline + gTTS online, auto-switch)
├── sos_detector.py      # Emergency SOS gesture detection
├── app_gui.py           # Tkinter GUI application  ← main entry point
├── run_headless.py      # CLI / no-GUI mode
├── trainer.py           # Data collection + ML model training CLI
├── requirements.txt
├── models/
│   └── gesture_rf.pkl   # (generated after training)
└── data/
    └── landmarks.csv    # (generated during data collection)
```

---

## Quick Start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows note**: pyttsx3 uses `sapi5`; ensure speakers are enabled.  
> **Linux note**: `sudo apt install espeak libespeak-dev` for pyttsx3.

### 2 — Run the GUI application

```bash
python app_gui.py
```

### 3 — Run in headless mode (no GUI)

```bash
python run_headless.py
```

---

## Recognised Gestures (Built-in)

| Gesture      | Rule                               | Spoken Phrase      |
|--------------|------------------------------------|--------------------|
| Thumbs up    | Only thumb extended, pointing up   | "Good / Yes"       |
| Thumbs down  | Only thumb extended, pointing down | "No / Bad"         |
| Open hand    | All 5 fingers extended             | "Hello / Stop"     |
| Fist         | All fingers closed                 | "Okay / Done"      |
| Peace / V    | Index + middle extended            | "Peace / Two"      |
| Pointing     | Only index extended                | "Look / There"     |
| OK sign      | Thumb + index tips touching        | "Okay"             |
| Call me      | Thumb + pinky extended             | "Call me"          |
| Love / ILY   | Thumb + index + pinky extended     | "I love you"       |
| **SOS**      | 3× open-hand in 4 s, or hold 3 s  | **"HELP / SOS"**   |

---

## Training Custom Gestures

### Step 1 — Collect data

Open a terminal in the project folder and run:

```bash
# Collect 200 samples for a custom gesture called "water"
python trainer.py collect --label water --samples 200
```

A webcam window opens. Press **SPACE** to capture a frame, **Q** to stop early.
Repeat for every gesture you want to teach (minimum ~150 samples per gesture).

### Step 2 — Train the model

```bash
python trainer.py train
```

This saves `models/gesture_rf.pkl`.  The GUI will automatically use it next launch.

### Step 3 — Evaluate

```bash
python trainer.py eval
```

Prints per-class precision / recall / F1.

---

## Architecture

```
┌──────────────┐     BGR frames      ┌───────────────────────┐
│   Webcam     │ ─────────────────▶  │  HandLandmarkExtractor│
│  (OpenCV)    │                     │  (MediaPipe Hands)    │
└──────────────┘                     └──────────┬────────────┘
                                                │  63-d landmark vector
                                     ┌──────────▼────────────┐
                                     │     Classifier        │
                                     │  ML (RF) if trained   │
                                     │  else Rule-based      │
                                     └──────────┬────────────┘
                                                │  gesture key
                                     ┌──────────▼────────────┐
                                     │   GestureBuffer       │
                                     │  (majority vote, N=12)│
                                     └──────────┬────────────┘
                                                │  stable gesture
                              ┌─────────────────┼─────────────────┐
                              ▼                 ▼                  ▼
                      ┌──────────┐      ┌──────────────┐   ┌────────────┐
                      │  TTS     │      │  GUI / CLI   │   │ SOSDetect  │
                      │ (async)  │      │  (display)   │   │ (emergency)│
                      └──────────┘      └──────────────┘   └────────────┘
```

### Module Descriptions

| Module | Responsibility |
|--------|---------------|
| `HandLandmarkExtractor` | Wraps MediaPipe Hands; returns 63-d normalised vector |
| `RuleBasedClassifier` | Geometric finger-extension rules; no training required |
| `MLClassifier` | Loads trained scikit-learn Random Forest from disk |
| `GestureBuffer` | Sliding-window majority vote (reduces flicker) |
| `GestureEngine` | Orchestrates camera → extraction → classify → cooldown |
| `TTSEngine` | Async speech queue; auto-switches gTTS ↔ pyttsx3 |
| `SOSDetector` | Counts rapid gestures or sustained hold → fires callback |
| `GestureSpeechApp` | Tkinter GUI; dispatches events between engine ↔ TTS ↔ SOS |

---

## Language Support

| Code | Language | gTTS | pyttsx3 |
|------|----------|------|---------|
| `en` | English  | ✅   | ✅ (all platforms) |
| `hi` | Hindi    | ✅   | ⚠ requires Hindi voice installed |
| `pa` | Punjabi  | ✅   | ⚠ requires Punjabi voice installed |

Switch language at runtime using the language buttons in the GUI or:
```python
tts.set_language("hi")   # switch to Hindi
```

---

## SOS / Emergency Detection

The SOS system activates when:
- The user shows **open hand 3 times within 4 seconds**, OR
- The user **holds open hand for ≥ 3 seconds**

When triggered:
1. GUI flashes red with "⚠ S O S" alert
2. TTS announces "Emergency! Help needed! SOS!"
3. 10-second cooldown before it can re-trigger

---

## Performance Notes

- Runs at ~25–30 FPS on a modern laptop CPU
- Gesture smoothing buffer: 12 frames, 60% majority threshold
- Cooldown between repeated gestures: 2 seconds (configurable)
- MediaPipe is CPU-only by default; GPU acceleration available via TFLite delegates

---

## Dependencies

| Library | Purpose | Offline? |
|---------|---------|----------|
| `opencv-python` | Camera capture, frame rendering | ✅ |
| `mediapipe` | Hand landmark detection | ✅ |
| `numpy` | Landmark math | ✅ |
| `scikit-learn` | ML classifier training & inference | ✅ |
| `pyttsx3` | Offline TTS | ✅ |
| `gTTS` | High-quality TTS | ❌ (needs internet) |
| `pygame` | Audio playback for gTTS | ✅ |
| `Pillow` | Camera frame rendering in Tkinter | ✅ |

The system **automatically detects internet availability** and falls back to pyttsx3 when offline.

---

## Extending the System

### Add a new rule-based gesture

Edit `RuleBasedClassifier.classify()` in `gesture_engine.py`:

```python
# Example: add "call me" variant
if thumb and not index and not middle and not ring and pinky:
    return "my_custom_gesture"
```

Then add the phrase mapping to `GESTURE_MAP`:
```python
"my_custom_gesture": "Water please",
```

### Add custom ML gesture

```bash
python trainer.py collect --label water_please --samples 300
python trainer.py collect --label thank_you    --samples 300
python trainer.py train
```

The model is hot-loaded on next application start.

---

## License

MIT — free for educational and assistive technology use.
