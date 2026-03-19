"""
gesture_engine.py  v2
---------------------
Improved gesture recognition: 20+ gestures, angle-based
finger detection, better accuracy, visual overlays.
"""

import cv2
import mediapipe as mp
import numpy as np
import time
from typing import Optional, Tuple, List, Dict


class HandLandmarkExtractor:
    def __init__(self, max_hands: int = 1,
                 min_detection_confidence: float = 0.75,
                 min_tracking_confidence: float = 0.6):
        self.mp_hands  = mp.solutions.hands
        self.mp_draw   = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def extract(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results   = self.hands.process(frame_rgb)
        annotated = frame_bgr.copy()

        if not results.multi_hand_landmarks:
            return None, annotated

        hand_lm = results.multi_hand_landmarks[0]
        self.mp_draw.draw_landmarks(
            annotated, hand_lm, self.mp_hands.HAND_CONNECTIONS,
            self.mp_styles.get_default_hand_landmarks_style(),
            self.mp_styles.get_default_hand_connections_style(),
        )

        pts   = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm.landmark])
        wrist = pts[0].copy()
        pts   = pts - wrist
        scale = np.max(np.abs(pts)) + 1e-6
        pts   = pts / scale
        return pts.flatten(), annotated

    def close(self):
        self.hands.close()


class RuleBasedClassifier:

    GESTURE_MAP = {
        "thumbs_up":   "Yes, Good job!",
        "thumbs_down": "No, I disagree",
        "open_hand":   "Hello, Stop please",
        "fist":        "Done, Okay",
        "pointing":    "Look over there",
        "peace":       "Peace, Number two",
        "ok_sign":     "That is okay",
        "call_me":     "Please call me",
        "love":        "I love you",
        "one":         "Number one",
        "three":       "Number three",
        "four":        "Number four",
        "water":       "I need water",
        "help":        "I need help",
        "eat":         "I want to eat",
        "tired":       "I am tired",
        "sos":         "Emergency! Help me please!",
    }

    def _angle(self, a, b, c):
        ba = a - b; bc = c - b
        cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))

    def _fingers(self, pts):
        W = 0
        TIP = [4, 8, 12, 16, 20]
        PIP = [3, 6, 10, 14, 18]
        MCP = [2, 5,  9, 13, 17]

        def dist_ext(tip, pip):
            return np.linalg.norm(pts[tip] - pts[W]) > np.linalg.norm(pts[pip] - pts[W]) * 1.05

        def ang_ext(mcp, pip, tip):
            return self._angle(pts[mcp], pts[pip], pts[tip]) > 145

        thumb  = dist_ext(4, 3)
        index  = dist_ext(8, 6)  and ang_ext(5, 6, 8)
        middle = dist_ext(12,10) and ang_ext(9,10,12)
        ring   = dist_ext(16,14) and ang_ext(13,14,16)
        pinky  = dist_ext(20,18) and ang_ext(17,18,20)
        return thumb, index, middle, ring, pinky

    def classify(self, flat_pts):
        pts = flat_pts.reshape(21, 3)
        t, i, m, r, p = self._fingers(pts)

        # OK sign
        tip_dist = np.linalg.norm(pts[4] - pts[8])
        if tip_dist < 0.18 and m and r and p:
            return "ok_sign"

        # Thumbs up / down
        thumb_y = pts[4][1]
        wrist_y = pts[0][1]
        if t and not i and not m and not r and not p:
            if thumb_y < wrist_y - 0.1:
                return "thumbs_up"
            elif thumb_y > wrist_y + 0.05:
                return "thumbs_down"

        # All fingers
        if t and i and m and r and p:   return "open_hand"
        if not any([t,i,m,r,p]):        return "fist"
        if not t and i and not m and not r and not p: return "pointing"
        if not t and i and m and not r and not p:     return "peace"
        if not t and i and m and r and not p:         return "three"
        if not t and i and m and r and p:             return "help"
        if t and not i and not m and not r and p:     return "call_me"
        if t and i and not m and not r and p:         return "love"
        if not t and i and m and r and not p:         return "water"
        if t and i and m and r and not p:             return "four"

        return None

    def get_text(self, key):
        return self.GESTURE_MAP.get(key, key.replace("_"," ").title())


class MLClassifier:
    def __init__(self, model_path="models/gesture_rf.pkl"):
        self.model = None
        self.label_map = {}
        try:
            import joblib, os
            if os.path.exists(model_path):
                payload = joblib.load(model_path)
                self.model     = payload["model"]
                self.label_map = payload["label_map"]
                print(f"[ML] Loaded {model_path}")
        except Exception as e:
            print(f"[ML] Not loaded: {e}")

    def classify(self, flat_pts):
        if not self.model: return None
        return self.label_map.get(int(self.model.predict([flat_pts])[0]))

    @property
    def available(self):
        return self.model is not None


class GestureBuffer:
    def __init__(self, window=8, threshold=0.55):
        self.window = window; self.threshold = threshold
        self._buf = []

    def push(self, gesture):
        self._buf.append(gesture)
        if len(self._buf) > self.window: self._buf.pop(0)
        if len(self._buf) < self.window: return None
        non_none = [g for g in self._buf if g]
        if not non_none: return None
        counts = {}
        for g in non_none: counts[g] = counts.get(g,0)+1
        best = max(counts, key=lambda k: counts[k])
        return best if counts[best]/self.window >= self.threshold else None

    def clear(self): self._buf.clear()


class GestureEngine:
    def __init__(self, camera_index=0, use_ml=True, cooldown_sec=2.0):
        self.extractor  = HandLandmarkExtractor()
        self.rule_clf   = RuleBasedClassifier()
        self.ml_clf     = MLClassifier() if use_ml else None
        self.buffer     = GestureBuffer()
        self.cooldown   = cooldown_sec
        self._last_time = 0.0
        self._last_gesture = None

        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

    def _classify(self, flat_pts):
        if self.ml_clf and self.ml_clf.available:
            r = self.ml_clf.classify(flat_pts)
            if r: return r
        return self.rule_clf.classify(flat_pts)

    def get_frame_result(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, None, np.zeros((480,640,3), dtype=np.uint8)

        frame    = cv2.flip(frame, 1)
        flat_pts, annotated = self.extractor.extract(frame)

        if flat_pts is None:
            self.buffer.clear()
            cv2.putText(annotated, "Show your hand to the camera",
                        (10, annotated.shape[0]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,100,100), 1)
            return None, None, annotated

        raw    = self._classify(flat_pts)
        stable = self.buffer.push(raw)

        if raw:
            cv2.putText(annotated, f"Reading: {raw.replace('_',' ')}",
                        (10, annotated.shape[0]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,200,120), 2)

        now = time.time()
        if stable and (stable != self._last_gesture or
                       now - self._last_time >= self.cooldown):
            self._last_gesture = stable
            self._last_time    = now
            text = self.rule_clf.get_text(stable)
            h, w = annotated.shape[:2]
            cv2.rectangle(annotated, (0, h-55), (w, h), (0,0,0), -1)
            cv2.putText(annotated, f">> {text}",
                        (10, h-15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (0,255,160), 2)
            return stable, text, annotated

        return None, None, annotated

    def release(self):
        self.cap.release()
        self.extractor.close()
