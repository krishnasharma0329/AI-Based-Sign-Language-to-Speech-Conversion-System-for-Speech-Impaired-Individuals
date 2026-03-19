"""
sos_detector.py
---------------
Detects an emergency SOS signal:
  • Three consecutive "open_hand" gestures within a time window
  • Or a sustained open-hand hold (≥ 3 seconds)

Fires a callback when SOS is triggered.  Includes a cooldown to
prevent repeated false alerts.
"""

import time
from typing import Callable, Optional, List


class SOSDetector:
    """
    Monitors gesture events and fires sos_callback when SOS is detected.

    Parameters
    ----------
    sos_callback   : Called with no arguments when SOS is triggered.
    window_sec     : Time window to count consecutive open-hand gestures.
    required_count : Number of open-hand gestures needed within window.
    hold_sec       : Alternative: sustain open hand this long → SOS.
    cooldown_sec   : Silence after an SOS before another can fire.
    """

    SOS_GESTURES = {"open_hand", "love", "sos"}   # gestures that can trigger SOS

    def __init__(
        self,
        sos_callback: Callable,
        window_sec:    float = 4.0,
        required_count: int  = 3,
        hold_sec:      float = 3.0,
        cooldown_sec:  float = 10.0,
    ):
        self.callback       = sos_callback
        self.window         = window_sec
        self.req_count      = required_count
        self.hold_sec       = hold_sec
        self.cooldown       = cooldown_sec

        self._events: List[float] = []          # timestamps of SOS gestures
        self._hold_start: Optional[float] = None
        self._last_sos: float = 0.0

    def update(self, gesture: Optional[str]):
        """
        Call on every new stable gesture event (not every frame).
        gesture may be None if hand not detected.
        """
        now = time.time()

        # Respect cooldown
        if now - self._last_sos < self.cooldown:
            return

        if gesture in self.SOS_GESTURES:
            # ---- Hold detection ----
            if self._hold_start is None:
                self._hold_start = now
            elif now - self._hold_start >= self.hold_sec:
                self._fire("HOLD")
                return

            # ---- Count-within-window detection ----
            self._events.append(now)
            # Prune old events outside window
            self._events = [t for t in self._events if now - t <= self.window]
            if len(self._events) >= self.req_count:
                self._fire("RAPID")
        else:
            self._hold_start = None

    def _fire(self, reason: str):
        self._last_sos  = time.time()
        self._events.clear()
        self._hold_start = None
        print(f"[SOSDetector] *** SOS TRIGGERED *** reason={reason}")
        try:
            self.callback()
        except Exception as e:
            print(f"[SOSDetector] Callback error: {e}")
