"""
app_gui.py
----------
Tkinter-based GUI for the Gesture-to-Speech system.

Layout
------
┌─────────────────────────────────────────────────┐
│  GESTURE SPEECH SYSTEM          [● LIVE]        │
├──────────────────────┬──────────────────────────┤
│                      │  DETECTED GESTURE         │
│   LIVE CAMERA FEED   │  ──────────────────────  │
│                      │  PHRASE OUTPUT            │
│                      │                           │
│                      │  PHRASE HISTORY LOG       │
├──────────────────────┴──────────────────────────┤
│  Language: [EN] [HI] [PA]   [🔇 Mute] [⚠ SOS]  │
└─────────────────────────────────────────────────┘
"""

import tkinter as tk
from tkinter import ttk, font as tkfont
import threading
import queue
import time
import cv2
from PIL import Image, ImageTk

from gesture_engine import GestureEngine
from tts_engine      import TTSEngine, TTSBackend
from sos_detector    import SOSDetector


# ── colour palette ──────────────────────────────────────────────────────────
BG       = "#0d0f14"
PANEL    = "#13161f"
ACCENT   = "#00e5a0"        # teal-green
ACCENT2  = "#ff4f5e"        # alert red
TEXT_PRI = "#e8eaf0"
TEXT_SEC = "#6b7280"
BORDER   = "#1f2330"
SOS_CLR  = "#ff4f5e"


class GestureSpeechApp:

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Gesture-to-Speech System")
        root.configure(bg=BG)
        root.resizable(True, True)

        # State
        self._muted       = False
        self._language    = tk.StringVar(value="en")
        self._running     = True
        self._frame_q: queue.Queue = queue.Queue(maxsize=2)
        self._event_q: queue.Queue = queue.Queue()
        self._sos_active  = False
        self._history     = []

        # Subsystems
        self.tts = TTSEngine(backend=TTSBackend.AUTO, language="en")
        self.engine: GestureEngine | None = None
        self.sos    = SOSDetector(sos_callback=self._on_sos)

        self._build_ui()
        self._start_engine()
        self._poll_events()
        self._update_frame()

        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        root = self.root
        root.columnconfigure(0, weight=3)
        root.columnconfigure(1, weight=2)
        root.rowconfigure(1, weight=1)

        # ── Header ──────────────────────────────────────────────────────────
        hdr = tk.Frame(root, bg=PANEL, pady=10)
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew")
        hdr.columnconfigure(1, weight=1)

        tk.Label(hdr, text="✋  GESTURE SPEECH SYSTEM",
                 bg=PANEL, fg=ACCENT,
                 font=("Courier", 16, "bold")).grid(row=0, column=0, padx=20, sticky="w")

        self._status_dot = tk.Label(hdr, text="● LIVE", bg=PANEL, fg=ACCENT,
                                    font=("Courier", 10))
        self._status_dot.grid(row=0, column=2, padx=20, sticky="e")

        tk.Frame(root, bg=BORDER, height=1).grid(row=0, column=0,
                 columnspan=2, sticky="ews", pady=(0, 0))

        # ── Camera panel ────────────────────────────────────────────────────
        cam_frame = tk.Frame(root, bg=BG, padx=8, pady=8)
        cam_frame.grid(row=1, column=0, sticky="nsew")

        self._cam_label = tk.Label(cam_frame, bg="#000000",
                                   text="Initialising camera…",
                                   fg=TEXT_SEC, font=("Courier", 11))
        self._cam_label.pack(expand=True, fill="both")

        # ── Right panel ──────────────────────────────────────────────────────
        right = tk.Frame(root, bg=PANEL, padx=18, pady=14)
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(3, weight=1)

        # Gesture chip
        tk.Label(right, text="DETECTED GESTURE",
                 bg=PANEL, fg=TEXT_SEC,
                 font=("Courier", 8, "bold")).grid(row=0, column=0, sticky="w")

        self._gesture_var = tk.StringVar(value="—")
        tk.Label(right, textvariable=self._gesture_var,
                 bg=BG, fg=ACCENT,
                 font=("Courier", 18, "bold"),
                 relief="flat", pady=6, padx=10).grid(
                     row=1, column=0, sticky="ew", pady=(4, 14))

        # Phrase output
        tk.Label(right, text="PHRASE OUTPUT",
                 bg=PANEL, fg=TEXT_SEC,
                 font=("Courier", 8, "bold")).grid(row=2, column=0, sticky="w")

        self._phrase_var = tk.StringVar(value="")
        phrase_lbl = tk.Label(right, textvariable=self._phrase_var,
                               bg=BG, fg=TEXT_PRI,
                               font=("Courier", 14),
                               wraplength=260, justify="left",
                               pady=8, padx=10, anchor="w")
        phrase_lbl.grid(row=3, column=0, sticky="nsew", pady=(4, 10))

        # History log
        tk.Label(right, text="PHRASE HISTORY",
                 bg=PANEL, fg=TEXT_SEC,
                 font=("Courier", 8, "bold")).grid(row=4, column=0, sticky="w")

        hist_frame = tk.Frame(right, bg=BG)
        hist_frame.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        self._hist_labels = []
        for i in range(5):
            lbl = tk.Label(hist_frame, text="", bg=BG, fg=TEXT_SEC,
                           font=("Courier", 9), anchor="w")
            lbl.pack(fill="x", padx=6, pady=1)
            self._hist_labels.append(lbl)

        # ── Footer / controls ────────────────────────────────────────────────
        footer = tk.Frame(root, bg=PANEL, pady=8)
        footer.grid(row=2, column=0, columnspan=2, sticky="ew")
        tk.Frame(root, bg=BORDER, height=1).grid(row=2, column=0,
                 columnspan=2, sticky="nwe")

        # Language buttons
        tk.Label(footer, text="LANGUAGE:", bg=PANEL, fg=TEXT_SEC,
                 font=("Courier", 9)).pack(side="left", padx=(18, 6))

        for code, lbl in [("en", "EN"), ("hi", "हि"), ("pa", "ਪੰ")]:
            btn = tk.Radiobutton(footer, text=lbl, variable=self._language,
                                 value=code, bg=PANEL, fg=ACCENT,
                                 selectcolor=BG, activebackground=PANEL,
                                 font=("Courier", 10, "bold"),
                                 command=self._on_lang_change)
            btn.pack(side="left", padx=4)

        # Mute
        self._mute_btn = tk.Button(footer, text="🔊 MUTE", bg=BG, fg=TEXT_PRI,
                                   font=("Courier", 9), relief="flat",
                                   padx=10, command=self._toggle_mute)
        self._mute_btn.pack(side="left", padx=20)

        # SOS indicator
        self._sos_btn = tk.Button(footer, text="⚠  SOS", bg=BG, fg=ACCENT2,
                                  font=("Courier", 9, "bold"), relief="flat",
                                  padx=10, state="disabled")
        self._sos_btn.pack(side="right", padx=18)

    # ── Camera & engine threads ──────────────────────────────────────────────

    def _start_engine(self):
        def _worker():
            try:
                self.engine = GestureEngine(camera_index=0, cooldown_sec=2.0)
                while self._running:
                    gesture, text, frame = self.engine.get_frame_result()
                    # Push frame for display
                    if not self._frame_q.full():
                        self._frame_q.put_nowait(frame)
                    # Push gesture event
                    if gesture:
                        self._event_q.put_nowait((gesture, text))
            except Exception as e:
                self._event_q.put_nowait(("__error__", str(e)))

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    # ── Periodic GUI updates ─────────────────────────────────────────────────

    def _update_frame(self):
        """Drain frame queue and update camera label."""
        try:
            frame = self._frame_q.get_nowait()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(frame_rgb)
            img   = img.resize((480, 360), Image.LANCZOS)
            photo = ImageTk.PhotoImage(image=img)
            self._cam_label.config(image=photo, text="")
            self._cam_label.image = photo
        except queue.Empty:
            pass
        if self._running:
            self.root.after(30, self._update_frame)

    def _poll_events(self):
        """Drain event queue and update gesture/TTS displays."""
        try:
            while True:
                gesture, text = self._event_q.get_nowait()
                if gesture == "__error__":
                    self._gesture_var.set("Camera error")
                    self._phrase_var.set(text)
                else:
                    self._on_gesture(gesture, text)
        except queue.Empty:
            pass
        if self._running:
            self.root.after(100, self._poll_events)

    # ── Event handlers ────────────────────────────────────────────────────────

    def _on_gesture(self, gesture: str, text: str):
        self._gesture_var.set(gesture.replace("_", " ").upper())
        self._phrase_var.set(text)
        self._update_history(text)
        self.sos.update(gesture)

        if not self._muted:
            self.tts.speak(text)

    def _update_history(self, text: str):
        ts = time.strftime("%H:%M:%S")
        self._history.insert(0, f"{ts}  {text}")
        self._history = self._history[:5]
        for i, lbl in enumerate(self._hist_labels):
            lbl.config(text=self._history[i] if i < len(self._history) else "")

    def _on_sos(self):
        self._sos_active = True
        self._sos_btn.config(bg=SOS_CLR, fg="white", state="normal")
        self._gesture_var.set("⚠  S O S  ⚠")
        self._phrase_var.set("EMERGENCY — HELP NEEDED")
        if not self._muted:
            self.tts.speak("Emergency! Help needed! SOS!")
        # Flash for 8 seconds then reset
        self.root.after(8000, self._clear_sos)

    def _clear_sos(self):
        self._sos_active = False
        self._sos_btn.config(bg=BG, fg=ACCENT2, state="disabled")

    def _toggle_mute(self):
        self._muted = not self._muted
        self._mute_btn.config(
            text="🔇 UNMUTE" if self._muted else "🔊 MUTE",
            fg=ACCENT2 if self._muted else TEXT_PRI,
        )
        if self._muted:
            self.tts.stop()

    def _on_lang_change(self):
        lang = self._language.get()
        self.tts.set_language(lang)

    def _on_close(self):
        self._running = False
        self.tts.shutdown()
        if self.engine:
            self.engine.release()
        self.root.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    root.geometry("860x560")
    root.minsize(700, 480)
    app = GestureSpeechApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
