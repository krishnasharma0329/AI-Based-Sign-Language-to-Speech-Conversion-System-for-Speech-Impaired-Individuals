"""
tts_engine.py  v2
-----------------
Improved TTS — clearer voice, better speed/pitch,
multi-language support, async queue.
"""

import threading
import queue
import os
import tempfile
from enum import Enum


class TTSBackend(Enum):
    PYTTSX3 = "pyttsx3"
    GTTS    = "gtts"
    AUTO    = "auto"


class TTSEngine:
    LANGUAGE_MAP = {
        "en": {"gtts": "en", "kw": "english"},
        "hi": {"gtts": "hi", "kw": "hindi"},
        "pa": {"gtts": "pa", "kw": "punjabi"},
    }

    def __init__(self, backend=TTSBackend.AUTO,
                 language="en", rate=145, volume=1.0):
        self.language = language
        self.rate     = rate
        self.volume   = volume
        self._queue   = queue.Queue()
        self._stop    = threading.Event()
        self._pyttsx3 = None

        self._backend = self._resolve(backend)
        if self._backend == TTSBackend.PYTTSX3:
            self._init_pyttsx3()

        threading.Thread(target=self._run, daemon=True).start()
        print(f"[TTSEngine] Started with backend={self._backend.value}, lang={language}")

    def speak(self, text):
        if text: self._queue.put(text)

    def stop(self):
        while not self._queue.empty():
            try: self._queue.get_nowait()
            except: pass
        if self._pyttsx3:
            try: self._pyttsx3.stop()
            except: pass

    def shutdown(self): self._stop.set()

    def set_language(self, code):
        self.language = code
        print(f"[TTSEngine] Language → {code}")

    def _resolve(self, backend):
        if backend != TTSBackend.AUTO: return backend
        try:
            import gtts, urllib.request
            urllib.request.urlopen("https://translate.google.com", timeout=2)
            return TTSBackend.GTTS
        except:
            return TTSBackend.PYTTSX3

    def _init_pyttsx3(self):
        try:
            import pyttsx3
            e = pyttsx3.init()
            e.setProperty("rate",   self.rate)
            e.setProperty("volume", self.volume)
            # Try to pick best available voice
            voices = e.getProperty("voices") or []
            kw = self.LANGUAGE_MAP.get(self.language, {}).get("kw", "")
            chosen = None
            for v in voices:
                name = (v.name or "").lower()
                vid  = (v.id  or "").lower()
                # Prefer high-quality voices
                for quality in ["premium", "enhanced", "high"]:
                    if quality in name or quality in vid:
                        chosen = v.id; break
                if chosen: break
            if not chosen:
                for v in voices:
                    if kw in (v.name or "").lower():
                        chosen = v.id; break
            if not chosen and voices:
                chosen = voices[0].id
            if chosen:
                e.setProperty("voice", chosen)
            self._pyttsx3 = e
        except Exception as ex:
            print(f"[TTS] pyttsx3 init error: {ex}")

    def _run(self):
        while not self._stop.is_set():
            try: text = self._queue.get(timeout=0.3)
            except queue.Empty: continue
            try:
                if self._backend == TTSBackend.GTTS:
                    self._gtts(text)
                else:
                    self._py(text)
            except Exception as e:
                print(f"[TTS] Error: {e}")
                try: self._py(text)
                except: pass

    def _gtts(self, text):
        from gtts import gTTS
        lang = self.LANGUAGE_MAP.get(self.language, {}).get("gtts", "en")
        tts  = gTTS(text=text, lang=lang, slow=False)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp = f.name
        tts.save(tmp)
        try:
            # Use system player — no pygame needed
            os.system(f"mpg123 -q '{tmp}' 2>/dev/null || "
                      f"ffplay -nodisp -autoexit -loglevel quiet '{tmp}' 2>/dev/null || "
                      f"aplay '{tmp}' 2>/dev/null")
        finally:
            try: os.unlink(tmp)
            except: pass

    def _py(self, text):
        if not self._pyttsx3: self._init_pyttsx3()
        if self._pyttsx3:
            self._pyttsx3.say(text)
            self._pyttsx3.runAndWait()
