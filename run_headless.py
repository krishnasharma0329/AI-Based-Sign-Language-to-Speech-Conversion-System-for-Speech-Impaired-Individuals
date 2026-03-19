"""
run_headless.py
---------------
Runs the gesture recognition system without a GUI.
Useful for headless servers, Raspberry Pi, or debugging.

Press Q in the OpenCV window to quit.
"""

import cv2
from gesture_engine import GestureEngine
from tts_engine     import TTSEngine, TTSBackend
from sos_detector   import SOSDetector


def main():
    print("Starting headless gesture-to-speech…  (press Q to quit)")

    tts    = TTSEngine(backend=TTSBackend.AUTO)
    engine = GestureEngine(camera_index=0, cooldown_sec=2.0)

    def sos_cb():
        print("\n*** SOS DETECTED ***")
        tts.speak("Emergency! Help needed!")

    sos = SOSDetector(sos_callback=sos_cb)

    try:
        while True:
            gesture, text, frame = engine.get_frame_result()

            if gesture:
                print(f"[GESTURE] {gesture:20s}  →  {text}")
                tts.speak(text)
                sos.update(gesture)

            cv2.imshow("Gesture Recognition (Q=quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        engine.release()
        tts.shutdown()
        cv2.destroyAllWindows()
        print("Stopped.")


if __name__ == "__main__":
    main()
