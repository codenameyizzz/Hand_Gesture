import cv2
import numpy as np
import math
import time
import sys
import platform


import mediapipe as mp
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

is_windows = (platform.system().lower() == "windows")
if is_windows:
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = cast(interface, POINTER(IAudioEndpointVolume))
    vol_min, vol_max, _ = volume.GetVolumeRange() 

def map_value(x, in_min, in_max, out_min, out_max):
    x = max(min(x, in_max), in_min)
    return out_min + (x - in_min) * (out_max - out_min) / (in_max - in_min)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Tidak bisa membuka kamera.")
        sys.exit(1)

    DIST_MIN = 25
    DIST_MAX = 220

    prev_set_time = 0
    smooth_every = 0.03  

    with mp_hands.Hands(max_num_hands=1,
                        min_detection_confidence=0.6,
                        min_tracking_confidence=0.6) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            vol_percent = None

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]

                x1 = int(hand_landmarks.landmark[4].x * w)
                y1 = int(hand_landmarks.landmark[4].y * h)
                x2 = int(hand_landmarks.landmark[8].x * w)
                y2 = int(hand_landmarks.landmark[8].y * h)

                cv2.circle(frame, (x1, y1), 8, (0, 255, 0), -1)
                cv2.circle(frame, (x2, y2), 8, (0, 255, 0), -1)
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                dist = math.hypot(x2 - x1, y2 - y1)

                vol_percent = int(map_value(dist, DIST_MIN, DIST_MAX, 0, 100))

                if is_windows and time.time() - prev_set_time > smooth_every:
                    target_db = map_value(vol_percent, 0, 100, vol_min, vol_max)
                    try:
                        volume.SetMasterVolumeLevel(target_db, None)
                    except Exception:
                        pass
                    prev_set_time = time.time()

                bar_h = int(map_value(vol_percent, 0, 100, h - 40, 60))
                cv2.rectangle(frame, (30, 60), (60, h - 40), (255, 255, 255), 2)
                cv2.rectangle(frame, (30, bar_h), (60, h - 40), (0, 255, 0), -1)
                cv2.putText(frame, f'{vol_percent} %', (25, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            cv2.putText(frame, 'Tutup jempol–telunjuk = kecilkan volume | Jauhkan = besarkan',
                        (80, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

            cv2.imshow("Hand Volume Control (q untuk keluar)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()