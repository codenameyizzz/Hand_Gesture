import cv2
import numpy as np
import math
import time
import sys
import platform
import os

import mediapipe as mp
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_face = mp.solutions.face_detection

from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision


is_windows = (platform.system().lower() == "windows")
if is_windows:
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    try:
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        vol_min, vol_max, _ = volume.GetVolumeRange()
    except Exception as e:
        volume = None
        vol_min, vol_max = -65.25, 0.0

def map_value(x, in_min, in_max, out_min, out_max):
    x = max(min(x, in_max), in_min)
    return out_min + (x - in_min) * (out_max - out_min) / (in_max - in_min)

def draw_hud(frame, mode_text):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0,0), (w,40), (0,0,0), -1)
    cv2.putText(frame, f"[1] Hand  [2] Face  [3] Skin  [4] Objects(cup/glass)   (Mode: {mode_text})   [Q] Quit",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)


def process_hand_volume(frame, hands, state):
    # Kalibrasi awal
    DIST_MIN = state.get("DIST_MIN", 25)
    DIST_MAX = state.get("DIST_MAX", 220)
    smooth_every = state.get("smooth_every", 0.03)

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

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

        now = time.time()
        if is_windows and volume is not None:
            if now - state.get("prev_set_time", 0) > smooth_every:
                target_db = map_value(vol_percent, 0, 100, vol_min, vol_max)
                try:
                    volume.SetMasterVolumeLevel(target_db, None)
                except Exception:
                    pass
                state["prev_set_time"] = now

        # Bar visual
        bar_h = int(map_value(vol_percent, 0, 100, h - 40, 60))
        cv2.rectangle(frame, (30, 60), (60, h - 40), (255, 255, 255), 2)
        cv2.rectangle(frame, (30, bar_h), (60, h - 40), (0, 255, 0), -1)
        cv2.putText(frame, f'{vol_percent} %', (25, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    return frame

def process_face_detection(frame, face_detector):
    # MediaPipe face_detection memberi bounding box relatif (xmin,ymin,w,h)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_detector.process(rgb)

    if result.detections:
        for det in result.detections:
            # Ambil bbox
            bbox = det.location_data.relative_bounding_box
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            # Koreksi jika keluar frame
            x = max(0, x); y = max(0, y)
            bw = min(bw, w - x); bh = min(bh, h - y)

            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 200, 255), 2)
            # Skor deteksi
            score = det.score[0] if det.score else 0.0
            cv2.putText(frame, f"face {score:.2f}", (x, max(0, y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    return frame

def process_skin_detector(frame, state):
    """
    Segmentasi kulit sederhana:
    - HSV in-range
    - YCrCb in-range
    - Kombinasi mask + morphological opening
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

    lower_hsv = np.array([0, 40, 60], dtype=np.uint8)
    upper_hsv = np.array([25, 180, 255], dtype=np.uint8)

    lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
    upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)

    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)
    mask_ycc = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

    mask = cv2.bitwise_and(mask_hsv, mask_ycc)

    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = frame.copy()
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 500:  # threshold kecil
            x, y, bw, bh = cv2.boundingRect(c)
            cv2.rectangle(overlay, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
            cv2.putText(overlay, "skin area", (x, max(0, y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    small = cv2.resize(mask, (0,0), fx=0.3, fy=0.3)
    small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    h, w = frame.shape[:2]
    sh, sw = small.shape[:2]
    overlay[10:10+sh, w-sw-10:w-10] = small
    cv2.rectangle(overlay, (w-sw-10, 10), (w-10, 10+sh), (255,255,255), 1)
    cv2.putText(overlay, "skin mask", (w-sw-8-100, 10+sh+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    info = compute_skin_labels(frame, mask)
    if info is not None:
        # Teks label
        label = f"Tone: {info['mst_label']} (MST {info['mst_id']}) | Color: {info['color_name']}"
        cv2.putText(overlay, label, (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        sw = 120; sh = 40
        bx, by = 20, 80
        cv2.rectangle(overlay, (bx, by), (bx+sw, by+sh), info['mean_bgr'], -1)
        cv2.rectangle(overlay, (bx, by), (bx+sw, by+sh), (255,255,255), 2)

        stat = f"L:{info['L']:.1f} H:{info['H']} S:{info['S']} V:{info['V']}"
        cv2.putText(overlay, stat, (bx+sw+10, by+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 2)
        
    return overlay

def classify_mst_from_L(L):
    """
    Klasifikasi kasar berbasis Lightness (Lab L in [0..100]) → Monk Skin Tone (MST) 1..10.
    Rentang ini perlu kalibrasi cahaya nyata; ini baseline yang cukup robust.
    """
    if L >= 85:   return 2, "Very Light"
    if L >= 75:   return 3, "Light"
    if L >= 65:   return 4, "Light"
    if L >= 55:   return 5, "Light-Medium"
    if L >= 47:   return 6, "Medium"
    if L >= 40:   return 7, "Tan / Medium-Deep"
    if L >= 33:   return 8, "Deep"
    if L >= 26:   return 9, "Deep"
    return 10, "Very Deep"

def name_color_from_hsv(H, S, V):
    """
    Nama warna simpel untuk kulit (deskriptif, bukan rasial).
    H:0..179, S:0..255, V:0..255
    """
    if V < 45:
        return "deep brown"
    if S < 30:
        return "beige" if V > 70 else "soft brown"
    if 0 <= H <= 25:
        if V > 75 and S >= 70:
            return "peach"
        if 55 <= V <= 75:
            return "tan"
        return "brown"
    if S >= 80 and V >= 70:
        return "warm tan"
    return "brown"

def compute_skin_labels(frame, mask):
    """
    Hitung rata-rata warna di area kulit & beri label tone + nama warna.
    Return: dict dengan (mst_id, mst_label, color_name, mean_bgr)
    """
    ys, xs = np.where(mask > 0)
    if len(xs) < 500:
        return None 

    skin_pixels = frame[ys, xs]  # BGR
    mean_bgr = skin_pixels.mean(axis=0).astype(np.uint8)

    # Konversi ke Lab & HSV untuk statistik
    mean_patch = np.uint8([[mean_bgr]])
    mean_lab = cv2.cvtColor(mean_patch, cv2.COLOR_BGR2Lab)[0,0]  # L,a,b
    mean_hsv = cv2.cvtColor(mean_patch, cv2.COLOR_BGR2HSV)[0,0]  # H,S,V

    L = float(mean_lab[0]) * (100.0/255.0)  # OpenCV Lab L ada di 0..255 → skala 0..100
    H, S, V = int(mean_hsv[0]), int(mean_hsv[1]), int(mean_hsv[2])

    mst_id, mst_label = classify_mst_from_L(L)
    color_name = name_color_from_hsv(H, S, V)

    return {
        "mst_id": mst_id,
        "mst_label": mst_label,
        "color_name": color_name,
        "mean_bgr": (int(mean_bgr[0]), int(mean_bgr[1]), int(mean_bgr[2])),
        "L": L, "H": H, "S": S, "V": V
    }

# ---------- Object Detector (mode 4) ----------
TARGET_CLASSES = {"cup", "wine glass"}  # tambah "bottle" kalau mau
MODEL_PATH = r"D:\Hand_Gesture\models\efficientdet_lite0.tflite"  # sesuaikan path

def init_object_detector(score_thresh=0.4):
    if not os.path.exists(MODEL_PATH):
        print(f"Model tidak ditemukan: {MODEL_PATH}")
        return None
    base_opts = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    det_opts = mp_vision.ObjectDetectorOptions(
        base_options=base_opts,
        score_threshold=score_thresh,
        max_results=5
    )
    return mp_vision.ObjectDetector.create_from_options(det_opts)

def process_object_detector(frame, detector):
    if detector is None:
        return frame

    h, w = frame.shape[:2]
    # MediaPipe Tasks pakai image MP, bukan numpy langsung
    # mp_image = mp_vision.Image(image_format=mp_vision.ImageFormat.SRGB, data=frame)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp_vision.Image(image_format=mp_vision.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    count = 0
    if result and result.detections:
        for det in result.detections:
            # Ambil kategori terbaik
            if not det.categories:
                continue
            cat = det.categories[0]
            name = (cat.category_name or "").lower()
            score = cat.score or 0.0

            if name not in TARGET_CLASSES:
                continue

            # BBox relatif → piksel
            rb = det.bounding_box
            x1 = max(0, int(rb.origin_x))
            y1 = max(0, int(rb.origin_y))
            x2 = min(w-1, int(rb.origin_x + rb.width))
            y2 = min(h-1, int(rb.origin_y + rb.height))

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 2)
            cv2.putText(frame, f"{name} {score:.2f}", (x1, max(0, y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,180,255), 2)
            count += 1

    cv2.putText(frame, f"Detected: {count}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,180,255), 2)
    return frame


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Tidak bisa membuka kamera.")
        sys.exit(1)

    cap.set(3, 640)
    cap.set(4, 480)

    mode = 1  # 1: hand volume, 2: face, 3: skin
    state = {"prev_set_time": 0.0, "DIST_MIN": 25, "DIST_MAX": 220, "smooth_every": 0.03}

    # Init MediaPipe contexts
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.6)
    face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)
    obj_detector = init_object_detector(score_thresh=0.4)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            if mode == 1:
                frame = process_hand_volume(frame, hands, state)
                draw_hud(frame, "Hand Volume")
                cv2.putText(frame, "Jempol–Telunjuk: dekat=lebih kecil, jauh=lebih besar", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)
            elif mode == 2:
                frame = process_face_detection(frame, face_detector)
                draw_hud(frame, "Face Detection")
            elif mode == 3:
                frame = process_skin_detector(frame, state)
                draw_hud(frame, "Skin Detector (HSV + YCrCb)")
            elif mode == 4:
                frame = process_object_detector(frame, obj_detector)
                draw_hud(frame, "Object Detector (cup / wine glass)")

            cv2.imshow("Gesture & Vision App (Q keluar)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('1'):
                mode = 1
            elif key == ord('2'):
                mode = 2
            elif key == ord('3'):
                mode = 3
            elif key == ord('4'):
                mode = 4

    finally:
        hands.close()
        face_detector.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()