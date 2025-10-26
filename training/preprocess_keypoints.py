import os
import cv2
import numpy as np
import mediapipe as mp

# === CONFIGURACIÓN ===
DATA_DIR = "data"  # Carpeta donde tienes subcarpetas por clase
OUT_X = "training/X.npy"
OUT_Y = "training/y.npy"
SEQ_LEN = 32

pose = mp.solutions.pose.Pose(static_image_mode=False,
                              model_complexity=1,
                              min_detection_confidence=0.5,
                              min_tracking_confidence=0.5)

def extract_keypoints(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)
        if not result.pose_landmarks:
            frames.append(np.zeros((33, 3)))
        else:
            kp = np.array([[lm.x, lm.y, lm.visibility] for lm in result.pose_landmarks.landmark])
            frames.append(kp)
    cap.release()
    return np.array(frames, dtype=np.float32)

X, y = [], []
label_map = {}

for idx, action in enumerate(sorted(os.listdir(DATA_DIR))):
    folder = os.path.join(DATA_DIR, action)
    if not os.path.isdir(folder):
        continue
    label_map[idx] = action
    for file in os.listdir(folder):
        if not file.endswith(('.mp4', '.avi', '.mov')):
            continue
        video_path = os.path.join(folder, file)
        keypoints = extract_keypoints(video_path)
        # Ventanas de 32 frames
        for i in range(0, len(keypoints) - SEQ_LEN, SEQ_LEN // 2):
            seq = keypoints[i:i+SEQ_LEN].reshape(SEQ_LEN, -1)
            X.append(seq)
            y.append(idx)
    print(f"Procesada clase {action} ({len(X)} muestras acumuladas)")

X, y = np.array(X), np.array(y)
np.save(OUT_X, X)
np.save(OUT_Y, y)
print(f"✅ Guardado: {OUT_X}, {OUT_Y}")
print("Etiquetas:", label_map)
