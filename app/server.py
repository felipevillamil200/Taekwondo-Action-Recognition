from flask import Flask, render_template, Response, jsonify, request
import cv2, collections, numpy as np, torch, os, time
from models.pose_detector.pose_wrapper import PoseExtractor
from models.classifier.infer import ActionInfer

ROOT = os.getcwd()
app = Flask(__name__, template_folder=os.path.join(ROOT, 'templates'), static_folder=os.path.join(ROOT, 'static'))
app.config['UPLOAD_FOLDER'] = os.path.join(ROOT, 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

CLASS_NAMES = ["idle","guard","front_kick","roundhouse_kick","punch","step"]
FRIENDLY = {
    "idle": "Reposo",
    "guard": "Guardia",
    "front_kick": "Patada frontal",
    "roundhouse_kick": "Patada circular",
    "punch": "Puño",
    "step": "Paso"
}

pose = PoseExtractor()
infer = ActionInfer(os.path.join(ROOT, "models/weights/action_lstm.pt"), class_names=CLASS_NAMES)

# Estado global para UI
LAST_LABEL = "waiting"
LAST_PROBS = [0.0 for _ in CLASS_NAMES]
EMA_PROBS = np.zeros(len(CLASS_NAMES), dtype=np.float32)
FPS = 0.0
MOTION = False  # hay persona moviéndose?

# ---------- Parámetros de calibración (puedes afinarlos) ----------
WIN = 16            # ventana temporal (más chico = más reactivo)
EMA_ALPHA = 0.7     # suavizado de probabilidades (0..1)
MIN_CONF = 0.25     # umbral de confianza para mostrar etiqueta
MOVE_THRESH = 0.006 # umbral de movimiento de pose (promedio |Δkeypoints|)
NOPOSE_IS_STATIC = True  # si no hay persona, mantener barras quietas
# -----------------------------------------------------------------

def gen_stream(src=0):
    global LAST_LABEL, LAST_PROBS, EMA_PROBS, FPS, MOTION
    try:
        src = int(src)
    except:
        src = 0

    cap = cv2.VideoCapture(src)
    buf = collections.deque(maxlen=WIN)
    t0, frames = time.time(), 0
    last_pose = None  # (33,3) última pose válida

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frames += 1
        if frames % 10 == 0:
            FPS = frames / max(1e-6, (time.time() - t0))

        # --- Pose actual ---
        kp = pose.keypoints(frame)              # (33,3) o ceros si no hay persona
        no_person = bool(np.allclose(kp, 0.0))  # MediaPipe no detectó cuerpo

        # --- Detección de movimiento real ---
        movement = 0.0
        if not no_person and last_pose is not None and not np.allclose(last_pose, 0.0):
            movement = float(np.mean(np.abs(kp - last_pose)))
        last_pose = kp.copy()

        # ¿hay movimiento significativo?
        MOTION = (not no_person) and (movement >= MOVE_THRESH)

        # Política de actualización:
        # - Si no hay persona -> congelamos barras (no alimentamos el buffer).
        # - Si hay persona pero sin movimiento -> mantenemos EMA (no inferimos).
        # - Solo si hay movimiento -> alimentamos buffer y, cuando se llene, inferimos.
        if no_person and NOPOSE_IS_STATIC:
            # Opcional: etiqueta informativa
            label_txt = "Sin persona"
            cv2.putText(frame, label_txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        else:
            # Alimentar/usar buffer solo si hay movimiento
            if MOTION:
                feats = kp.flatten()
                buf.append(feats)

                if len(buf) == WIN:
                    seq = np.stack(list(buf))
                    _, _, probs = infer.predict_window(seq)

                    # suavizado exponencial
                    EMA_PROBS = EMA_ALPHA * np.array(probs) + (1 - EMA_ALPHA) * EMA_PROBS
                    LAST_PROBS = EMA_PROBS.tolist()

                    # etiqueta + umbral de confianza
                    top_idx = int(np.argmax(EMA_PROBS))
                    top_conf = float(EMA_PROBS[top_idx])
                    if top_conf < MIN_CONF:
                        LAST_LABEL = "Sin acción confiable"
                        prob_txt = top_conf
                    else:
                        LAST_LABEL = FRIENDLY.get(CLASS_NAMES[top_idx], CLASS_NAMES[top_idx])
                        prob_txt = top_conf
            # si hay persona pero no movimiento -> no tocamos LAST_PROBS / LAST_LABEL

        # Overlay
        cv2.putText(frame, f"{LAST_LABEL}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        ret, jpeg = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html', classes=CLASS_NAMES, friendly=FRIENDLY)

@app.route('/video_feed')
def video_feed():
    src = request.args.get('src', default='0')
    return Response(gen_stream(src), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.get('/current')
def current_state():
    return jsonify({
        'label': LAST_LABEL,
        'probs': LAST_PROBS,
        'classes': CLASS_NAMES,
        'fps': round(FPS, 2),
        'motion': MOTION,
        'demo': (not infer.loaded_ok)
    })

@app.post('/predict_clip')
def predict_clip():
    if 'file' not in request.files:
        return jsonify({'ok': False, 'error': 'no file'}), 400
    f = request.files['file']
    if f.filename == '':
        return jsonify({'ok': False, 'error': 'empty filename'}), 400

    save_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{int(time.time())}_{f.filename}")
    f.save(save_path)

    cap = cv2.VideoCapture(save_path)
    if not cap.isOpened():
        return jsonify({'ok': False, 'error': 'cannot open video'}), 400

    buf = collections.deque(maxlen=WIN)
    events = []
    dist = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    conf_sum = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    total_windows = 0
    last_pose = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kp = pose.keypoints(frame)
        no_person = bool(np.allclose(kp, 0.0))
        # Actualiza solo si hay persona y movimiento
        movement = 0.0
        if not no_person and last_pose is not None and not np.allclose(last_pose, 0.0):
            movement = float(np.mean(np.abs(kp - last_pose)))
        last_pose = kp.copy()

        if no_person or movement < MOVE_THRESH:
            continue

        buf.append(kp.flatten())
        if len(buf) == WIN:
            seq = np.stack(list(buf))
            label, prob, probs = infer.predict_window(seq)
            total_windows += 1
            dist[np.argmax(probs)] += 1
            conf_sum += np.array(probs, dtype=np.float32)
            events.append({'label': label, 'conf': float(prob)})

    cap.release()
    if total_windows == 0:
        return jsonify({'ok': False, 'error': 'video too short or no motion detected'}), 400

    conf_avg = (conf_sum / total_windows).tolist()
    top_class = CLASS_NAMES[int(np.argmax(dist))]
    return jsonify({
        'ok': True,
        'file': os.path.basename(save_path),
        'top_class': top_class,
        'windows': total_windows,
        'distribution': dist.tolist(),
        'conf_avg': conf_avg,
        'classes': CLASS_NAMES,
        'events': events[:100],
        'friendly': FRIENDLY
    })

if __name__ == '__main__':
    app.run(debug=True)
