import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import websocket
import math
import time
from collections import deque
import urllib.request

# --- MODELOS DO MEDIAPIPE (MÃOS + CORPO) ---
HAND_MODEL_PATH = "hand_landmarker.task"
POSE_MODEL_PATH = "pose_landmarker_lite.task"

def download_model(url, target_path):
    if not os.path.exists(target_path):
        print(f"Baixando {target_path}...")
        urllib.request.urlretrieve(url, target_path)
        print(f"Download de {target_path} concluído!")

download_model("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", HAND_MODEL_PATH)
download_model("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task", POSE_MODEL_PATH)

# --- GERENCIADOR WEBSOCKET COM RECONEXÃO AUTOMÁTICA ---
class ESP32WebSocketManager:
    def __init__(self, url):
        self.url = url
        self.ws = None
        self.last_reconnect_attempt = 0
        self.reconnect_interval = 2.0  # Segundos entre tentativas

    def is_connected(self):
        return self.ws is not None and self.ws.connected

    def connect(self):
        now = time.time()
        if not self.is_connected() and (now - self.last_reconnect_attempt > self.reconnect_interval):
            self.last_reconnect_attempt = now
            try:
                self.ws = websocket.WebSocket()
                self.ws.settimeout(0.5)
                self.ws.connect(self.url)
                print(f"[WS] Conectado ao ESP32 ({self.url})!")
            except Exception:
                self.ws = None

    def send(self, message):
        if self.is_connected():
            try:
                self.ws.send(message)
                return True
            except Exception:
                self.ws = None
                return False
        else:
            self.connect()
            return False

    def close(self):
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass

ESP32_WS_URL = "ws://192.168.4.1/RobotArmInput"
comm = ESP32WebSocketManager(ESP32_WS_URL)
comm.connect()

# --- FILTROS DE MÉDIA MÓVEL ---
WINDOW_SIZE = 5
history = {
    "base": deque(maxlen=WINDOW_SIZE),
    "shoulder": deque(maxlen=WINDOW_SIZE),
    "elbow": deque(maxlen=WINDOW_SIZE),
    "pinch": deque(maxlen=WINDOW_SIZE)
}

def smooth(key, val):
    history[key].append(val)
    return sum(history[key]) / len(history[key])

# --- CÁLCULO DE ÂNGULO ENTRE VETORES 2D ---
def calculate_angle(a, b, c):
    """
    Calcula o ângulo no ponto b entre os vetores (a - b) e (c - b) em graus.
    """
    ba = np.array([a[0] - b[0], a[1] - b[1]])
    bc = np.array([c[0] - b[0], c[1] - b[1]])

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba == 0 or norm_bc == 0:
        return 90.0

    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine_angle)))

# --- DETECTORES MEDIAPIPE ---
hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
    num_hands=1
)
pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
    num_poses=1
)

hand_detector = vision.HandLandmarker.create_from_options(hand_options)
pose_detector = vision.PoseLandmarker.create_from_options(pose_options)

cap = cv2.VideoCapture(0)

# Variáveis de Calibração
calibrating = True
calib_start_time = time.time()
calib_duration = 3.0
calib_x_min, calib_x_max = 9999.0, 0.0
calib_y_min, calib_y_max = 9999.0, 0.0

# Estado de Controle
last_gripper_state = None
last_send_time = time.time()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    hand_result = hand_detector.detect(mp_image)
    pose_result = pose_detector.detect(mp_image)

    wrist_detected = False
    hand_detected = False
    body_detected = False

    raw_wrist_x, raw_wrist_y = 0.0, 0.0
    shoulder_angle_cmd = 90
    elbow_angle_cmd = 90
    base_angle_cmd = 90

    # 1. Rastreamento Articular Corporal (Ombro - Cotovelo - Pulso)
    if pose_result.pose_landmarks:
        body_landmarks = pose_result.pose_landmarks[0]

        # Braço direito: 12 (Ombro), 14 (Cotovelo), 16 (Pulso)
        sh = body_landmarks[12]
        el = body_landmarks[14]
        wr = body_landmarks[16]

        if sh.visibility > 0.5 and el.visibility > 0.5 and wr.visibility > 0.5:
            body_detected = True
            wrist_detected = True

            sh_pt = (sh.x * w, sh.y * h)
            el_pt = (el.x * w, el.y * h)
            wr_pt = (wr.x * w, wr.y * h)

            raw_wrist_x, raw_wrist_y = wr_pt[0], wr_pt[1]

            # Ângulo real de flexão do cotovelo (0 a 180 graus)
            elbow_angle = calculate_angle(sh_pt, el_pt, wr_pt)

            # Ângulo de elevação do ombro em relação ao eixo horizontal
            sh_elevation = np.degrees(np.arctan2(el_pt[1] - sh_pt[1], el_pt[0] - sh_pt[0]))
            shoulder_angle = np.interp(sh_elevation, [-60, 90], [180, 0])

            elbow_angle_cmd = int(np.clip(smooth("elbow", elbow_angle), 0, 180))
            shoulder_angle_cmd = int(np.clip(smooth("shoulder", shoulder_angle), 0, 180))

            # Desenho das articulações
            cv2.line(frame, (int(sh_pt[0]), int(sh_pt[1])), (int(el_pt[0]), int(el_pt[1])), (0, 255, 255), 3)
            cv2.line(frame, (int(el_pt[0]), int(el_pt[1])), (int(wr_pt[0]), int(wr_pt[1])), (0, 255, 255), 3)
            for pt in [sh_pt, el_pt, wr_pt]:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)

    # 2. Rastreamento da Garra e Fallback do Pulso pela Mão
    gripper_angle_cmd = None
    gripper_state = last_gripper_state

    if hand_result.hand_landmarks:
        hand_detected = True
        hl = hand_result.hand_landmarks[0]

        # Se o corpo não foi visível, usa o pulso da mão como base
        if not wrist_detected:
            raw_wrist_x = hl[0].x * w
            raw_wrist_y = hl[0].y * h
            wrist_detected = True

        thumb = hl[4]
        index = hl[8]
        raw_dist = math.hypot((index.x - thumb.x) * w, (index.y - thumb.y) * h)
        smooth_dist = smooth("pinch", raw_dist)

        if smooth_dist < 40:
            gripper_state = "CLOSE"
            gripper_angle_cmd = 0
        elif smooth_dist > 85:
            gripper_state = "OPEN"
            gripper_angle_cmd = 180

    # 3. Etapa de Calibração de Alcance
    if calibrating:
        elapsed = time.time() - calib_start_time
        if wrist_detected:
            calib_x_min = min(calib_x_min, raw_wrist_x)
            calib_x_max = max(calib_x_max, raw_wrist_x)
            calib_y_min = min(calib_y_min, raw_wrist_y)
            calib_y_max = max(calib_y_max, raw_wrist_y)

        rem = max(0.0, calib_duration - elapsed)
        cv2.putText(frame, f"CALIBRANDO: Movimente o braco ({rem:.1f}s)", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

        if elapsed >= calib_duration:
            # Proteção caso a pessoa não tenha se movido ou não foi detectada
            if (calib_x_max - calib_x_min) < 80:
                calib_x_min = 50
                calib_x_max = w - 50
            if (calib_y_max - calib_y_min) < 80:
                calib_y_min = 50
                calib_y_max = h - 50
            calibrating = False
            print(f"Calibração Concluída -> X:[{calib_x_min:.1f}, {calib_x_max:.1f}] Y:[{calib_y_min:.1f}, {calib_y_max:.1f}]")
    else:
        # 4. Mapeamento dos Ângulos baseado na Calibração
        if wrist_detected:
            sm_x = smooth("base", raw_wrist_x)
            base_angle_cmd = int(np.clip(np.interp(sm_x, [calib_x_min, calib_x_max], [0, 180]), 0, 180))

            # Se não detectou o esqueleto completo do braço, interpola ombro por altura Y
            if not body_detected:
                sm_y = smooth("shoulder", raw_wrist_y)
                shoulder_angle_cmd = int(np.clip(np.interp(sm_y, [calib_y_min, calib_y_max], [180, 0]), 0, 180))

            # 5. Envio de Comandos via WebSocket (a cada 50ms)
            now = time.time()
            if now - last_send_time > 0.05:
                comm.send(f"Base,{base_angle_cmd}")
                comm.send(f"Shoulder,{shoulder_angle_cmd}")
                comm.send(f"Elbow,{elbow_angle_cmd}")

                if gripper_angle_cmd is not None and gripper_state != last_gripper_state:
                    comm.send(f"Gripper,{gripper_angle_cmd}")
                    last_gripper_state = gripper_state

                last_send_time = now

        # 6. Diagnóstico e Feedback Visual em Tela
        status_color = (0, 255, 0) if comm.is_connected() else (0, 0, 255)
        status_text = "ESP32: ON" if comm.is_connected() else "ESP32: OFF (Reconectando...)"
        cv2.putText(frame, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        if not wrist_detected:
            cv2.rectangle(frame, (10, h - 60), (450, h - 20), (0, 0, 180), -1)
            cv2.putText(frame, "NENHUM MEMBRO DETECTADO", (20, h - 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        else:
            tracking_msg = "Pose Completa" if body_detected else "Modo Somente Pulso"
            cv2.putText(frame, f"Modo: {tracking_msg}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
            cv2.putText(frame, f"B:{base_angle_cmd} O:{shoulder_angle_cmd} C:{elbow_angle_cmd} G:{gripper_state}",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Braco Robotico - Visao Computacional", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        # Permite recalibrar a qualquer momento no estande
        calibrating = True
        calib_start_time = time.time()
        calib_x_min, calib_x_max = 9999.0, 0.0
        calib_y_min, calib_y_max = 9999.0, 0.0

cap.release()
cv2.destroyAllWindows()
comm.close()