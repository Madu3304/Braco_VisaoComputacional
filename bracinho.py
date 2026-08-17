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

# --- BAIXAR MODELO DO MEDIAPIPE SE NÃO EXISTIR ---
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Baixando modelo hand_landmarker.task...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Download concluído!")

# --- CONFIGURAÇÃO DE COMUNICAÇÃO ---
ESP32_WS_URL = "ws://192.168.4.1/RobotArmInput"

try:
    ws = websocket.WebSocket()
    ws.connect(ESP32_WS_URL)
    print("Conectado ao ESP32 com sucesso!")
except Exception as e:
    print(f"Aviso: Não foi possível conectar ao ESP32 ({e}). Executando em modo teste local.")
    ws = None

def send_servo_command(servo_name, angle):
    if ws:
        try:
            ws.send(f"{servo_name},{int(angle)}")
        except Exception:
            pass

# --- CONFIGURAÇÃO DA MÉDIA MÓVEL (SUAVIZAÇÃO) ---
WINDOW_SIZE = 5
wrist_x_history = deque(maxlen=WINDOW_SIZE)
wrist_y_history = deque(maxlen=WINDOW_SIZE)
pinch_dist_history = deque(maxlen=WINDOW_SIZE)

def get_moving_average(history_deque, new_value):
    history_deque.append(new_value)
    return sum(history_deque) / len(history_deque)

# --- DETECÇÃO POR COR (HSV) ---
LOWER_RED_1 = np.array([0, 120, 70])
UPPER_RED_1 = np.array([10, 255, 255])
LOWER_RED_2 = np.array([170, 120, 70])
UPPER_RED_2 = np.array([180, 255, 255])

# --- INICIALIZAÇÃO DO DETECTOR DE MÃOS (NOVA API) ---
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
last_gripper_state = None
last_send_time = time.time()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Detecção por Cor HSV
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv_frame, LOWER_RED_1, UPPER_RED_1)
    mask2 = cv2.inRange(hsv_frame, LOWER_RED_2, UPPER_RED_2)
    mask = mask1 + mask2
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 500:
            x_box, y_box, w_box, h_box = cv2.boundingRect(largest_contour)
            cv2.rectangle(frame, (x_box, y_box), (x_box + w_box, y_box + h_box), (0, 255, 0), 2)
            cv2.putText(frame, "Objeto", (x_box, y_box - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Detecção de Mão
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    if detection_result.hand_landmarks:
        hand_landmarks = detection_result.hand_landmarks[0]

        # Landmark 0: Pulso | Landmark 4: Polegar | Landmark 8: Indicador
        raw_wrist_x = hand_landmarks[0].x * w
        raw_wrist_y = hand_landmarks[0].y * h
        thumb = hand_landmarks[4]
        index = hand_landmarks[8]

        raw_dist = math.hypot((index.x - thumb.x) * w, (index.y - thumb.y) * h)

        smooth_wrist_x = get_moving_average(wrist_x_history, raw_wrist_x)
        smooth_wrist_y = get_moving_average(wrist_y_history, raw_wrist_y)
        smooth_dist = get_moving_average(pinch_dist_history, raw_dist)

        base_angle = np.interp(smooth_wrist_x, [50, w - 50], [0, 180])
        shoulder_angle = np.interp(smooth_wrist_y, [50, h - 50], [180, 0])

        if smooth_dist < 45:
            gripper_state = "CLOSE"
            gripper_angle = 0
        elif smooth_dist > 90:
            gripper_state = "OPEN"
            gripper_angle = 180
        else:
            gripper_state = last_gripper_state
            gripper_angle = None

        current_time = time.time()
        if current_time - last_send_time > 0.06:
            send_servo_command("Base", base_angle)
            send_servo_command("Shoulder", shoulder_angle)
            if gripper_state != last_gripper_state and gripper_angle is not None:
                send_servo_command("Gripper", gripper_angle)
                last_gripper_state = gripper_state
            last_send_time = current_time

        cv2.circle(frame, (int(smooth_wrist_x), int(smooth_wrist_y)), 10, (255, 0, 255), -1)
        cv2.putText(frame, f"Garra: {gripper_state} | Base: {int(base_angle)} | Ombro: {int(shoulder_angle)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

    cv2.imshow("Braco Robotico - Visao Computacional", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if ws:
    ws.close()