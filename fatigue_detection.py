# ============================================================
# DRIVER FATIGUE DETECTION ENGINE & WEBSOCKET BRIDGE
# 
# Combines:
#   - ESP32 + MAX30100 Serial Telemetry (with demo fallback)
#   - Camera MediaPipe Landmark Detection (EAR, PERCLOS, Head Pitch, Blinks)
#   - Dempster-Shafer Evidential Fusion Engine
#   - Real-Time WebSocket Server (0.0.0.0:8765) to React Dashboard
# ============================================================

import cv2
import mediapipe as mp
import time
import math
import random
import numpy as np
import pygame
import json
import asyncio
import threading
import base64
import websockets
import sys
import os

from chassis_integration import ChassisFatigueController

# Optional pyserial for ESP32 connection
try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


# ============================================================
# CONFIGURATION
# ============================================================

CAMERA_INDEX = 0
WEBSOCKET_HOST = "0.0.0.0"
WEBSOCKET_PORT = 8765
ESP32_BAUD = 115200
CHASSIS_SERIAL_PORT = os.getenv("CHASSIS_SERIAL_PORT", "COM12").upper()

# Fatigue thresholds (from original code)
THRESHOLD_DROWSY = 0.40
THRESHOLD_CRITICAL = 0.70

# Eye detection
EAR_THRESHOLD = 0.20

# Microsleep
MICROSLEEP_FRAMES = 15

# PERCLOS
PERCLOS_WINDOW_SEC = 60
FPS = 30
PERCLOS_BUFFER_LEN = PERCLOS_WINDOW_SEC * FPS


# ============================================================
# MEDIAPIPE LANDMARK INDICES
# ============================================================

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308

NOSE_TIP = 1
CHIN = 152
LEFT_EYE_L = 263
RIGHT_EYE_R = 33
LEFT_MOUTH = 287
RIGHT_MOUTH = 57


# ============================================================
# PHYSIOLOGICAL TELEMETRY STATE
# ============================================================

sim_bpm = 72.0
sim_spo2 = 98.0
sim_rmssd = 45.0
sim_bpm_z = 0.0
sim_rmssd_z = 0.0

esp32_connected = False
esp32_port_name = None


def smooth_change(current, minimum, maximum, step):
    change = random.uniform(-step, step)
    new_value = current + change
    if new_value < minimum:
        new_value = minimum + random.uniform(0, step)
    if new_value > maximum:
        new_value = maximum - random.uniform(0, step)
    return new_value


def generate_demo_physiology():
    global sim_bpm, sim_spo2, sim_rmssd, sim_bpm_z, sim_rmssd_z

    sim_bpm = smooth_change(sim_bpm, 68.0, 78.0, 1.5)
    sim_spo2 = smooth_change(sim_spo2, 97.0, 99.0, 0.15)
    sim_rmssd = smooth_change(sim_rmssd, 35.0, 55.0, 2.0)
    sim_bpm_z = smooth_change(sim_bpm_z, -0.5, 0.5, 0.08)
    sim_rmssd_z = smooth_change(sim_rmssd_z, -0.5, 0.5, 0.08)

    return {
        "bpm": round(sim_bpm, 1),
        "spo2": round(sim_spo2, 1),
        "rmssd": round(sim_rmssd, 1),
        "bpm_z": round(sim_bpm_z, 2),
        "rmssd_z": round(sim_rmssd_z, 2),
        "rr_count": random.randint(55, 65),
        "calibrated": True,
        "resp_rate": round(smooth_change(15.0, 12.0, 18.0, 0.5), 1),
        "source": "simulated"
    }


esp32_features = generate_demo_physiology()


# Background reader thread for real ESP32 serial data if plugged in
def serial_reader_thread():
    global esp32_features, esp32_connected, esp32_port_name
    if not SERIAL_AVAILABLE:
        return

    while True:
        try:
            ports = list(serial.tools.list_ports.comports())
            target_port = None
            for p in ports:
                # Common USB serial chips used by ESP32 (CP210x, CH340, FTDI)
                desc = p.description.lower()
                if (
                    ("cp210" in desc or "ch340" in desc or "usb-serial" in desc
                     or "uart" in desc or "esp32" in desc)
                    and p.device.upper() != CHASSIS_SERIAL_PORT
                ):
                    target_port = p.device
                    break

            if target_port and target_port.upper() != CHASSIS_SERIAL_PORT:
                esp32_port_name = target_port
                print(f"[ESP32] Attempting connection on {target_port}...")
                with serial.Serial(target_port, ESP32_BAUD, timeout=2) as ser:
                    esp32_connected = True
                    print(f"[ESP32] Successfully connected to {target_port}")
                    while True:
                        line = ser.readline().decode('utf-8', errors='ignore').strip()
                        if line.startswith("{") and line.endswith("}"):
                            try:
                                data = json.loads(line)
                                if data.get("type") == "features":
                                    esp32_features = {
                                        "bpm": float(data.get("bpm", esp32_features["bpm"])),
                                        "spo2": float(data.get("spo2", esp32_features["spo2"])),
                                        "rmssd": float(data.get("rmssd", esp32_features["rmssd"])),
                                        "bpm_z": float(data.get("bpm_z", esp32_features["bpm_z"])),
                                        "rmssd_z": float(data.get("rmssd_z", esp32_features["rmssd_z"])),
                                        "rr_count": int(data.get("rr_count", esp32_features["rr_count"])),
                                        "calibrated": bool(data.get("calibrated", True)),
                                        "resp_rate": esp32_features.get("resp_rate", 15.0),
                                        "source": "hardware"
                                    }
                            except json.JSONDecodeError:
                                pass
            else:
                esp32_connected = False
        except Exception:
            esp32_connected = False
        time.sleep(3)


# ============================================================
# CAMERA FEATURES & FUSION STATE
# ============================================================

cam_features = {
    "perclos": 0.0,
    "blink_dur_mean": 150.0,
    "blink_rate": 0.0,
    "microsleep_flag": 0,
    "head_pitch": 0.0,
    "ear": 0.32,
    "mar": 14.0,
    "face_detected": False
}

fatigue_index = 0.0
fatigue_level = "Alert"
latest_frame_base64 = ""
latest_obstacle_frame_base64 = ""


# ============================================================
# EYE ASPECT RATIO
# ============================================================

def eye_aspect_ratio(landmarks, eye_pts, w, h):
    pts = []
    for idx in eye_pts:
        lm = landmarks[idx]
        pts.append((int(lm.x * w), int(lm.y * h)))

    A = math.dist(pts[1], pts[5])
    B = math.dist(pts[2], pts[4])
    C = math.dist(pts[0], pts[3])

    if C == 0:
        return 0

    return (A + B) / (2.0 * C)


# ============================================================
# MOUTH ASPECT RATIO
# ============================================================

def mouth_aspect_ratio(landmarks, w, h):
    top = landmarks[MOUTH_TOP]
    bottom = landmarks[MOUTH_BOTTOM]
    left = landmarks[MOUTH_LEFT]
    right = landmarks[MOUTH_RIGHT]

    vertical = math.dist(
        (top.x * w, top.y * h),
        (bottom.x * w, bottom.y * h)
    )

    horizontal = math.dist(
        (left.x * w, left.y * h),
        (right.x * w, right.y * h)
    )

    if horizontal == 0:
        return 0

    return (vertical / horizontal) * 50.0  # approximate opening scale


# ============================================================
# HEAD POSE ESTIMATION
# ============================================================

def estimate_head_pitch(landmarks, w, h):
    image_pts = np.array([
        (landmarks[NOSE_TIP].x * w, landmarks[NOSE_TIP].y * h),
        (landmarks[CHIN].x * w, landmarks[CHIN].y * h),
        (landmarks[LEFT_EYE_L].x * w, landmarks[LEFT_EYE_L].y * h),
        (landmarks[RIGHT_EYE_R].x * w, landmarks[RIGHT_EYE_R].y * h),
        (landmarks[LEFT_MOUTH].x * w, landmarks[LEFT_MOUTH].y * h),
        (landmarks[RIGHT_MOUTH].x * w, landmarks[RIGHT_MOUTH].y * h),
    ], dtype="double")

    model_pts = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ], dtype="double")

    focal = w
    center = (w / 2, h / 2)

    cam_mat = np.array([
        [focal, 0, center[0]],
        [0, focal, center[1]],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4, 1))

    success, rvec, tvec = cv2.solvePnP(
        model_pts,
        image_pts,
        cam_mat,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch = angles[0]
    return pitch


# ============================================================
# DEMPSTER-SHAFER FUSION
# ============================================================

def sensor_to_mass(score, sqi):
    score = max(0.0, min(1.0, score))
    sqi = max(0.0, min(1.0, sqi))

    mF = score * sqi
    mA = (1.0 - score) * sqi
    mU = 1.0 - sqi

    return mF, mA, mU


def dempster_combine(mF1, mA1, mU1, mF2, mA2, mU2):
    K = mF1 * mA2 + mA1 * mF2
    if K >= 0.99:
        return 0.5, 0.33, 0.33, 0.34

    norm = 1.0 - K

    mF12 = (mF1 * mF2 + mF1 * mU2 + mU1 * mF2) / norm
    mA12 = (mA1 * mA2 + mA1 * mU2 + mU1 * mA2) / norm
    mU12 = (mU1 * mU2) / norm

    total = mF12 + mA12
    if total == 0:
        return 0.0, 0.0, 0.0, mU12

    fi = mF12 / total
    return fi, mF12, mA12, mU12


# ============================================================
# COMPUTE FUSION
# ============================================================

def compute_fusion():
    global fatigue_index, fatigue_level

    # Physiological score
    rmssd_z = esp32_features["rmssd_z"]
    bpm_z = esp32_features["bpm_z"]

    hrv_raw_score = 0.7 * rmssd_z + 0.3 * (-bpm_z)
    hrv_score = 1.0 / (1.0 + math.exp(-hrv_raw_score))
    hrv_sqi = 1.0

    # Camera score
    perclos = cam_features["perclos"]
    blink_dur = cam_features["blink_dur_mean"]
    head_pitch = cam_features["head_pitch"]

    perclos_score = min(1.0, perclos / 20.0)
    blink_score = min(1.0, max(0.0, (blink_dur - 150.0) / 250.0))
    pitch_score = min(1.0, max(0.0, (-head_pitch) / 20.0))

    cam_score = 0.6 * perclos_score + 0.25 * blink_score + 0.15 * pitch_score
    cam_score = max(0.0, min(1.0, cam_score))
    cam_sqi = 1.0

    # Dempster-Shafer
    mF1, mA1, mU1 = sensor_to_mass(hrv_score, hrv_sqi)
    mF2, mA2, mU2 = sensor_to_mass(cam_score, cam_sqi)

    fi, mF, mA, mU = dempster_combine(mF1, mA1, mU1, mF2, mA2, mU2)

    # Microsleep override
    if cam_features["microsleep_flag"] == 1:
        fi = 1.0

    fatigue_index = fi

    if fi >= THRESHOLD_CRITICAL:
        fatigue_level = "Critical"
    elif fi >= THRESHOLD_DROWSY:
        fatigue_level = "Drowsy"
    else:
        fatigue_level = "Alert"

    return fi, mF, mA, mU


# ============================================================
# AUDIO ALERTS
# ============================================================

try:
    pygame.mixer.init()
    AUDIO_AVAILABLE = True
except Exception:
    AUDIO_AVAILABLE = False


def play_chime():
    if not AUDIO_AVAILABLE:
        return
    duration = 0.4
    freq = 800
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration))
    wave = (np.sin(2 * np.pi * freq * t) * 0.3 * 32767).astype(np.int16)
    wave = np.column_stack([wave, wave])
    sound = pygame.sndarray.make_sound(wave)
    sound.play()


def play_alarm():
    if not AUDIO_AVAILABLE:
        return
    duration = 0.6
    freq = 1200
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration))
    wave = (np.sin(2 * np.pi * freq * t) * 0.9 * 32767).astype(np.int16)
    wave = np.column_stack([wave, wave])
    sound = pygame.sndarray.make_sound(wave)
    sound.play()


def trigger_alert(level):
    if level == "Drowsy":
        print("\n[ALERT] Drowsiness detected - warning chime")
        play_chime()
    elif level == "Critical":
        print("\n[ALERT] CRITICAL FATIGUE DETECTED - alarm activated")
        play_alarm()


# ============================================================
# WEBSOCKET BROADCAST SERVER
# ============================================================

connected_clients = set()
ws_loop = None


chassis_controller = None

async def ws_handler(websocket):
    connected_clients.add(websocket)
    print(f"[WebSocket] Client connected: {websocket.remote_address}")
    try:
        async for message in websocket:
            try:
                incoming = json.loads(message)
            except (TypeError, json.JSONDecodeError):
                continue
            if incoming.get("type") == "driver_response" and incoming.get("response") == "awake":
                if chassis_controller is not None:
                    chassis_controller.acknowledge_driver()
                print("[SAFETY] Dashboard received driver acknowledgement.")
    finally:
        connected_clients.discard(websocket)
        print(f"[WebSocket] Client disconnected: {websocket.remote_address}")


def get_telemetry_payload():
    return {
        "type": "telemetry_update",
        "timestamp": time.time(),
        "chassis_control": {
            "status": chassis_controller.last_status if chassis_controller else "UNAVAILABLE",
            "takeover_active": bool(chassis_controller and chassis_controller.takeover_active),
        },
        "is_live_backend": True,
        "esp32": {
            "bpm": esp32_features["bpm"],
            "spo2": esp32_features["spo2"],
            "rmssd": esp32_features["rmssd"],
            "bpm_z": esp32_features["bpm_z"],
            "rmssd_z": esp32_features["rmssd_z"],
            "rr_count": esp32_features["rr_count"],
            "calibrated": esp32_features["calibrated"],
            "source": esp32_features.get("source", "simulated"),
            "connected": esp32_connected,
            "port": esp32_port_name
        },
        "camera": {
            "ear": round(cam_features["ear"], 3),
            "mar": round(cam_features["mar"], 1),
            "perclos": round(cam_features["perclos"], 1),
            "blink_dur_mean": round(cam_features["blink_dur_mean"], 1),
            "blink_rate": cam_features["blink_rate"],
            "microsleep_flag": cam_features["microsleep_flag"],
            "head_pitch": round(cam_features["head_pitch"], 1),
            "face_detected": cam_features["face_detected"],
            "frame": latest_frame_base64,
            "obstacle_frame": latest_obstacle_frame_base64,
            "obstacle_detections": (chassis_controller.latest_detections if chassis_controller else [])
        },
        "fusion": {
            "fatigue_index": round(fatigue_index, 3),
            "fatigue_percentage": round(fatigue_index * 100, 1),
            "fatigue_level": fatigue_level,
            "is_fatigued": fatigue_level in ["Drowsy", "Critical"]
        }
    }


def broadcast_telemetry():
    if not connected_clients or not ws_loop:
        return
    payload = json.dumps(get_telemetry_payload())
    for ws in list(connected_clients):
        asyncio.run_coroutine_threadsafe(ws.send(payload), ws_loop)


def start_websocket_server():
    global ws_loop
    ws_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(ws_loop)

    async def main_ws():
        async with websockets.serve(ws_handler, WEBSOCKET_HOST, WEBSOCKET_PORT):
            print(f"[WebSocket] Server listening on ws://{WEBSOCKET_HOST}:{WEBSOCKET_PORT}")
            await asyncio.Future()

    ws_loop.run_until_complete(main_ws())


# ============================================================
# MAIN
# ============================================================

def main():
    global cam_features, fatigue_index, fatigue_level, esp32_features, latest_frame_base64, latest_obstacle_frame_base64, chassis_controller

    # 1. Start WebSocket Server in daemon thread
    ws_thread = threading.Thread(target=start_websocket_server, daemon=True)
    ws_thread.start()

    # 2. Start Serial reader thread for ESP32 in background
    if SERIAL_AVAILABLE:
        ser_thread = threading.Thread(target=serial_reader_thread, daemon=True)
        ser_thread.start()

    # 3. Chassis controller: listens for fatigue timeout and then uses YOLO.
    chassis_controller = ChassisFatigueController()

    # 4. MediaPipe Face Mesh
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    # 5. Camera Capture (shared frame for fatigue detection and YOLO).
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    camera_available = cap.isOpened()
    if not camera_available:
        print(f"[Camera] Warning: Camera {CAMERA_INDEX} not available. Running in headless / demo telematics mode.")

    perclos_buffer = []
    blink_durations = []
    blink_count_min = 0
    blink_frame_cnt = 0
    in_blink = False
    total_frames = 0

    fusion_interval = 0.5  # compute fusion every 0.5s for fast reactivity
    last_fusion_time = time.time()
    last_alert_level = "Alert"

    physiology_interval = 2.0
    last_physiology_time = time.time()

    print("\n==============================================")
    print(" DRIVER FATIGUE DETECTION SYSTEM & BRIDGE")
    print(f" WebSocket API: ws://{WEBSOCKET_HOST}:{WEBSOCKET_PORT}")
    print("==============================================")
    print("[System] Physiological telemetry active")
    print("[System] MediaPipe camera tracking active")
    print("[System] Dashboard bridge active")
    print("==============================================\n")

    frame_skip = 0

    while True:
        if camera_available:
            ret, frame = cap.read()
            if not ret:
                print("[Camera] Frame read failed. Retrying...")
                time.sleep(0.1)
                continue
        else:
            # Synthetic camera frame if no webcam attached
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "SIMULATED WEBCAM FEED", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            time.sleep(0.033)

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        total_frames += 1
        eye_closed = False
        ear_value = 0.32
        head_pitch = 0.0
        mar_value = 14.0

        # Update simulated physiology if not connected to hardware
        now = time.time()
        if not esp32_connected and (now - last_physiology_time >= physiology_interval):
            last_physiology_time = now
            esp32_features = generate_demo_physiology()

        # Face detected
        if results.multi_face_landmarks:
            cam_features["face_detected"] = True
            lm = results.multi_face_landmarks[0].landmark

            # EAR
            left_ear = eye_aspect_ratio(lm, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
            ear_value = (left_ear + right_ear) / 2.0
            eye_closed = (ear_value < EAR_THRESHOLD)

            # MAR
            mar_value = mouth_aspect_ratio(lm, w, h)

            # Blink tracking
            if eye_closed:
                if not in_blink:
                    in_blink = True
                    blink_frame_cnt = 0
                blink_frame_cnt += 1
            else:
                if in_blink:
                    dur_ms = (blink_frame_cnt / FPS) * 1000
                    if dur_ms > 50:
                        blink_durations.append(dur_ms)
                        if len(blink_durations) > 60:
                            blink_durations.pop(0)
                        blink_count_min += 1
                    in_blink = False
                    blink_frame_cnt = 0

            # Microsleep
            if in_blink and blink_frame_cnt >= MICROSLEEP_FRAMES:
                cam_features["microsleep_flag"] = 1
            else:
                cam_features["microsleep_flag"] = 0

            # PERCLOS
            perclos_buffer.append(1 if eye_closed else 0)
            if len(perclos_buffer) > PERCLOS_BUFFER_LEN:
                perclos_buffer.pop(0)
            perclos_pct = (sum(perclos_buffer) / len(perclos_buffer)) * 100

            # Head pitch
            head_pitch = estimate_head_pitch(lm, w, h)

            cam_features["ear"] = ear_value
            cam_features["mar"] = mar_value
            cam_features["perclos"] = perclos_pct
            cam_features["blink_dur_mean"] = sum(blink_durations) / len(blink_durations) if blink_durations else 150.0
            cam_features["blink_rate"] = blink_count_min
            cam_features["head_pitch"] = head_pitch

            # Camera overlays
            cv2.putText(frame, f"EAR: {ear_value:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"PERCLOS: {perclos_pct:.1f}%", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, f"Pitch: {head_pitch:.1f} deg", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        else:
            cam_features["face_detected"] = False
            cam_features["microsleep_flag"] = 0
            cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Fusion calculation
        now = time.time()
        if now - last_fusion_time >= fusion_interval:
            last_fusion_time = now
            fi, mF, mA, mU = compute_fusion()

            if fatigue_level != last_alert_level:
                if fatigue_level == "Drowsy" and last_alert_level == "Alert":
                    trigger_alert("Drowsy")
                elif fatigue_level == "Critical":
                    trigger_alert("Critical")
                last_alert_level = fatigue_level

            # Print telemetry summary to console
            print(f"[Telemetry] BPM={esp32_features['bpm']} | SpO2={esp32_features['spo2']}% | RMSSD={esp32_features['rmssd']}ms | "
                  f"EAR={cam_features['ear']:.2f} | Pitch={cam_features['head_pitch']:.1f}° | FI={fi:.3f} ({fatigue_level})")

        # Chassis integration shares this camera frame, avoiding a second webcam
        # capture. The backend is authoritative for the six-second timeout.
        if chassis_controller is not None:
            chassis_status = chassis_controller.update(
                fatigue_level in ["Drowsy", "Critical"], frame
            )
            # Include controller state in each dashboard telemetry update.

        # Encode frame to base64 JPEG every 3rd frame to conserve bandwidth
        frame_skip += 1
        if frame_skip % 3 == 0:
            small_frame = cv2.resize(frame, (320, 240))
            ok, buf = cv2.imencode('.jpg', small_frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
            if ok:
                latest_frame_base64 = base64.b64encode(buf).decode('utf-8')

            # The right-hand dashboard feed uses the annotated output from the
            # exact same webcam frame already processed by YOLO for chassis control.
            annotated = chassis_controller.latest_annotated_frame if chassis_controller else None
            if annotated is not None:
                obstacle_small = cv2.resize(annotated, (320, 240))
                obstacle_ok, obstacle_buf = cv2.imencode(
                    '.jpg', obstacle_small, [cv2.IMWRITE_JPEG_QUALITY, 60]
                )
                if obstacle_ok:
                    latest_obstacle_frame_base64 = base64.b64encode(obstacle_buf).decode('utf-8')
            else:
                latest_obstacle_frame_base64 = ''
            broadcast_telemetry()

        # Display window (press Q to quit)
        if camera_available:
            cv2.imshow("Driver Fatigue Detection System (Backend Engine)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    if camera_available:
        cap.release()
        cv2.destroyAllWindows()
    if AUDIO_AVAILABLE:
        pygame.quit()
    if chassis_controller is not None:
        chassis_controller.close()
    print("[System] Shutdown complete")


if __name__ == "__main__":
    main()
