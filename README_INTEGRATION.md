# Driver Fatigue Detection + YOLO Chassis Integration

## What was integrated
- The existing fatigue backend remains the source of fatigue state (`Drowsy` or `Critical`).
- The existing dashboard popup and 6-second response timer are retained.
- The dashboard's **YES (I AM AWAKE)** button now sends an acknowledgement to the Python backend over the existing WebSocket.
- Python uses one camera frame for both fatigue detection and YOLO, so it does not open a competing webcam. The backend now sends two compressed views of that same frame: the existing driver view and a YOLO-annotated obstacle view for the right dashboard panel.
- Normal mode uses the existing YOLO decision engine.
- If fatigue remains active and no acknowledgement arrives within 6 seconds, controlled-stop takeover begins.
- During takeover, YOLO can request STOP immediately; otherwise movement is speed-capped and a 5-second hard limit latches STOP.
- On YOLO/model/processing error, the controller sends STOP.
- The GSM module is not integrated or modified.

## Important files
- `fatigue_detection.py` — fatigue detection, dashboard WebSocket, timer/ack coordination.
- `chassis_integration.py` — serial chassis commands and timeout/takeover state.
- `object_detection.py` — YOLO detector.
- `decision_engine.py` — existing STOP/SLOW/FORWARD rules.
- `dist/` — built dashboard; its acknowledgement button is connected to the backend, and the former 3D vehicle panel now displays the live YOLO-annotated view from the shared webcam. The driver fatigue feed remains on the left.
- `esp32_sensor/esp32_sensor.ino` — original physiological sensor firmware.

## Before running
1. Put `yolo26n.pt` in this folder, or set `YOLO_MODEL_PATH` to the model file path.
   The uploaded ZIP did **not** contain YOLO weights.
2. Check the chassis ESP32 COM port. Default is `COM12`. If different, edit `CHASSIS_SERIAL_PORT` in `fatigue_detection.py` and `chassis_integration.py`, or set the environment variable before running.
3. The uploaded ZIP did not include the React `src/` source folder. The supplied dashboard is therefore served from its existing built `dist/` files; do not use Vite dev mode unless you restore `src/`.
4. Install Python dependencies:
   `python -m pip install -r requirements.txt`
5. Install dashboard dependencies:
   `npm install`

## Run on Windows
1. Close Arduino Serial Monitor and any other program using the chassis COM port.
2. Run `run_backend.bat`.
3. In a second terminal, run `run_dashboard.bat`.
4. Open the local address printed by Vite Preview (normally `http://127.0.0.1:4173`).

## Bench test only
Test with the chassis wheels lifted and a clear area around it. This prototype uses YOLO bounding-box size/position, not measured distance, braking feedback, lane detection, or a verified safe roadside stopping planner. It is not suitable for controlling a real road vehicle. The 5-second movement limit is a prototype fallback, not a safety guarantee.

The ESP32 chassis firmware must accept newline-delimited `STOP,0`, `SLOW,<pwm>`, and `FORWARD,<pwm>` commands at 115200 baud. Verify the firmware pin mapping and L298N wiring separately.
