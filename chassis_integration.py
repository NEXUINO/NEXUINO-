"""
Fatigue-timeout YOLO chassis integration.
Prototype only: test with wheels lifted. YOLO bounding boxes are not a certified
distance sensor or a safe-roadside stopping planner.
"""
import os
import time

try:
    import serial
except ImportError:
    serial = None

from object_detection import ObjectDetector
from decision_engine import decide_action

CHASSIS_SERIAL_PORT = os.getenv("CHASSIS_SERIAL_PORT", "COM12")
CHASSIS_BAUD_RATE = 115200
FATIGUE_RESPONSE_SECONDS = 6.0
MAX_CONTROLLED_MOTION_SECONDS = 5.0
MAX_CONTROLLED_PWM = 50  # capped for bench testing


class ChassisFatigueController:
    def __init__(self):
        self.serial_link = None
        self.detector = None
        self.fatigue_started_at = None
        self.acknowledged_this_event = False
        self.takeover_active = False
        self.takeover_started_at = None
        self.stopped_latched = False
        self.last_command = None
        self.last_send = 0.0
        self.last_status = "STANDBY"
        self.latest_annotated_frame = None
        self.latest_detections = []

        if serial is None:
            print("[CHASSIS] pyserial unavailable; chassis integration disabled.")
            return

        try:
            self.serial_link = serial.Serial(
                CHASSIS_SERIAL_PORT, CHASSIS_BAUD_RATE,
                timeout=0.1, write_timeout=0.2
            )
            time.sleep(2.0)
            self._send("STOP", 0, force=True)
            print(f"[CHASSIS] Connected to {CHASSIS_SERIAL_PORT} at {CHASSIS_BAUD_RATE}.")
        except Exception as exc:
            self.serial_link = None
            print(f"[CHASSIS] Could not connect to {CHASSIS_SERIAL_PORT}: {exc}")

    def _send(self, command, pwm=0, force=False):
        if self.serial_link is None:
            return
        now = time.monotonic()
        if force or command != self.last_command or now - self.last_send >= 0.10:
            try:
                self.serial_link.write(f"{command},{int(pwm)}\n".encode("ascii"))
                self.serial_link.flush()
                self.last_command = command
                self.last_send = now
            except Exception as exc:
                print(f"[CHASSIS] Serial write failed; attempting STOP: {exc}")
                try:
                    self.serial_link.write(b"STOP,0\n")
                    self.serial_link.flush()
                except Exception:
                    pass

    def acknowledge_driver(self):
        # Acknowledgement applies only to the current fatigue event.
        self.acknowledged_this_event = True
        self.fatigue_started_at = None
        self.takeover_active = False
        self.takeover_started_at = None
        self.stopped_latched = False
        self._send("STOP", 0, force=True)
        self.last_status = "DRIVER_ACKNOWLEDGED"

    def update(self, fatigue_detected, frame):
        now = time.monotonic()

        # Start the authoritative backend timer even if YOLO cannot load.
        if not fatigue_detected:
            self.fatigue_started_at = None
            self.acknowledged_this_event = False
            self.takeover_active = False
            self.takeover_started_at = None
            self.stopped_latched = False
        elif self.fatigue_started_at is None and not self.acknowledged_this_event:
            self.fatigue_started_at = now
            self.last_status = "RESPONSE_WINDOW"
            print("[SAFETY] Fatigue detected. Six-second response timer started.")

        # Run the existing YOLO decision engine on the SAME frame as fatigue
        # detection. This avoids opening a second webcam.
        try:
            if self.detector is None:
                self.detector = ObjectDetector(os.getenv("YOLO_MODEL_PATH", "yolo26n.pt"))
            detections, annotated_frame = self.detector.detect(frame)
            self.latest_detections = detections
            self.latest_annotated_frame = annotated_frame
            command, pwm, reason = decide_action(
                detections, frame.shape[1], frame.shape[0]
            )
        except Exception as exc:
            self.latest_annotated_frame = None
            self.latest_detections = []
            print(f"[SAFETY] YOLO unavailable/error; stopping chassis: {exc}")
            self._send("STOP", 0, force=True)
            if (
                fatigue_detected and self.fatigue_started_at is not None
                and now - self.fatigue_started_at >= FATIGUE_RESPONSE_SECONDS
                and not self.acknowledged_this_event
            ):
                self.takeover_active = True
                self.last_status = "STOPPED_YOLO_ERROR"
            else:
                self.last_status = "STOPPED_YOLO_ERROR"
            return self.last_status

        if not fatigue_detected:
            # Normal traffic/obstacle mode when no fatigue event is active.
            self._send(command, pwm)
            self.last_status = f"NORMAL_YOLO_{command}"
            return self.last_status

        if self.acknowledged_this_event:
            # Driver explicitly acknowledged; do not activate timeout takeover
            # for this same fatigue event. Normal YOLO obstacle logic continues.
            self._send(command, pwm)
            self.last_status = f"DRIVER_ACKNOWLEDGED_YOLO_{command}"
            return self.last_status

        elapsed = now - self.fatigue_started_at if self.fatigue_started_at is not None else 0
        if not self.takeover_active and elapsed >= FATIGUE_RESPONSE_SECONDS:
            self.takeover_active = True
            self.takeover_started_at = now
            self.stopped_latched = False
            self.last_status = "YOLO_TAKEOVER"
            print("[SAFETY] No acknowledgement within 6 seconds. Controlled-stop takeover active.")

        if not self.takeover_active:
            # During the warning window, retain the existing YOLO traffic logic.
            self._send(command, pwm)
            self.last_status = f"RESPONSE_WINDOW_YOLO_{command}"
            return self.last_status

        if self.stopped_latched:
            self._send("STOP", 0)
            self.last_status = "STOPPED_LATCHED"
            return self.last_status

        elapsed_takeover = now - (self.takeover_started_at or now)
        if command == "STOP":
            self._send("STOP", 0, force=True)
            self.stopped_latched = True
            self.last_status = "STOPPED_BY_YOLO"
            print(f"[SAFETY] YOLO commanded STOP: {reason}")
        elif elapsed_takeover >= MAX_CONTROLLED_MOTION_SECONDS:
            # Hard limit: YOLO may guide the short prototype approach, but can
            # never keep commanding motion indefinitely.
            self._send("STOP", 0, force=True)
            self.stopped_latched = True
            self.last_status = "STOPPED_BY_TIMEOUT"
            print("[SAFETY] Controlled-stop motion limit reached; chassis STOP latched.")
        else:
            safe_pwm = min(int(pwm), MAX_CONTROLLED_PWM)
            if command == "FORWARD":
                command = "SLOW"
            self._send(command, safe_pwm)
            self.last_status = f"YOLO_{command}"
            print(f"[SAFETY] {command} PWM={safe_pwm}: {reason}")

        return self.last_status

    def close(self):
        self._send("STOP", 0, force=True)
        if self.serial_link is not None:
            try:
                self.serial_link.close()
            except Exception:
                pass
