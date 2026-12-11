from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_path="yolo26n.pt"):
        self.model = YOLO(model_path)
        self.supported_classes = {
            "person", "bicycle", "car", "motorcycle", "bus", "truck", "train"
        }

    def detect(self, frame):
        results = self.model.predict(
            source=frame, imgsz=640, conf=0.40, verbose=False
        )
        result = results[0]
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            label = result.names[class_id]
            confidence = float(box.conf[0])
            if label not in self.supported_classes:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "label": label, "confidence": confidence,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2
            })
        return detections, result.plot()
