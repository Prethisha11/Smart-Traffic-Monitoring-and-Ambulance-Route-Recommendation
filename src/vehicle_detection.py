
from ultralytics import YOLO
import cv2
import os

# Existing pretrained traffic detection model
model = YOLO("models/yolov8n.pt")

# Custom-trained ambulance detection model
AMBULANCE_MODEL_PATH = (
    "runs/detect/runs/ambulance/"
    "ambulance_model/weights/best.pt"
)

if not os.path.exists(AMBULANCE_MODEL_PATH):
    raise FileNotFoundError(
        f"Ambulance model not found: {AMBULANCE_MODEL_PATH}"
    )

ambulance_model = YOLO(AMBULANCE_MODEL_PATH)

# Normal vehicle categories (COCO class IDs)
VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Custom model has one class: ambulance (ID 0)
AMBULANCE_CLASS_ID = 0

VEHICLE_COLORS = {
    "Bicycle": (255, 255, 0),
    "Car": (0, 255, 0),
    "Motorcycle": (255, 0, 255),
    "Bus": (0, 165, 255),
    "Truck": (255, 0, 0),
    "Ambulance": (0, 0, 255)
}

print("Traffic YOLO model loaded!")
print("Custom ambulance model loaded!")


def detect_vehicles(frame):

    processed_frame = frame.copy()

    height, width = frame.shape[:2]

    detections = []
    ambulance_detections = []

    # --------------------------------
    # 1. NORMAL VEHICLE DETECTION
    # --------------------------------

    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False,
        conf=0.30,
        iou=0.50,
        classes=list(VEHICLE_CLASSES.keys())
    )

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0].item())

            if class_id not in VEHICLE_CLASSES:
                continue

            vehicle_type = VEHICLE_CLASSES[class_id]
            confidence = float(box.conf[0].item())

            track_id = None

            if box.id is not None:
                track_id = int(box.id[0].item())

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            color = VEHICLE_COLORS[vehicle_type]

            label = (
                f"{vehicle_type} ID:{track_id} "
                f"{confidence * 100:.1f}%"
                if track_id is not None
                else f"{vehicle_type} {confidence * 100:.1f}%"
            )

            detections.append({
                "id": track_id,
                "class": vehicle_type,
                "center": (
                    (x1 + x2) // 2,
                    (y1 + y2) // 2
                ),
                "box": (x1, y1, x2, y2),
                "confidence": confidence
            })

            cv2.rectangle(
                processed_frame,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            cv2.putText(
                processed_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA
            )

    # --------------------------------
    # 2. CUSTOM AMBULANCE DETECTION
    # --------------------------------

    ambulance_results = ambulance_model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False,
        conf=0.35,
        iou=0.50
    )

    for result in ambulance_results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0].item())

            if class_id != AMBULANCE_CLASS_ID:
                continue

            confidence = float(box.conf[0].item())

            track_id = None

            if box.id is not None:
                track_id = int(box.id[0].item())

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            label = (
                f"AMBULANCE ID:{track_id} "
                f"{confidence * 100:.1f}%"
                if track_id is not None
                else f"AMBULANCE {confidence * 100:.1f}%"
            )

            ambulance_detection = {
                "id": track_id,
                "class": "Ambulance",
                "center": (
                    (x1 + x2) // 2,
                    (y1 + y2) // 2
                ),
                "box": (x1, y1, x2, y2),
                "confidence": confidence
            }

            detections.append(ambulance_detection)
            ambulance_detections.append(
                ambulance_detection
            )

            # Red bounding box for ambulance
            cv2.rectangle(
                processed_frame,
                (x1, y1),
                (x2, y2),
                VEHICLE_COLORS["Ambulance"],
                4
            )

            cv2.putText(
                processed_frame,
                label,
                (x1, max(y1 - 12, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

    # --------------------------------
    # 3. AMBULANCE PRIORITY ALERT
    # --------------------------------

    if ambulance_detections:

        cv2.rectangle(
            processed_frame,
            (10, 10),
            (width - 10, 70),
            (0, 0, 255),
            -1
        )

        cv2.putText(
            processed_frame,
            "EMERGENCY! AMBULANCE DETECTED",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return processed_frame, detections


print("Vehicle and ambulance detection module ready!")
