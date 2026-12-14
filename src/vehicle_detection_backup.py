
from ultralytics import YOLO
import cv2

# Load YOLOv8 pretrained model
model = YOLO("models/yolov8n.pt")

# Vehicle categories and COCO class IDs
VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Different colors for vehicle types (BGR)
VEHICLE_COLORS = {
    "Bicycle": (255, 255, 0),
    "Car": (0, 255, 0),
    "Motorcycle": (255, 0, 255),
    "Bus": (0, 165, 255),
    "Truck": (255, 0, 0)
}

print("YOLOv8 model loaded successfully!")


def detect_vehicles(frame):

    # Keep original frame unchanged
    processed_frame = frame.copy()

    # Run YOLO detection and ByteTrack tracking
    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False,
        conf=0.30,
        iou=0.50,
        classes=list(VEHICLE_CLASSES.keys())
    )

    detections = []

    height, width = frame.shape[:2]

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            # Get class ID
            class_id = int(box.cls[0].item())

            if class_id not in VEHICLE_CLASSES:
                continue

            vehicle_type = VEHICLE_CLASSES[class_id]

            # Confidence score
            confidence = float(box.conf[0].item())

            # Tracking ID
            track_id = None

            if box.id is not None:
                track_id = int(box.id[0].item())

            # Bounding box coordinates
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # Keep coordinates inside the frame
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            color = VEHICLE_COLORS[vehicle_type]

            # Create label
            if track_id is not None:
                label = (
                    f"{vehicle_type} ID:{track_id} "
                    f"{confidence * 100:.1f}%"
                )
            else:
                label = (
                    f"{vehicle_type} "
                    f"{confidence * 100:.1f}%"
                )

            # Store detection information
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

            # Draw bounding box
            cv2.rectangle(
                processed_frame,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            # Label font settings
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.65
            thickness = 2

            (text_width, text_height), baseline = (
                cv2.getTextSize(
                    label,
                    font,
                    font_scale,
                    thickness
                )
            )

            label_y = max(y1 - 8, text_height + 10)

            # Label background
            cv2.rectangle(
                processed_frame,
                (x1, label_y - text_height - 8),
                (x1 + text_width + 8, label_y + baseline),
                color,
                -1
            )

            # Draw label text
            cv2.putText(
                processed_frame,
                label,
                (x1 + 4, label_y - 3),
                font,
                font_scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA
            )

    return processed_frame, detections


print("Vehicle detection module ready!")
