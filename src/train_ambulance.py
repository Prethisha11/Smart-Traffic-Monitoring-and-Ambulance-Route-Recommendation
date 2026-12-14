
from ultralytics import YOLO
import os

# Load pretrained YOLO model
model = YOLO("yolov8n.pt")

# Train custom ambulance detection model
results = model.train(
    data="datasets/ambulance_roboflow/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    workers=0,
    device="cpu",
    project="runs/ambulance",
    name="ambulance_model"
)

print("Ambulance training completed!")

print("Best model saved at:")
print("runs/ambulance/ambulance_model/weights/best.pt")
