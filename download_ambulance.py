from roboflow import Roboflow
from getpass import getpass

print("AMBULANCE DATASET DOWNLOAD")

api_key = getpass("Enter your Roboflow API key: ")

rf = Roboflow(api_key=api_key)

project = rf.workspace(
    "adityas-workspace-47jra"
).project(
    "ambulance-detection_1"
)

dataset = project.version(1).download(
    "yolov8",
    location="datasets/ambulance_roboflow"
)

print("\nAmbulance dataset downloaded successfully!")
print("Dataset location:", dataset.location)
