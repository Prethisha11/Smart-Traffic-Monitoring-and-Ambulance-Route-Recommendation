
from roboflow import Roboflow
from dotenv import load_dotenv
from pathlib import Path
import os

# Get the main project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from the main project folder
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE, override=True)

print("AMBULANCE DATASET DOWNLOAD")

# Read API key
api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
if not api_key:
    raise ValueError(
        "API key not found. Check the root .env file."
    )

print("API key loaded successfully:", bool(api_key))

# Connect to Roboflow
rf = Roboflow(api_key=api_key)

# Access ambulance project
project = rf.workspace(
    "adityas-workspace-47jra"
).project(
    "ambulance-detection_1"
)

# Download dataset
dataset = project.version(1).download(
    "yolov8",
    location=str(PROJECT_ROOT / "datasets" / "ambulance_roboflow")
)

print("\nAmbulance dataset downloaded successfully!")
print("Location:", dataset.location)
