import torch
import torch.nn as nn
import json
import os
import urllib.request

from pathlib import Path
from torchvision import models, transforms
from PIL import Image


# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Model path
MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.pth"

# GitHub Release URL
MODEL_URL = "https://github.com/Vigneshkumar88/PlantDiseaseDetector/releases/download/v1.0/plant_disease_model.pth"


# Select CPU
device = torch.device("cpu")


# Download model automatically if it doesn't exist
def download_model():

    if not MODEL_PATH.exists():

        print("Downloading PlantCare AI model...")

        # Create models folder
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

        temp_path = str(MODEL_PATH) + ".download"

        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
                with open(temp_path, "wb") as file:

                    while True:
                        chunk = response.read(1024 * 1024)

                        if not chunk:
                            break

                        file.write(chunk)

            os.replace(temp_path, MODEL_PATH)

            print("Model downloaded successfully!")

        except Exception as e:

            if os.path.exists(temp_path):
                os.remove(temp_path)

            raise RuntimeError(
                f"Failed to download the trained model: {e}"
            )


# Download model before loading
download_model()


# Load class names
with open(BASE_DIR / "class_names.json", "r") as file:
    class_names = json.load(file)


# Load model architecture
model = models.resnet18(weights=None)

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    len(class_names)
)


# Load trained weights
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)

model.eval()


# Image preprocessing
transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# Prediction function
def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(outputs, dim=1)

        top_prob, top_indices = torch.topk(
            probabilities,
            3,
            dim=1
        )

    results = []

    for i in range(3):

        disease = class_names[top_indices[0][i].item()]

        confidence = top_prob[0][i].item() * 100

        results.append({
            "disease": disease,
            "confidence": confidence
        })

    return results
