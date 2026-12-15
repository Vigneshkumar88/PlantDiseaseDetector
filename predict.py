import torch
import torch.nn as nn
import json

from torchvision import models, transforms
from PIL import Image


# Select CPU
device = torch.device("cpu")


# Load class names
# from torchvision import datasets

# train_data = datasets.ImageFolder("dataset/split/train")

# class_names = train_data.classes


# Load class names from JSON
with open("class_names.json", "r") as file:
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
        "models/plant_disease_model.pth",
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