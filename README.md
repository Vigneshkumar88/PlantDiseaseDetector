# 🌿 PlantCare AI – Plant Disease Detection

PlantCare AI is an AI-powered web application that detects plant diseases from leaf images using Deep Learning and Computer Vision.

Users can upload a plant leaf image and receive the predicted disease, confidence score, and information about the detected disease.

## ✨ Features

- Upload plant leaf images.
- Detect plant diseases using a trained Deep Learning model.
- Display Top 3 predictions.
- Show prediction confidence scores.
- Display disease information.
- Navigate between Home, Detection, Disease Library, Analysis History, and About pages.
- Search the supported disease classes.
- Review and clear predictions from the current session.

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- Streamlit
- Pillow
- PlantVillage Dataset

## 🧠 Model Information

- Model: ResNet18
- Framework: PyTorch
- Dataset: PlantVillage
- Validation Accuracy: 97.10%

## 📁 Project Structure

```text
PlantCare_AI/
│
├── models/
│   └── plant_disease_model.pth
│
├── app.py
├── predict.py
├── disease_info.py
├── class_names.json
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Install Python

Install Python on your computer.

### 2. Clone or Download the Project

Extract the downloaded project ZIP file.

### 3. Open the Project Folder

Open the folder in VS Code.

### 4. Create a Virtual Environment

```bash
python -m venv venv
```

### 5. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 6. Install Dependencies

```bash
pip install -r requirements.txt
```

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 🚀 How to Use

1. Open PlantCare AI.
2. Upload a plant leaf image.
3. Click the Detect Disease button.
4. View the predicted disease.
5. Check the Top 3 predictions and confidence scores.
6. Read the disease information.

## ⚠️ Disclaimer

PlantCare AI is an educational mini project. Predictions are not guaranteed diagnoses. Results may vary depending on image quality, lighting, and real-world conditions.

## 👨‍💻 Project Purpose

This project was developed to explore Deep Learning, Computer Vision, and AI-based plant disease detection.