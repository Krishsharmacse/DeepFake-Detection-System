# =========================================================
# DEEPFAKE VIDEO FORENSIC BACKEND (ROBUST VERSION)
# =========================================================

import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision import models
from collections import deque
import os
import csv
import logging
from typing import List, Tuple

# =========================================================
# 1. CONFIGURATION
# =========================================================

MODEL_PATH = "best_celebdf_model.pt"
REPORT_PATH = "deepfake_report.csv"

FRAMES_SEQUENCE = 16
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.15

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# 2. LOGGING SETUP
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# =========================================================
# 3. MODEL ARCHITECTURE
# =========================================================

class CNN_BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.efficientnet_b0(weights=None)
        self.cnn = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.lstm = nn.LSTM(
            input_size=1280,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        feats = self.cnn(x)
        feats = self.pool(feats).flatten(1)
        feats = feats.view(B, T, -1)

        lstm_out, _ = self.lstm(feats)
        return self.classifier(lstm_out[:, -1, :])

# =========================================================
# 4. MODEL LOADER
# =========================================================

def load_model() -> nn.Module:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found")

    model = CNN_BiLSTM().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    logging.info(f"Model loaded on {DEVICE}")
    return model

# =========================================================
# 5. FACE PREPROCESSING
# =========================================================

def preprocess_face(face: np.ndarray) -> np.ndarray:
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = face.astype(np.float32) / 255.0

    face = (face - [0.485, 0.456, 0.406]) / \
           [0.229, 0.224, 0.225]

    face = np.transpose(face, (2, 0, 1))
    return face

# =========================================================
# 6. VIDEO ANALYSIS CORE
# =========================================================

def analyze_video(video_path: str) -> dict:
    if not os.path.exists(video_path):
        raise FileNotFoundError("Video file not found")

    model = load_model()
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(video_path)
    frame_buffer = deque(maxlen=FRAMES_SEQUENCE)

    fake_count = 0
    total_sequences = 0
    results_log: List[List] = []

    logging.info("Starting forensic analysis...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(100, 100)
        )

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            face_tensor = preprocess_face(face)
            frame_buffer.append(face_tensor)

            if len(frame_buffer) == FRAMES_SEQUENCE:
                input_seq = torch.tensor(
                    np.array(frame_buffer),
                    dtype=torch.float32
                ).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    logits = model(input_seq)
                    probs = torch.softmax(logits, dim=1)
                    conf, pred = torch.max(probs, dim=1)

                is_fake = pred.item() == 1
                confidence = conf.item() * 100

                total_sequences += 1
                if is_fake:
                    fake_count += 1

                results_log.append([
                    round(timestamp, 2),
                    "FAKE" if is_fake else "REAL",
                    f"{confidence:.2f}%"
                ])

    cap.release()

    fake_ratio = (fake_count / total_sequences) if total_sequences else 0
    verdict = "DEEPFAKE" if fake_ratio > CONFIDENCE_THRESHOLD else "REAL"

    save_report(results_log)

    return {
        "total_sequences": total_sequences,
        "fake_detections": fake_count,
        "fake_ratio": round(fake_ratio * 100, 2),
        "verdict": verdict
    }

# =========================================================
# 7. REPORT SAVER
# =========================================================

def save_report(results: List[List]):
    with open(REPORT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp (s)", "Prediction", "Confidence"])
        writer.writerows(results)

    logging.info(f"Report saved to {REPORT_PATH}")

# =========================================================
# 8. STANDALONE TEST
# =========================================================

if __name__ == "__main__":
    VIDEO_PATH = r"C:\Users\ASUS\Downloads\Video_Generation_Complete.mp4"
    result = analyze_video(VIDEO_PATH)

    print("\n========== FINAL VERDICT ==========")
    for k, v in result.items():
        print(f"{k}: {v}")
