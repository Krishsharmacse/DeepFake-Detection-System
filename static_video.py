import os
import cv2
import torch
import numpy as np
import onnxruntime as ort
import torch.nn as nn
from torchvision import models

# =====================================================
# CONFIG
# =====================================================
VIDEO_PATH = r"C:\Users\ASUS\Desktop\Project\Video Model Training\Celeb-data\Celeb-synthesis\id0_id3_0001.mp4"
MODEL_PATH = "best_video_model.pt"
YOLO_ONNX  = r"C:\models\yolov8s-face-lindevs.onnx"

FRAMES = 16
IMG_SIZE = 224
YOLO_SIZE = 640
CONF_THRES = 0.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================
# LOAD YOLOv8 FACE (ONNX)
# =====================================================
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
    if torch.cuda.is_available() else ["CPUExecutionProvider"]

face_session = ort.InferenceSession(YOLO_ONNX, providers=providers)
input_name = face_session.get_inputs()[0].name
output_name = face_session.get_outputs()[0].name

# =====================================================
# FACE DETECTION
# =====================================================
def detect_face(frame):
    h, w, _ = frame.shape

    img = cv2.resize(frame, (YOLO_SIZE, YOLO_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[None]

    preds = face_session.run([output_name], {input_name: img})[0]
    preds = np.transpose(np.squeeze(preds))

    scores = preds[:, 4]
    preds = preds[scores > CONF_THRES]

    if len(preds) == 0:
        return None

    boxes = preds[:, :4]
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2

    best = np.argmax((x2 - x1) * (y2 - y1))

    sx, sy = w / YOLO_SIZE, h / YOLO_SIZE
    x1, y1 = int(x1[best] * sx), int(y1[best] * sy)
    x2, y2 = int(x2[best] * sx), int(y2[best] * sy)

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        return None

    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    return torch.from_numpy(face).permute(2, 0, 1).float() / 255.0

# =====================================================
# FRAME SAMPLING
# =====================================================
def sample_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total < FRAMES:
        cap.release()
        return None

    idxs = np.linspace(0, total - 1, FRAMES).astype(int)
    frames = []

    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return None
        frames.append(frame)

    cap.release()
    return frames

# =====================================================
# CNN + BiLSTM MODEL (MATCHES TRAINING)
# =====================================================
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
        return self.classifier(lstm_out[:, -1])

# =====================================================
# LOAD TRAINED MODEL
# =====================================================
model = CNN_BiLSTM().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print("✅ Model loaded successfully")

# =====================================================
# INFERENCE
# =====================================================
frames = sample_frames(VIDEO_PATH)

if frames is None:
    raise RuntimeError("❌ Could not extract required frames from video")

faces = []
for frame in frames:
    face = detect_face(frame)
    if face is None:
        raise RuntimeError("❌ Face not detected in some frames")
    faces.append(face)

x = torch.stack(faces).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    with torch.amp.autocast("cuda"):
        out = model(x)
        prob = torch.softmax(out, dim=1)[0, 1].item()

label = "FAKE 🚨" if prob > 0.5 else "REAL ✅"

print("\n===================================")
print(f"Prediction : {label}")
print(f"Confidence : {prob * 100:.2f}%")
print("===================================")
