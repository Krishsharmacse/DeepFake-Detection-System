# =========================
# MODELS ARCHITECTURES & INITIALIZATION
# =========================
import os
import torch
import torch.nn as nn
import tensorflow as tf
import onnxruntime as ort
import numpy as np
import librosa
import soundfile as sf
from torchvision import models
from transformers import Wav2Vec2FeatureExtractor, AutoModel
from PIL import Image
from ultralytics import YOLO
import cv2

# =========================
# CONFIGURATION
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_MODEL_PATH = os.path.join(BASE_DIR, "best_celebdf_model.pt")
LIVE_MODEL_PATH = os.path.join(BASE_DIR, "best_celebdf_model_Krish.pt")
YOLO_PATH = r'C:\models\yolov8s-face-lindevs.onnx'
YOLO_ONNX_PATH = r'C:\models\yolov8s-face-lindevs.onnx'

# Audio model paths
AUDIO_MODEL_PATH = os.path.join(BASE_DIR, "wavlm_classifier_v2.keras")
WAVLM_MODEL_NAME = "microsoft/wavlm-base-plus"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
SEQ_LEN = 16  # For LSTM sequence
EMA_ALPHA = 0.15
YOLO_SIZE = 640
CONF_THRES = 0.5

# Audio analysis parameters
AUDIO_MAX_DURATION = 5  # seconds
AUDIO_SAMPLE_RATE = 16000
AUDIO_TARGET_CONFIDENCE = 0.65

# =========================
# MODEL ARCHITECTURES
# =========================

class CNN_BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        backbone = models.efficientnet_b0(weights=weights)
        self.cnn = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.lstm = nn.LSTM(1280, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 2)
        )

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feats = self.pool(self.cnn(x)).flatten(1)
        feats = feats.view(b, t, -1)
        out, _ = self.lstm(feats)
        return self.classifier(out[:, -1])

class AudioFeatureExtractor:
    def __init__(self, model_name="microsoft/wavlm-base-plus"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    def extract_features(self, audio_path):
        try:
            # Load with fixed sample rate
            y, sr = librosa.load(audio_path, sr=AUDIO_SAMPLE_RATE)
            
            # Match calibration script: 5-second padding/clipping
            max_len = AUDIO_SAMPLE_RATE * AUDIO_MAX_DURATION
            if len(y) < max_len:
                y = np.pad(y, (0, max_len - len(y)), 'constant')
            else:
                y = y[:max_len]
            
            # Extract features
            inputs = self.feature_extractor(y, sampling_rate=AUDIO_SAMPLE_RATE, 
                                          return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Get mean embedding (same as calibration script)
            hidden_states = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
            embedding = torch.mean(hidden_states, dim=1).cpu().numpy()
            return embedding
            
        except Exception as e:
            print(f"❌ Audio Feature Extraction Error: {e}")
            return None

# =========================
# LOAD MODELS
# =========================

def load_deepfake_model(path):
    m = CNN_BiLSTM().to(DEVICE)
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location=DEVICE))
        m.eval()
        print(f"✅ Video Model Loaded: {os.path.basename(path)}")
        return m
    return None

def load_audio_model(path):
    if os.path.exists(path):
        model = tf.keras.models.load_model(path)
        print(f"✅ Audio Model Loaded: {os.path.basename(path)}")
        return model
    return None

# Initialize models
file_model = load_deepfake_model(FILE_MODEL_PATH)
live_model = load_deepfake_model(LIVE_MODEL_PATH)
audio_feature_extractor = AudioFeatureExtractor(WAVLM_MODEL_NAME)
audio_model = load_audio_model(AUDIO_MODEL_PATH)

# Load YOLO ONNX for file analysis
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
face_session = ort.InferenceSession(YOLO_ONNX_PATH, providers=providers)
input_name = face_session.get_inputs()[0].name
output_name = face_session.get_outputs()[0].name

from torchvision import transforms
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])