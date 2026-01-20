import os
import cv2
import csv
import uuid
import torch
import shutil
import threading
import numpy as np
import pandas as pd
import torch.nn as nn
import librosa
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO
from collections import deque
import onnxruntime as ort
from transformers import Wav2Vec2FeatureExtractor, AutoModel
import tensorflow as tf
import mimetypes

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

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
AUDIO_UPLOAD_DIR = os.path.join(BASE_DIR, "audio_uploads")

for folder in [UPLOAD_DIR, REPORT_DIR, AUDIO_UPLOAD_DIR]:
    os.makedirs(folder, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
SEQ_LEN = 16  # For LSTM sequence
EMA_ALPHA = 0.15
LIVE_RESULTS = {}
YOLO_SIZE = 640
CONF_THRES = 0.5

# Audio analysis parameters
AUDIO_MAX_DURATION = 10  # seconds
AUDIO_SAMPLE_RATE = 16000
AUDIO_TARGET_CONFIDENCE = 0.65

# =========================
# MODEL ARCHITECTURES
# =========================

# 1. Video Model Architecture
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

# 2. Audio Feature Extractor (WavLM)
class AudioFeatureExtractor:
    def __init__(self, model_name="microsoft/wavlm-base-plus"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    def extract_features(self, audio_path):
        try:
            print(f"🎵 [DEBUG] Extracting features from: {audio_path}")
            
            # Check if file exists
            if not os.path.exists(audio_path):
                print(f"❌ [DEBUG] Audio file does not exist: {audio_path}")
                return None
            
            # Load and preprocess audio
            print(f"🎵 [DEBUG] Loading audio with librosa...")
            y, sr = librosa.load(audio_path, sr=AUDIO_SAMPLE_RATE)
            
            # Get audio duration
            duration = len(y) / sr
            print(f"🎵 [DEBUG] Audio loaded: {duration:.2f} seconds, sample rate: {sr}")
            
            # Trim or pad to target duration
            max_len = AUDIO_SAMPLE_RATE * AUDIO_MAX_DURATION
            print(f"🎵 [DEBUG] Target length: {max_len} samples ({AUDIO_MAX_DURATION}s)")
            
            if len(y) < max_len:
                # Pad with zeros
                padding = max_len - len(y)
                y = np.pad(y, (0, padding), 'constant')
                print(f"🎵 [DEBUG] Padded audio from {len(y)-padding} to {len(y)} samples")
            else:
                # Take first AUDIO_MAX_DURATION seconds
                y = y[:max_len]
                print(f"🎵 [DEBUG] Trimmed audio from {len(y)} to {max_len} samples")
            
            # Extract features
            print(f"🎵 [DEBUG] Extracting WavLM features...")
            inputs = self.feature_extractor(y, sampling_rate=AUDIO_SAMPLE_RATE, 
                                          return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Get embeddings
            if hasattr(outputs, 'last_hidden_state'):
                hidden_states = outputs.last_hidden_state
            else:
                hidden_states = outputs[0]
                
            embedding = torch.mean(hidden_states, dim=1).cpu().numpy()
            print(f"🎵 [DEBUG] Audio features extracted successfully. Shape: {embedding.shape}")
            return embedding
            
        except Exception as e:
            print(f"❌ [DEBUG] Error extracting audio features: {e}")
            import traceback
            traceback.print_exc()
            return None

# Load Models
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
        try:
            print(f"🎵 [DEBUG] Loading audio model from: {path}")
            model = tf.keras.models.load_model(path)
            print(f"✅ Audio Model Loaded: {os.path.basename(path)}")
            print(f"🎵 [DEBUG] Audio model summary:")
            model.summary()
            return model
        except Exception as e:
            print(f"❌ Error loading audio model: {e}")
            import traceback
            traceback.print_exc()
            return None
    else:
        print(f"⚠️ Audio model not found at: {path}")
        return None

# Initialize models
print("=" * 60)
print("🚀 Initializing TERMINUS Multi-Modal Deepfake Detection")
print("=" * 60)

file_model = load_deepfake_model(FILE_MODEL_PATH)
live_model = load_deepfake_model(LIVE_MODEL_PATH)

# Initialize audio models
print("\n🎵 Initializing Audio Analysis Module...")
try:
    audio_feature_extractor = AudioFeatureExtractor(WAVLM_MODEL_NAME)
    print("✅ WavLM Feature Extractor initialized")
except Exception as e:
    print(f"❌ Failed to initialize WavLM: {e}")
    audio_feature_extractor = None

audio_model = load_audio_model(AUDIO_MODEL_PATH)

# Load YOLO ONNX for file analysis
print("\n🤖 Initializing Face Detection Module...")
try:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    face_session = ort.InferenceSession(YOLO_ONNX_PATH, providers=providers)
    input_name = face_session.get_inputs()[0].name
    output_name = face_session.get_outputs()[0].name
    print("✅ YOLO Face Detector initialized")
except Exception as e:
    print(f"❌ Failed to initialize YOLO: {e}")
    face_session = None

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =========================
# FACE DETECTION FOR FILE ANALYSIS (YOLO ONNX)
# =========================
def detect_face_yolo(frame):
    """YOLO face detection for file analysis"""
    if face_session is None:
        return None
    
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
    
    # Apply transforms
    face_tensor = transform(Image.fromarray(face))
    
    return face_tensor, (x1, y1, x2, y2)

# =========================
# AUDIO ANALYSIS WORKER
# =========================
def analyze_audio_worker(audio_path, audio_id):
    """Analyze audio file for deepfake detection"""
    print(f"\n🎵 [AUDIO ANALYSIS] Starting for {audio_id[:8]}...")
    print(f"🎵 [AUDIO ANALYSIS] File path: {audio_path}")
    
    try:
        # Initialize processing status
        LIVE_RESULTS[audio_id] = {
            "status": "PROCESSING",
            "type": "audio",
            "stage": "Extracting audio features...",
            "message": "Analyzing audio with WavLM model"
        }
        
        # Check if audio models are available
        if audio_feature_extractor is None:
            print(f"❌ [AUDIO ANALYSIS] Audio feature extractor not available")
            LIVE_RESULTS[audio_id] = {
                "status": "ERROR",
                "type": "audio",
                "error": "Audio feature extractor not initialized"
            }
            return
            
        if audio_model is None:
            print(f"❌ [AUDIO ANALYSIS] Audio model not available")
            LIVE_RESULTS[audio_id] = {
                "status": "ERROR",
                "type": "audio",
                "error": "Audio classification model not loaded"
            }
            return
        
        # Extract audio features
        print(f"🎵 [AUDIO ANALYSIS] Extracting features...")
        features = audio_feature_extractor.extract_features(audio_path)
        
        if features is None:
            print(f"❌ [AUDIO ANALYSIS] Failed to extract features")
            LIVE_RESULTS[audio_id] = {
                "status": "ERROR",
                "type": "audio",
                "error": "Failed to extract audio features"
            }
            return
        
        # Update status
        LIVE_RESULTS[audio_id] = {
            "status": "PROCESSING",
            "type": "audio",
            "stage": "Running inference...",
            "message": "Processing audio features through neural network"
        }
        
        # Run inference
        print(f"🎵 [AUDIO ANALYSIS] Running inference...")
        print(f"🎵 [AUDIO ANALYSIS] Feature shape: {features.shape}")
        
        try:
            prediction = audio_model.predict(features, verbose=0)[0][0]
            confidence = float(prediction)
            is_fake = confidence >= AUDIO_TARGET_CONFIDENCE
            
            print(f"🎵 [AUDIO ANALYSIS] Result - Confidence: {confidence:.4f}, Fake: {is_fake}")
            print(f"🎵 [AUDIO ANALYSIS] Threshold: {AUDIO_TARGET_CONFIDENCE}")
            
            # Store result
            LIVE_RESULTS[audio_id] = {
                "status": "COMPLETED",
                "type": "audio",
                "verdict": "FAKE" if is_fake else "REAL",
                "confidence": round(confidence * 100, 2),
                "fake_probability": round(confidence * 100, 2),
                "real_probability": round((1 - confidence) * 100, 2),
                "threshold": AUDIO_TARGET_CONFIDENCE * 100,
                "model": "WavLM + Neural Network",
                "message": f"Audio analysis complete: {'FAKE' if is_fake else 'REAL'} with {confidence*100:.2f}% confidence"
            }
            
            print(f"✅ [AUDIO ANALYSIS] Completed for {audio_id[:8]}: {'FAKE' if is_fake else 'REAL'} ({confidence*100:.2f}%)")
            
        except Exception as e:
            print(f"❌ [AUDIO ANALYSIS] Inference error: {e}")
            import traceback
            traceback.print_exc()
            LIVE_RESULTS[audio_id] = {
                "status": "ERROR",
                "type": "audio",
                "error": f"Inference failed: {str(e)}"
            }
            
    except Exception as e:
        print(f"❌ [AUDIO ANALYSIS] General error: {e}")
        import traceback
        traceback.print_exc()
        LIVE_RESULTS[audio_id] = {
            "status": "ERROR",
            "type": "audio",
            "error": f"Analysis failed: {str(e)}"
        }

# =========================
# WORKER: LIVE CAMERA (YOLOv8 + Krish model)
# =========================
def live_camera_worker():
    print("🎥 Initializing Live Camera with YOLO and Krish model...")
    try:
        yolo = YOLO(YOLO_PATH)
    except Exception as e:
        print(f"❌ YOLO Path Error: {e}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    
    buffer = deque(maxlen=SEQ_LEN)
    smoothed_prob = 0.0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret: 
            print("❌ Failed to grab frame")
            break
        
        frame_count += 1
        results = yolo(frame, verbose=False, conf=0.5)[0]
        label, color, prob = "BUFFERING", (0, 255, 255), 0.0

        if len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            x1, y1, x2, y2 = map(int, boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))])
            
            face_crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            if face_crop.size > 0:
                buffer.append(transform(Image.fromarray(face_crop)))

                if live_model and len(buffer) == SEQ_LEN:
                    inp = torch.stack(list(buffer)).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        out = live_model(inp)
                        new_prob = torch.softmax(out, dim=1)[0, 1].item()
                    
                    smoothed_prob = (EMA_ALPHA * new_prob) + ((1 - EMA_ALPHA) * smoothed_prob)
                    prob = smoothed_prob
                    label = "FAKE" if smoothed_prob > 0.6 else "REAL"
                    color = (0, 0, 255) if label == "FAKE" else (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {prob*100:.1f}%", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Show frame count
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow("TERMINUS LIVE AGENT", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🎥 Camera stopped")

# =========================
# WORKER: FILE ANALYSIS (Real-time frame-by-frame with Celeb-DF model)
# =========================
def analyze_file_worker(video_path, video_id):
    """Real-time file analysis with frame-by-frame processing"""
    print(f"\n🔍 [VIDEO ANALYSIS] Starting for {video_id[:8]} with Celeb-DF model...")
    print(f"🔍 [VIDEO ANALYSIS] File path: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        LIVE_RESULTS[video_id] = {"status": "ERROR", "type": "video", "error": "Cannot open video file"}
        return
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"📊 [VIDEO ANALYSIS] Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s")
    
    buffer = deque(maxlen=SEQ_LEN)
    logs = []
    frame_count = 0
    processed_count = 0
    fake_count = 0
    window_name = f"TERMINUS FILE SCAN: {video_id[:8]}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    # For rolling average
    predictions = deque(maxlen=30)  # Keep last 30 predictions
    rolling_fake_ratio = 0.0
    
    while True:
        ret, frame = cap.read()
        if not ret: 
            break
            
        frame_count += 1
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        
        # Update progress
        progress = (frame_count / total_frames) * 100
        
        # Detect face
        result = detect_face_yolo(frame)
        
        if result is None:
            # No face detected in this frame
            if frame_count % 10 == 0:  # Update progress every 10 frames
                LIVE_RESULTS[video_id] = {
                    "status": "PROCESSING",
                    "type": "video",
                    "fake_ratio": rolling_fake_ratio,
                    "total": total_frames,
                    "processed": frame_count,
                    "progress": progress,
                    "stage": f"Analyzing... Frame {frame_count}/{total_frames} (no face)"
                }
            
            # Still show frame without face detection
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to stop
                break
            continue
        
        face_tensor, (x1, y1, x2, y2) = result
        buffer.append(face_tensor)
        processed_count += 1
        
        # When we have enough frames for LSTM
        if len(buffer) == SEQ_LEN and file_model:
            try:
                # Prepare input tensor
                inp = torch.stack(list(buffer)).unsqueeze(0).to(DEVICE)
                
                # Run inference
                with torch.no_grad():
                    with torch.amp.autocast("cuda" if DEVICE == "cuda" else "cpu"):
                        out = file_model(inp)
                        probs = torch.softmax(out, dim=1)
                        fake_prob = probs[0, 1].item()
                        conf, pred = probs.max(1)
                
                # Update counts
                is_fake = pred.item() == 1
                if is_fake:
                    fake_count += 1
                
                # Update rolling average
                predictions.append(fake_prob)
                rolling_fake_ratio = np.mean(predictions) * 100 if predictions else 0
                
                # Calculate current fake ratio
                current_fake_ratio = (fake_count / processed_count) * 100 if processed_count > 0 else 0
                
                # Determine label
                label = "FAKE" if is_fake else "REAL"
                color = (0, 0, 255) if is_fake else (0, 255, 0)
                
                # Draw on frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} {fake_prob*100:.1f}%", 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                # Add to logs
                logs.append([
                    round(timestamp, 2),
                    label,
                    f"{fake_prob*100:.2f}%",
                    f"{conf.item()*100:.2f}%"
                ])
                
                # Update LIVE_RESULTS
                LIVE_RESULTS[video_id] = {
                    "status": "PROCESSING",
                    "type": "video",
                    "fake_ratio": round(current_fake_ratio, 2),
                    "rolling_fake_ratio": round(rolling_fake_ratio, 2),
                    "current_prob": round(fake_prob * 100, 2),
                    "total": total_frames,
                    "processed": frame_count,
                    "faces_processed": processed_count,
                    "progress": progress,
                    "stage": f"Analyzing... Frame {frame_count}/{total_frames}",
                    "prediction": label,
                    "confidence": round(conf.item() * 100, 2)
                }
                
            except Exception as e:
                print(f"❌ [VIDEO ANALYSIS] Inference error at frame {frame_count}: {e}")
        
        # Show progress on frame
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Progress: {progress:.1f}%", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if 'rolling_fake_ratio' in locals():
            cv2.putText(frame, f"Fake Ratio: {rolling_fake_ratio:.1f}%", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Show frame
        cv2.imshow(window_name, frame)
        
        # Check for ESC key or window close
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            print("⏹️ [VIDEO ANALYSIS] Analysis stopped by user")
            LIVE_RESULTS[video_id] = {
                "status": "STOPPED",
                "type": "video",
                "message": "Analysis stopped by user",
                "processed_frames": frame_count
            }
            break
        
        # Update progress every 30 frames
        if frame_count % 30 == 0:
            print(f"📊 [VIDEO ANALYSIS] Frame {frame_count}/{total_frames} ({progress:.1f}%) - Fake ratio: {rolling_fake_ratio:.1f}%")
    
    cap.release()
    cv2.destroyWindow(window_name)
    
    # Calculate final results
    if processed_count > 0:
        final_fake_ratio = (fake_count / processed_count) * 100
        final_rolling_ratio = rolling_fake_ratio if 'rolling_fake_ratio' in locals() else final_fake_ratio
        
        # Determine verdict based on final rolling average
        verdict = "DEEPFAKE" if final_rolling_ratio > 50 else "REAL"
        
        # Save detailed report
        report_path = os.path.join(REPORT_DIR, f"{video_id}.csv")
        with open(report_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Prediction", "Fake_Probability", "Confidence"])
            writer.writerows(logs)
        
        # Store final result
        LIVE_RESULTS[video_id] = {
            "status": "COMPLETED",
            "type": "video",
            "verdict": verdict,
            "fake_ratio": round(final_fake_ratio, 2),
            "rolling_fake_ratio": round(final_rolling_ratio, 2),
            "total_frames": total_frames,
            "processed_frames": frame_count,
            "faces_processed": processed_count,
            "report_url": f"/report/{video_id}",
            "message": f"Real-time analysis completed: {verdict} (Final fake ratio: {final_fake_ratio:.2f}%)"
        }
        
        print(f"✅ [VIDEO ANALYSIS] Completed for {video_id[:8]}: {verdict} ({final_fake_ratio:.2f}% fake frames)")
    else:
        LIVE_RESULTS[video_id] = {
            "status": "ERROR",
            "type": "video",
            "error": "No faces detected in video"
        }

# =========================
# FILE TYPE DETECTION
# =========================
def detect_file_type(filename, content_type=None):
    """Detect if file is video or audio"""
    print(f"📄 [FILE DETECTION] Detecting type for: {filename}")
    print(f"📄 [FILE DETECTION] Content-Type: {content_type}")
    
    # Get file extension
    file_ext = os.path.splitext(filename)[1].lower()
    print(f"📄 [FILE DETECTION] File extension: {file_ext}")
    
    # Video extensions
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv', '.mpg', '.mpeg', '.m4v'}
    
    # Audio extensions  
    audio_extensions = {'.mp3', '.wav', '.m4a', '.flac', '.ogg', '.aac', '.wma', '.opus', '.amr'}
    
    # Check by extension first
    if file_ext in video_extensions:
        print(f"📄 [FILE DETECTION] Detected as VIDEO by extension")
        return "video"
    elif file_ext in audio_extensions:
        print(f"📄 [FILE DETECTION] Detected as AUDIO by extension")
        return "audio"
    
    # Fallback to content type
    if content_type:
        if 'video' in content_type:
            print(f"📄 [FILE DETECTION] Detected as VIDEO by content-type")
            return "video"
        elif 'audio' in content_type:
            print(f"📄 [FILE DETECTION] Detected as AUDIO by content-type")
            return "audio"
    
    # Final fallback - check file magic bytes
    print(f"📄 [FILE DETECTION] Could not determine file type, defaulting to video")
    return "video"  # Default to video for safety

# =========================
# API ENDPOINTS
# =========================
app = FastAPI(title="TERMINUS Deepfake Detection")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def root():
    models_status = {
        "video_file_analysis": file_model is not None,
        "live_camera": live_model is not None,
        "audio_feature_extractor": audio_feature_extractor is not None,
        "audio_classifier": audio_model is not None,
        "yolo_face_detector": face_session is not None
    }
    
    return {
        "message": "TERMINUS Deepfake Detection API v5.0", 
        "status": "ACTIVE",
        "mode": "Multi-Modal Analysis (Video + Audio)",
        "models": models_status,
        "device": DEVICE.upper()
    }

@app.get("/start_camera")
async def start_camera():
    """Start live camera with Krish model"""
    threading.Thread(target=live_camera_worker, daemon=True).start()
    return {"status": "CAMERA_LAUNCHED", "model": "Krish model", "mode": "Real-time"}

@app.post("/analyze")
async def analyze_file(bg_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload and analyze file (video or audio)"""
    print(f"\n📤 [UPLOAD] Received file: {file.filename}")
    print(f"📤 [UPLOAD] Content-Type: {file.content_type}")
    
    # Generate unique ID
    vid = str(uuid.uuid4())
    print(f"📤 [UPLOAD] Generated ID: {vid[:8]}")
    
    # Detect file type
    file_type = detect_file_type(file.filename, file.content_type)
    print(f"📤 [UPLOAD] Detected file type: {file_type}")
    
    # Save file to appropriate directory
    if file_type == "video":
        save_dir = UPLOAD_DIR
        analysis_func = analyze_file_worker
        message = "Video uploaded, starting REAL-TIME analysis..."
        model = "Celeb-DF"
        mode = "Real-time frame-by-frame"
    else:
        save_dir = AUDIO_UPLOAD_DIR
        analysis_func = analyze_audio_worker
        message = "Audio uploaded, starting spectral analysis..."
        model = "WavLM + Neural Network"
        mode = "Audio spectral analysis"
    
    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)
    
    # Save file with original extension
    file_ext = os.path.splitext(file.filename)[1]
    if not file_ext:
        file_ext = ".mp4" if file_type == "video" else ".mp3"
    
    path = os.path.join(save_dir, f"{vid}{file_ext}")
    
    print(f"📤 [UPLOAD] Saving to: {path}")
    
    # Save file
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    print(f"📤 [UPLOAD] File saved successfully: {os.path.getsize(path)} bytes")
    
    # Initialize result tracking
    LIVE_RESULTS[vid] = {
        "status": "WAITING", 
        "message": message,
        "mode": mode,
        "type": file_type
    }
    
    # Start analysis in background
    print(f"📤 [UPLOAD] Starting {file_type} analysis in background...")
    bg_tasks.add_task(analysis_func, path, vid)
    
    return {
        "video_id": vid, 
        "status": "STARTED",
        "message": f"{file_type.capitalize()} analysis started",
        "model": model,
        "type": file_type,
        "mode": mode,
        "duration_limit": f"{AUDIO_MAX_DURATION}s" if file_type == "audio" else "Real-time",
        "confidence_threshold": f"{AUDIO_TARGET_CONFIDENCE*100}%" if file_type == "audio" else "50%"
    }

@app.get("/progress/{video_id}")
def get_progress(video_id: str):
    """Get REAL-TIME analysis progress"""
    print(f"📊 [PROGRESS] Request for: {video_id[:8]}")
    result = LIVE_RESULTS.get(video_id, {"status": "NOT_FOUND"})
    print(f"📊 [PROGRESS] Status: {result.get('status')}, Type: {result.get('type')}")
    
    # Handle audio analysis progress
    if result.get("type") == "audio":
        if result["status"] == "COMPLETED":
            return {
                "status": "COMPLETED",
                "type": "audio",
                "verdict": result.get("verdict", "UNKNOWN"),
                "confidence": result.get("confidence", 0),
                "fake_probability": result.get("fake_probability", 0),
                "real_probability": result.get("real_probability", 0),
                "threshold": result.get("threshold", 65),
                "model": result.get("model", "WavLM"),
                "message": result.get("message", "")
            }
        elif result["status"] == "PROCESSING":
            return {
                "status": "PROCESSING",
                "type": "audio",
                "stage": result.get("stage", "Processing..."),
                "message": result.get("message", "Analyzing audio...")
            }
        elif result["status"] == "WAITING":
            return {
                "status": "WAITING",
                "type": "audio",
                "stage": "Waiting to start analysis...",
                "message": result.get("message", "Audio uploaded, starting analysis...")
            }
        elif result["status"] == "ERROR":
            return {
                "status": "ERROR",
                "type": "audio",
                "error": result.get("error", "Unknown error")
            }
    
    # Handle video analysis
    if result["status"] == "COMPLETED":
        return {
            "status": "COMPLETED",
            "type": "video",
            "verdict": result.get("verdict", "UNKNOWN"),
            "fake_ratio": result.get("fake_ratio", 0),
            "rolling_fake_ratio": result.get("rolling_fake_ratio", 0),
            "total_frames": result.get("total_frames", 0),
            "processed_frames": result.get("processed_frames", 0),
            "faces_processed": result.get("faces_processed", 0),
            "report_url": result.get("report_url", ""),
            "message": result.get("message", "")
        }
    elif result["status"] == "PROCESSING":
        return {
            "status": "PROCESSING",
            "type": "video",
            "fake_ratio": result.get("fake_ratio", 0),
            "rolling_fake_ratio": result.get("rolling_fake_ratio", 0),
            "current_prob": result.get("current_prob", 0),
            "total": result.get("total", 0),
            "processed": result.get("processed", 0),
            "faces_processed": result.get("faces_processed", 0),
            "progress": result.get("progress", 0),
            "stage": result.get("stage", "Processing..."),
            "prediction": result.get("prediction", "PENDING"),
            "confidence": result.get("confidence", 0)
        }
    elif result["status"] == "STOPPED":
        return {
            "status": "STOPPED",
            "type": "video",
            "message": result.get("message", "Analysis stopped"),
            "processed_frames": result.get("processed_frames", 0)
        }
    elif result["status"] == "ERROR":
        return {
            "status": "ERROR",
            "type": result.get("type", "unknown"),
            "error": result.get("error", "Unknown error")
        }
    elif result["status"] == "WAITING":
        return {
            "status": "WAITING",
            "type": "video",
            "message": "Video uploaded, waiting to start analysis..."
        }
    else:
        return result

@app.get("/result/{video_id}")
def get_result(video_id: str):
    """Get final analysis result"""
    result = LIVE_RESULTS.get(video_id)
    
    if not result:
        return JSONResponse(
            status_code=404,
            content={"error": "Video ID not found"}
        )
    
    if result["status"] != "COMPLETED":
        return {
            "status": result["status"],
            "message": "Analysis not completed yet",
            **{k: v for k, v in result.items() if k != "status"}
        }
    
    # Return appropriate result based on type
    if result.get("type") == "audio":
        return {
            "video_id": video_id,
            "status": "COMPLETED",
            "type": "audio",
            "verdict": result.get("verdict", "UNKNOWN"),
            "confidence": result.get("confidence", 0),
            "fake_probability": result.get("fake_probability", 0),
            "real_probability": result.get("real_probability", 0),
            "threshold": result.get("threshold", 65),
            "model": result.get("model", "WavLM"),
            "message": result.get("message", "Audio analysis completed")
        }
    else:
        # Video result
        return {
            "video_id": video_id,
            "status": "COMPLETED",
            "type": "video",
            "verdict": result.get("verdict", "UNKNOWN"),
            "fake_ratio": result.get("fake_ratio", 0),
            "rolling_fake_ratio": result.get("rolling_fake_ratio", 0),
            "total_frames": result.get("total_frames", 0),
            "processed_frames": result.get("processed_frames", 0),
            "faces_processed": result.get("faces_processed", 0),
            "report_url": result.get("report_url", f"/report/{video_id}"),
            "message": result.get("message", "Real-time analysis completed")
        }

@app.get("/history")
def get_history():
    """Get analysis history"""
    data = []
    
    # Get video analysis history
    for f in os.listdir(REPORT_DIR):
        if f.endswith(".csv"):
            try:
                df = pd.read_csv(os.path.join(REPORT_DIR, f))
                if len(df) > 0:
                    # Calculate average fake probability from CSV
                    if "Fake_Probability" in df.columns:
                        # Extract percentage from "85.23%"
                        fake_probs = []
                        for val in df["Fake_Probability"]:
                            try:
                                if isinstance(val, str):
                                    prob = float(val.replace("%", ""))
                                else:
                                    prob = float(val)
                                fake_probs.append(prob)
                            except:
                                continue
                        
                        if fake_probs:
                            avg_fake_prob = np.mean(fake_probs)
                        else:
                            avg_fake_prob = 0
                    else:
                        # Fallback to counting FAKE predictions
                        fake_count = len(df[df["Prediction"] == "FAKE"]) if "Prediction" in df.columns else 0
                        avg_fake_prob = (fake_count / len(df)) * 100
                    
                    verdict = "DEEPFAKE" if avg_fake_prob > 50 else "REAL"
                    data.append({
                        "id": f.split(".")[0], 
                        "type": "video",
                        "verdict": verdict, 
                        "ratio": round(avg_fake_prob, 2), 
                        "total": len(df),
                        "model": "Celeb-DF (Real-time)",
                        "mode": "Frame-by-frame",
                        "timestamp": os.path.getmtime(os.path.join(REPORT_DIR, f)) * 1000
                    })
            except Exception as e:
                print(f"Error reading {f}: {e}")
                continue
    
    # Get audio analysis history from LIVE_RESULTS
    for vid, result in LIVE_RESULTS.items():
        if result.get("status") == "COMPLETED" and result.get("type") == "audio":
            data.append({
                "id": vid,
                "type": "audio",
                "verdict": result.get("verdict", "UNKNOWN"),
                "ratio": result.get("confidence", 0),
                "total": 1,  # Single analysis
                "model": result.get("model", "WavLM"),
                "mode": "Audio analysis",
                "timestamp": int(pd.Timestamp.now().timestamp() * 1000)  # Current time
            })
    
    # Sort by timestamp (most recent first)
    data.sort(key=lambda x: x.get("timestamp", 0), reverse=True)
    
    return data

@app.get("/report/{video_id}")
def download_report(video_id: str):
    """Download analysis report"""
    csv_path = os.path.join(REPORT_DIR, f"{video_id}.csv")
    
    if not os.path.exists(csv_path):
        # Check if it's an audio analysis (no CSV report)
        result = LIVE_RESULTS.get(video_id)
        if result and result.get("type") == "audio":
            # Create a simple report for audio analysis
            import json
            report_data = {
                "video_id": video_id,
                "type": "audio",
                "status": result.get("status", "COMPLETED"),
                "verdict": result.get("verdict", "UNKNOWN"),
                "confidence": result.get("confidence", 0),
                "fake_probability": result.get("fake_probability", 0),
                "real_probability": result.get("real_probability", 0),
                "threshold": result.get("threshold", 65),
                "model": result.get("model", "WavLM"),
                "timestamp": pd.Timestamp.now().isoformat()
            }
            
            # Save as JSON
            json_path = os.path.join(REPORT_DIR, f"{video_id}.json")
            with open(json_path, "w") as f:
                json.dump(report_data, f, indent=2)
            
            return FileResponse(
                json_path,
                media_type="application/json",
                filename=f"terminus_audio_report_{video_id[:8]}.json"
            )
        
        return JSONResponse(
            status_code=404,
            content={"error": "Report not found"}
        )
    
    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=f"terminus_real_time_report_{video_id[:8]}.csv"
    )

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "device": DEVICE.upper(),
        "cuda_available": torch.cuda.is_available(),
        "models": {
            "file_model_loaded": file_model is not None,
            "live_model_loaded": live_model is not None,
            "audio_feature_extractor": audio_feature_extractor is not None,
            "audio_classifier": audio_model is not None,
            "yolo_face_detector": face_session is not None
        },
        "analysis_pending": len([v for v in LIVE_RESULTS.values() if v.get("status") in ["WAITING", "PROCESSING"]]),
        "mode": "Multi-modal analysis (Video + Audio)"
    }

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("🚀 TERMINUS Deepfake Detection v5.0 - DEBUG MODE")
    print("=" * 60)
    print(f"📁 Video upload directory: {UPLOAD_DIR}")
    print(f"🎵 Audio upload directory: {AUDIO_UPLOAD_DIR}")
    print(f"📊 Report directory: {REPORT_DIR}")
    print(f"⚡ Device: {DEVICE.upper()}")
    print(f"🔍 Video Analysis: {'✅' if file_model else '❌'} Celeb-DF model")
    print(f"🎵 Audio Analysis: {'✅' if audio_model else '❌'} WavLM model")
    print(f"🎥 Live Camera: {'✅' if live_model else '❌'} Krish model")
    print("=" * 60)
    print("🌐 Starting server on http://127.0.0.1:8000")
    print("📚 API Docs: http://127.0.0.1:8000/docs")
    print("=" * 60)
    print("💡 DEBUGGING ENABLED:")
    print("• Enhanced logging for file type detection")
    print("• Detailed audio processing logs")
    print("• Model initialization status")
    print("=" * 60)
    
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")