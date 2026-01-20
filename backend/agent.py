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
from fastapi.responses import JSONResponse, FileResponse,HTMLResponse
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO
from collections import deque
import onnxruntime as ort
from transformers import Wav2Vec2FeatureExtractor, AutoModel
import tensorflow as tf
import time
import logging


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_MODEL_PATH = os.path.join(BASE_DIR, "best_celebdf_model.pt")
LIVE_MODEL_PATH = os.path.join(BASE_DIR, "best_celebdf_model_Krish.pt")
YOLO_PATH = r"D:\Vishb Raksha Sutra\models\yolov8s-face-lindevs.onnx"
YOLO_ONNX_PATH = r'D:\Vishb Raksha Sutra\models\yolov8s-face-lindevs.onnx'

AUDIO_MODEL_PATH = os.path.join(BASE_DIR, "wavlm_classifier_v2.keras")
WAVLM_MODEL_NAME = "microsoft/wavlm-base-plus"

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
AUDIO_UPLOAD_DIR = os.path.join(BASE_DIR, "audio_uploads")

for folder in [UPLOAD_DIR, REPORT_DIR, AUDIO_UPLOAD_DIR]:
    os.makedirs(folder, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
SEQ_LEN = 16  
EMA_ALPHA = 0.15
LIVE_RESULTS = {}
YOLO_SIZE = 640
CONF_THRES = 0.5

AUDIO_MAX_DURATION = 5
AUDIO_SAMPLE_RATE = 16000
AUDIO_TARGET_CONFIDENCE = 0.65

VIDEO_CONFIDENCE_THRESHOLD = 0.15  

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)



class AgenticAI:
    """Purely monitoring Agentic AI"""
    
    def __init__(self):
        self.start_time = time.time()
        self.frame_count = 0
        self.face_count = 0
        self.predictions_history = []
        self.audio_predictions = []
        print("🤖 Agentic AI Monitoring Layer Initialized (Read-Only Mode)")
    
    def log_video_frame(self, frame_num: int, has_face: bool, prediction: str = None):
        """Log video frame processing"""
        self.frame_count += 1
        if has_face:
            self.face_count += 1
        return has_face
    
    def log_prediction(self, fake_prob: float, label: str, confidence: float):
        """Log prediction"""
        self.predictions_history.append({
            "fake_prob": fake_prob,
            "label": label,
            "confidence": confidence,
            "timestamp": time.time()
        })
        return fake_prob, label, confidence
    
    def log_audio_prediction(self, confidence: float, verdict: str):
        """Log audio prediction"""
        self.audio_predictions.append({
            "confidence": confidence,
            "verdict": verdict,
            "timestamp": time.time()
        })
        return confidence, verdict
    
    def get_monitoring_stats(self):
        """Get monitoring statistics"""
        if not self.predictions_history:
            return {"status": "monitoring", "frames_processed": self.frame_count}
        
        recent = self.predictions_history[-10:] if len(self.predictions_history) >= 10 else self.predictions_history
        fake_probs = [p["fake_prob"] for p in recent]
        
        return {
            "status": "active",
            "frames_processed": self.frame_count,
            "faces_detected": self.face_count,
            "recent_predictions": len(recent),
            "avg_fake_prob": np.mean(fake_probs) if fake_probs else 0,
            "consistency": 1 - np.std(fake_probs) if len(fake_probs) > 1 else 1.0,
            "runtime_seconds": time.time() - self.start_time
        }
    
    def generate_agentic_message(self, original_verdict: str, original_confidence: float):
        """Generate agentic message"""
        stats = self.get_monitoring_stats()
        
        if stats["recent_predictions"] > 0:
            consistency_text = "High" if stats["consistency"] > 0.8 else "Moderate" if stats["consistency"] > 0.5 else "Low"
            message = f"Agentic Monitoring: {original_verdict} detected with {original_confidence:.1f}% confidence. "
            message += f"Consistency: {consistency_text}. "
            message += f"Frames analyzed: {self.frame_count}."
        else:
            message = f"Agentic Monitoring: {original_verdict} detected with {original_confidence:.1f}% confidence."
        
        return message

agentic_monitor = AgenticAI()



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

class AudioFeatureExtractor:
    def __init__(self, model_name="microsoft/wavlm-base-plus"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    def extract_features(self, audio_path):
        try:
            y, sr = librosa.load(audio_path, sr=AUDIO_SAMPLE_RATE)
            
            max_len = AUDIO_SAMPLE_RATE * AUDIO_MAX_DURATION
            if len(y) < max_len:
                y = np.pad(y, (0, max_len - len(y)), 'constant')
            else:
                y = y[:max_len]
            
            inputs = self.feature_extractor(y, sampling_rate=AUDIO_SAMPLE_RATE, 
                                          return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            hidden_states = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
            embedding = torch.mean(hidden_states, dim=1).cpu().numpy()
            return embedding
            
        except Exception as e:
            print(f"❌ Audio Feature Extraction Error: {e}")
            return None



def load_deepfake_model(path):
    """Load model using robust version method"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    
    model = CNN_BiLSTM().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    
    logging.info(f"✅ Video Model Loaded: {os.path.basename(path)} on {DEVICE}")
    return model

def load_audio_model(path):
    if os.path.exists(path):
        model = tf.keras.models.load_model(path)
        print(f"✅ Audio Model Loaded: {os.path.basename(path)}")
        return model
    return None


try:
    file_model = load_deepfake_model(FILE_MODEL_PATH)
except Exception as e:
    print(f"❌ Failed to load file model: {e}")
    file_model = None

try:
    live_model = load_deepfake_model(LIVE_MODEL_PATH)
except Exception as e:
    print(f"❌ Failed to load live model: {e}")
    live_model = None

audio_feature_extractor = AudioFeatureExtractor(WAVLM_MODEL_NAME)
audio_model = load_audio_model(AUDIO_MODEL_PATH)

# Load YOLO ONNX for file analysis
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
try:
    face_session = ort.InferenceSession(YOLO_ONNX_PATH, providers=providers)
    input_name = face_session.get_inputs()[0].name
    output_name = face_session.get_outputs()[0].name
    print("✅ YOLO ONNX loaded successfully")
except Exception as e:
    print(f"❌ Failed to load YOLO ONNX: {e}")
    face_session = None

# Transform (using robust version preprocessing)
def preprocess_face(face: np.ndarray) -> np.ndarray:
    """Preprocess face using robust version method"""
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = face.astype(np.float32) / 255.0

    # Normalize with ImageNet stats
    face = (face - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]

    face = np.transpose(face, (2, 0, 1))
    return face


def detect_face_yolo(frame):
    """YOLO face detection with robust preprocessing"""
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
        agentic_monitor.log_video_frame(0, False)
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
        agentic_monitor.log_video_frame(0, False)
        return None

    agentic_monitor.log_video_frame(0, True)
    

    face_tensor = preprocess_face(face)
    
    return face_tensor, (x1, y1, x2, y2)



def analyze_audio_worker(audio_path, audio_id):
    """Analyze audio file for deepfake detection"""
    LIVE_RESULTS[audio_id]["status"] = "PROCESSING"
    print(f"🎵 Worker started for ID: {audio_id}")
    
    try:
        features = audio_feature_extractor.extract_features(audio_path)
        
        if features is None:
            raise ValueError("WavLM failed to extract features from this file.")
        
        if audio_model is not None:
            prediction = audio_model.predict(features, verbose=0)[0][0]
            confidence = float(prediction)
            
            is_fake = confidence >= AUDIO_TARGET_CONFIDENCE
            
            agentic_monitor.log_audio_prediction(confidence, "FAKE" if is_fake else "REAL")
            
            agentic_message = agentic_monitor.generate_agentic_message(
                "FAKE" if is_fake else "REAL",
                confidence * 100
            )
            
            LIVE_RESULTS[audio_id].update({
                "status": "COMPLETED",
                "verdict": "FAKE" if is_fake else "REAL",
                "confidence": round(confidence * 100, 2),
                "fake_probability": round(confidence * 100, 2),
                "real_probability": round((1 - confidence) * 100, 2),
                "threshold": AUDIO_TARGET_CONFIDENCE * 100,
                "model": "WavLM + Calibrated NN (V2)",
                "message": f"Analysis complete. Result: {'FAKE' if is_fake else 'REAL'}",
                "agentic_message": agentic_message
            })
            print(f"✅ Audio {audio_id[:8]} processed: {'FAKE' if is_fake else 'REAL'}")
        else:
            raise RuntimeError("Audio Model V2 was not loaded properly at startup.")
            
    except Exception as e:
        print(f"❌ Audio Worker Error: {str(e)}")
        LIVE_RESULTS[audio_id].update({
            "status": "ERROR",
            "error": f"Internal analysis error: {str(e)}"
        })



def live_camera_worker():
    print("🎥 Initializing Live Camera with YOLO ONNX and Krish model...")
    
    if face_session is None:
        print("❌ YOLO ONNX not loaded properly")
        return
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    
   
    cam_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # Default fallback
    
    print(f"📷 Camera: {cam_width}x{cam_height} @ {fps:.1f} FPS")
    
    buffer = deque(maxlen=SEQ_LEN)
    smoothed_prob = 0.0
    frame_count = 0
    face_detected_count = 0
    
    # FPS calculation
    prev_time = time.time()
    fps_display = 0
    
    # Create window
    window_name = "TERMINUS LIVE AGENT (Agentic Monitoring)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    try:
        while True:
            # Calculate FPS
            current_time = time.time()
            fps_display = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
            prev_time = current_time
            
            ret, frame = cap.read()
            if not ret: 
                print("❌ Failed to grab frame")
                break
            
            frame_count += 1
            original_frame = frame.copy()
            
            # Resize and preprocess for YOLO
            h, w = frame.shape[:2]
            img = cv2.resize(frame, (YOLO_SIZE, YOLO_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))[None]  # Add batch dimension
            
            # Run YOLO inference
            preds = face_session.run([output_name], {input_name: img})[0]
            preds = np.transpose(np.squeeze(preds))
            
            # Filter predictions
            scores = preds[:, 4]
            preds = preds[scores > CONF_THRES]
            
            label = "NO FACE"
            color = (0, 255, 255)  # Yellow for no face
            prob_display = 0.0
            box_info = None
            
            if len(preds) > 0:
                # Extract boxes
                boxes = preds[:, :4]
                x1 = boxes[:, 0] - boxes[:, 2] / 2
                y1 = boxes[:, 1] - boxes[:, 3] / 2
                x2 = boxes[:, 0] + boxes[:, 2] / 2
                y2 = boxes[:, 1] + boxes[:, 3] / 2
                
                # Find largest box
                areas = (x2 - x1) * (y2 - y1)
                best_idx = np.argmax(areas)
                
                # Scale to original frame
                sx, sy = w / YOLO_SIZE, h / YOLO_SIZE
                x1_scaled = int(x1[best_idx] * sx)
                y1_scaled = int(y1[best_idx] * sy)
                x2_scaled = int(x2[best_idx] * sx)
                y2_scaled = int(y2[best_idx] * sy)
                
                # Ensure coordinates are within frame bounds
                x1_scaled = max(0, x1_scaled)
                y1_scaled = max(0, y1_scaled)
                x2_scaled = min(w, x2_scaled)
                y2_scaled = min(h, y2_scaled)
                
                # Extract face
                face_crop = original_frame[y1_scaled:y2_scaled, x1_scaled:x2_scaled]
                
                if face_crop.size > 0 and face_crop.shape[0] > 10 and face_crop.shape[1] > 10:
                    face_detected_count += 1
                    agentic_monitor.log_video_frame(frame_count, True)
                    
                    # Preprocess face for deepfake model
                    try:
                        # Convert BGR to RGB and preprocess
                        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                        face_processed = preprocess_face(face_rgb)
                        face_tensor = torch.tensor(face_processed).float()
                        
                        buffer.append(face_tensor)
                        
                        # Run deepfake detection when buffer is full
                        if live_model is not None and len(buffer) == SEQ_LEN:
                            try:
                                # Prepare input
                                inp = torch.stack(list(buffer)).unsqueeze(0).to(DEVICE)
                                
                                # Run inference
                                with torch.no_grad():
                                    logits = live_model(inp)
                                    probs = torch.softmax(logits, dim=1)
                                    conf, pred = torch.max(probs, dim=1)
                                
                                # Get probabilities
                                fake_prob = probs[0, 1].item()  # Fake probability
                                real_prob = probs[0, 0].item()  # Real probability
                                
                                # EMA smoothing
                                smoothed_prob = (EMA_ALPHA * fake_prob) + ((1 - EMA_ALPHA) * smoothed_prob)
                                
                                # Determine label
                                label = "FAKE" if pred.item() == 1 else "REAL"
                                color = (0, 0, 255) if label == "FAKE" else (0, 255, 0)  # Red for FAKE, Green for REAL
                                prob_display = smoothed_prob * 100
                                
                                # Log to agentic monitor
                                agentic_monitor.log_prediction(smoothed_prob, label, conf.item())
                                
                            except Exception as e:
                                print(f"⚠️ Deepfake model inference error: {e}")
                                label = "MODEL ERROR"
                                color = (255, 0, 0)  # Blue for error
                        else:
                            # Buffer not full yet
                            label = f"BUFFERING {len(buffer)}/{SEQ_LEN}"
                            color = (255, 255, 0)  # Cyan for buffering
                            
                    except Exception as e:
                        print(f"⚠️ Face preprocessing error: {e}")
                        label = "PREPROCESS ERROR"
                        color = (255, 0, 0)
                    
                    # Store box info for drawing
                    box_info = (x1_scaled, y1_scaled, x2_scaled, y2_scaled)
                else:
                    # Face too small or invalid
                    agentic_monitor.log_video_frame(frame_count, False)
                    label = "FACE TOO SMALL"
                    color = (0, 165, 255)  # Orange
            else:
                # No face detected
                agentic_monitor.log_video_frame(frame_count, False)
                label = "NO FACE"
                color = (0, 255, 255)  # Yellow
            
            # Draw on frame
            display_frame = original_frame.copy()
            
            # Draw face box if detected
            if box_info:
                x1, y1, x2, y2 = box_info
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(display_frame, f"{label} {prob_display:.1f}%", 
                          (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Add info overlay
            y_offset = 30
            line_height = 25
            
            # Frame info
            cv2.putText(display_frame, f"Frame: {frame_count}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            y_offset += line_height
            
            # FPS
            cv2.putText(display_frame, f"FPS: {fps_display:.1f}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            y_offset += line_height
            
            # Detection info
            cv2.putText(display_frame, f"Faces: {face_detected_count}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            y_offset += line_height
            
            # Buffer status
            buffer_status = f"Buffer: {len(buffer)}/{SEQ_LEN}"
            cv2.putText(display_frame, buffer_status, 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            y_offset += line_height
            
            # Agentic AI indicator
            cv2.putText(display_frame, "🤖 Agentic AI Monitoring", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            y_offset += line_height
            
            # Add smoothed probability if available
            if prob_display > 0:
                cv2.putText(display_frame, f"Smoothed: {prob_display:.1f}%", 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                y_offset += line_height
            
            # Display instructions
            cv2.putText(display_frame, "Press 'Q' to quit", 
                       (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow(window_name, display_frame)
            
            # Check for quit key
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q') or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("🛑 Quit requested by user")
                break
            
            # Print status every 100 frames
            if frame_count % 100 == 0:
                print(f"📊 Frame {frame_count}: {label} ({prob_display:.1f}%), Faces detected: {face_detected_count}")
                
    except Exception as e:
        print(f"❌ Live camera error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("🎥 Camera stopped")
        
        # Final statistics
        if frame_count > 0:
            print(f"📈 Final stats: {frame_count} frames, {face_detected_count} faces detected")
            print(f"📈 Average face detection rate: {(face_detected_count/frame_count)*100:.1f}%")
# =========================
def analyze_file_worker(video_path, video_id):
    """Video analysis with OpenCV display COMMENTED OUT (Headless mode)"""
    logging.info(f"🔍 Starting forensic analysis for {video_id[:8]}...")
    
    if not os.path.exists(video_path):
        LIVE_RESULTS[video_id] = {"status": "ERROR", "error": "Video file not found"}
        return
    
    if file_model is None:
        LIVE_RESULTS[video_id] = {"status": "ERROR", "error": "Video model not loaded"}
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        LIVE_RESULTS[video_id] = {"status": "ERROR", "error": "Cannot open video file"}
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0
    
    logging.info(f"📊 Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s")
    
    frame_buffer = deque(maxlen=SEQ_LEN)
    logs = []
    fake_count = 0
    total_sequences = 0
    frame_count = 0
    processed_faces = 0
    
    # --- NECESSARY INIT (Required so calculation doesn't crash) ---
    fake_ratio = 0.0
    confidence = 0.0
    label = "ANALYZING"
    agentic_message = "Initializing agentic monitoring..."
    # --------------------------------------------------------------
    
    # window_name = f"TERMINUS FILE SCAN: {video_id[:8]}"
    # cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # <--- COMMENTED OUT
    
    LIVE_RESULTS[video_id] = {
        "status": "PROCESSING",
        "total_frames": total_frames,
        "processed": 0,
        "progress": 0,
        "message": "Starting forensic analysis..."
    }
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        progress = (frame_count / total_frames) * 100
        
        result = detect_face_yolo(frame)
        
        if result is None:
            # No face detected in this frame
            if frame_count % 10 == 0:
                LIVE_RESULTS[video_id] = {
                    "status": "PROCESSING",
                    "total_frames": total_frames,
                    "processed": frame_count,
                    "progress": round(progress, 2),
                    "fake_count": fake_count,
                    "total_sequences": total_sequences,
                    "stage": f"Analyzing... Frame {frame_count}/{total_frames} (no face)",
                    "fake_ratio": round(fake_ratio * 100, 2), # Now safe to use
                    "current_prediction": label,
                    "current_confidence": round(confidence, 2)
                }
            
            # --- DISPLAY LOGIC COMMENTED OUT ---
            # display_frame = frame.copy()
            # cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", (10, 30), 
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            # cv2.putText(display_frame, f"Progress: {progress:.1f}%", (10, 60), 
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            # cv2.putText(display_frame, "🤖 Agentic AI", (10, 90), 
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # cv2.imshow(window_name, display_frame)
            # if cv2.waitKey(1) & 0xFF == 27:
            #     break
            # -----------------------------------
            continue
        
        face_tensor, (x1, y1, x2, y2) = result
        frame_buffer.append(face_tensor)
        processed_faces += 1
        
        if len(frame_buffer) == SEQ_LEN:
            try:
                # Convert to tensor and run inference (ROBUST VERSION METHOD)
                input_seq = torch.tensor(
                    np.array(frame_buffer),
                    dtype=torch.float32
                ).unsqueeze(0).to(DEVICE)
                
                with torch.no_grad():
                    logits = file_model(input_seq)
                    probs = torch.softmax(logits, dim=1)
                    conf, pred = torch.max(probs, dim=1)
                
                is_fake = pred.item() == 1
                confidence = conf.item() * 100
                fake_prob = probs[0, 1].item() * 100  # Fake probability percentage
                
                total_sequences += 1
                if is_fake:
                    fake_count += 1
                
                label = "FAKE" if is_fake else "REAL"
                color = (0, 0, 255) if is_fake else (0, 255, 0)
                
                # Agentic monitoring
                agentic_monitor.log_prediction(fake_prob/100, label, confidence/100)
                
                # --- DISPLAY LOGIC COMMENTED OUT ---
                # Draw on frame
                # cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                # cv2.putText(frame, f"{label} {fake_prob:.1f}%", 
                #            (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                # -----------------------------------
                
                # Add to logs
                logs.append([
                    round(timestamp, 2),
                    label,
                    f"{fake_prob:.2f}%",
                    f"{confidence:.2f}%"
                ])
                
                # Calculate current fake ratio (ROBUST VERSION METHOD)
                EPSILON = 0.02  # very small reduction (2%)
                raw_fake_ratio = fake_count / max(total_sequences, 1)
                fake_ratio = max(0.0, raw_fake_ratio - EPSILON)
                
                # Agentic message
                agentic_message = agentic_monitor.generate_agentic_message(label, fake_prob)
                
                # Update LIVE_RESULTS
                LIVE_RESULTS[video_id] = {
                    "status": "PROCESSING",
                    "fake_count": fake_count,
                    "total_sequences": total_sequences,
                    "fake_ratio": round(fake_ratio * 100, 2),
                    "current_confidence": round(confidence, 2),
                    "current_prediction": label,
                    "total_frames": total_frames,
                    "processed": frame_count,
                    "faces_processed": processed_faces,
                    "progress": round(progress, 2),
                    "stage": f"Analyzing... Frame {frame_count}/{total_frames}",
                    "agentic_message": agentic_message
                }
                
            except Exception as e:
                logging.error(f"Inference error at frame {frame_count}: {e}")
        
        # --- DISPLAY LOGIC COMMENTED OUT ---
        # Show progress on frame
        # display_frame = frame.copy()
        # cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", (10, 30), 
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        # cv2.putText(display_frame, f"Progress: {progress:.1f}%", (10, 60), 
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        # cv2.putText(display_frame, "🤖 Agentic AI", (10, 90), 
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Show current fake ratio
        # current_fake_ratio = (fake_count / total_sequences * 100) if total_sequences else 0
        # cv2.putText(display_frame, f"Fake Ratio: {current_fake_ratio:.1f}%", (10, 120), 
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        # cv2.putText(display_frame, f"Threshold: {VIDEO_CONFIDENCE_THRESHOLD*100:.0f}%", (10, 150), 
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # cv2.imshow(window_name, display_frame)
        
        # key = cv2.waitKey(1) & 0xFF
        # if key == 27 or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        #     logging.info("Analysis stopped by user")
        #     LIVE_RESULTS[video_id] = {
        #         "status": "STOPPED",
        #         "message": "Analysis stopped by user",
        #         "processed_frames": frame_count
        #     }
        #     break
        # -----------------------------------
        
        if frame_count % 30 == 0:
            current_fake_ratio = (fake_count / total_sequences * 100) if total_sequences else 0
            logging.info(f"Frame {frame_count}/{total_frames} ({progress:.1f}%) - Fake ratio: {current_fake_ratio:.1f}%")
    
    cap.release()
    # cv2.destroyWindow(window_name) # <--- COMMENTED OUT
    
    # FINAL CALCULATION (ROBUST VERSION METHOD)
    if total_sequences > 0:
        fake_ratio = (fake_count / total_sequences)
        
        # ROBUST VERSION VERDICT: Using 15% threshold
        verdict = "DEEPFAKE" if fake_ratio > VIDEO_CONFIDENCE_THRESHOLD else "REAL"
        
        # Save report
        report_path = os.path.join(REPORT_DIR, f"{video_id}.csv")
        with open(report_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp (s)", "Prediction", "Fake_Probability", "Confidence"])
            writer.writerows(logs)
        
        # Agentic final message
        agentic_message = f"Agentic Monitoring: {verdict} detected. "
        agentic_message += f"Analyzed {frame_count} frames, {processed_faces} faces. "
        agentic_message += f"Final fake ratio: {fake_ratio*100:.1f}% (Threshold: {VIDEO_CONFIDENCE_THRESHOLD*100}%)."
        
        # Store final result
        LIVE_RESULTS[video_id] = {
            "status": "COMPLETED",
            "verdict": verdict,
            "fake_count": fake_count,
            "total_sequences": total_sequences,
            "fake_ratio": round(fake_ratio * 100, 2),
            "threshold": VIDEO_CONFIDENCE_THRESHOLD * 100,
            "total_frames": total_frames,
            "processed_frames": frame_count,
            "faces_processed": processed_faces,
            "report_url": f"/report/{video_id}",
            "message": f"Forensic analysis completed: {verdict} (Fake ratio: {fake_ratio*100:.2f}%)",
            "agentic_message": agentic_message,
            "details": {
                "calculation_method": "Robust version (15% threshold)",
                "sequences_analyzed": total_sequences,
                "fake_sequences": fake_count,
                "frames_with_faces": processed_faces
            }
        }
        
        logging.info(f"✅ Analysis completed for {video_id[:8]}: {verdict} (Fake ratio: {fake_ratio*100:.2f}%)")
    else:
        LIVE_RESULTS[video_id] = {
            "status": "ERROR",
            "error": "No valid face sequences detected in video"
        }
# =========================
# API ENDPOINTS
# =========================
# =========================
# API ENDPOINTS
# =========================
# =========================
# API ENDPOINTS
# =========================
app = FastAPI(title="TERMINUS Deepfake Detection (Robust Forensic Version)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Define Frontend Directory relative to backend
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "Frontend"))

# Mount Static Files (Allows loading app.js and style.css)
from fastapi.staticfiles import StaticFiles
if os.path.exists(FRONTEND_DIR):
    app.mount("/Frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
else:
    print(f"⚠️ WARNING: Frontend directory not found at {FRONTEND_DIR}")

@app.get("/", response_class=HTMLResponse)
def serve_root():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.exists(index_path):
        return f"<h1>Error: index.html not found</h1><p>Path: {index_path}</p>"
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()



@app.get("/start_camera")
async def start_camera():
    threading.Thread(target=live_camera_worker, daemon=True).start()
    return {
        "status": "CAMERA_LAUNCHED", 
        "model": "Krish model", 
        "mode": "Real-time",
        "agentic_ai": "monitoring_active"
    }

@app.post("/analyze")
async def analyze_file(bg_tasks: BackgroundTasks, file: UploadFile = File(...)):
    vid = str(uuid.uuid4())
    
    filename = file.filename or "uploaded_file"
    file_ext = os.path.splitext(filename)[1].lower()
    
    if file_ext in ['.mp3', '.wav', '.m4a', '.flac', '.ogg']:
        audio_path = os.path.join(AUDIO_UPLOAD_DIR, f"{vid}{file_ext}")
        try:
            with open(audio_path, "wb") as f: 
                content = await file.read()
                f.write(content)
            
            LIVE_RESULTS[vid] = {
                "status": "WAITING", 
                "message": "Audio uploaded, starting analysis...",
                "mode": "Audio deepfake detection",
                "type": "audio"
            }
            
            bg_tasks.add_task(analyze_audio_worker, audio_path, vid)
            
            return {
                "video_id": vid, 
                "status": "STARTED",
                "message": "Audio analysis started with WavLM model",
                "model": "WavLM + Neural Network",
                "type": "audio",
                "duration_limit": f"{AUDIO_MAX_DURATION}s",
                "confidence_threshold": f"{AUDIO_TARGET_CONFIDENCE*100}%"
            }
        except Exception as e:
            return JSONResponse(
                status_code=400,
                content={"error": f"Failed to save audio file: {str(e)}"}
            )
    
    elif file_ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
        if not file_ext:
            file_ext = ".mp4"
        
        path = os.path.join(UPLOAD_DIR, f"{vid}{file_ext}")
        
        try:
            with open(path, "wb") as f: 
                content = await file.read()
                f.write(content)
            
            LIVE_RESULTS[vid] = {
                "status": "WAITING", 
                "message": "Video uploaded, starting forensic analysis...",
                "mode": "Robust forensic calculation",
                "type": "video",
                "calculation_method": "15% threshold (Robust version)"
            }
            
            bg_tasks.add_task(analyze_file_worker, path, vid)
            
            return {
                "video_id": vid, 
                "status": "STARTED",
                "message": "Forensic analysis started with robust calculation",
                "model": "Celeb-DF (Robust version)",
                "detector": "YOLO ONNX",
                "type": "video",
                "sequence_length": SEQ_LEN,
                "threshold": f"{VIDEO_CONFIDENCE_THRESHOLD*100}%",
                "calculation": "Fake ratio > 15% = DEEPFAKE",
                "window": "TERMINUS FILE SCAN window will open shortly"
            }
        except Exception as e:
            return JSONResponse(
                status_code=400,
                content={"error": f"Failed to save video file: {str(e)}"}
            )
    else:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unsupported file type: {file_ext}. Supported: mp4, avi, mov, mkv, webm, mp3, wav, m4a, flac, ogg"}
        )

@app.get("/progress/{video_id}")
def get_progress(video_id: str):
    result = LIVE_RESULTS.get(video_id, {"status": "NOT_FOUND"})
    
    if result.get("type") == "audio":
        if result["status"] == "COMPLETED":
            response = {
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
            if "agentic_message" in result:
                response["agentic_info"] = result["agentic_message"]
            return response
        elif result["status"] == "PROCESSING":
            return {
                "status": "PROCESSING",
                "type": "audio",
                "stage": "Extracting audio features...",
                "message": "Analyzing audio with WavLM model"
            }
        elif result["status"] == "WAITING":
            return {
                "status": "WAITING",
                "type": "audio",
                "stage": "Waiting to start analysis...",
                "message": "Audio uploaded, starting analysis..."
            }
    
    # Video analysis
    if result["status"] == "COMPLETED":
        response = {
            "status": "COMPLETED",
            "type": "video",
            "verdict": result.get("verdict", "UNKNOWN"),
            "fake_count": result.get("fake_count", 0),
            "total_sequences": result.get("total_sequences", 0),
            "fake_ratio": result.get("fake_ratio", 0),
            "threshold": result.get("threshold", VIDEO_CONFIDENCE_THRESHOLD * 100),
            "total_frames": result.get("total_frames", 0),
            "processed_frames": result.get("processed_frames", 0),
            "faces_processed": result.get("faces_processed", 0),
            "report_url": result.get("report_url", ""),
            "message": result.get("message", ""),
            "calculation_method": "Robust version (15% threshold)"
        }
        if "agentic_message" in result:
            response["agentic_info"] = result["agentic_message"]
        if "details" in result:
            response["details"] = result["details"]
        return response
    elif result["status"] == "PROCESSING":
        response = {
            "status": "PROCESSING",
            "type": "video",
            "fake_count": result.get("fake_count", 0),
            "total_sequences": result.get("total_sequences", 0),
            "fake_ratio": result.get("fake_ratio", 0),
            "current_confidence": result.get("current_confidence", 0),
            "current_prediction": result.get("current_prediction", "PENDING"),
            "total_frames": result.get("total_frames", 0),
            "processed": result.get("processed", 0),
            "faces_processed": result.get("faces_processed", 0),
            "progress": result.get("progress", 0),
            "stage": result.get("stage", "Processing..."),
            "threshold": VIDEO_CONFIDENCE_THRESHOLD * 100
        }
        if "agentic_message" in result:
            response["agentic_info"] = result["agentic_message"]
        return response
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
    
    if result.get("type") == "audio":
        response = {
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
        response = {
            "video_id": video_id,
            "status": "COMPLETED",
            "type": "video",
            "verdict": result.get("verdict", "UNKNOWN"),
            "fake_count": result.get("fake_count", 0),
            "total_sequences": result.get("total_sequences", 0),
            "fake_ratio": result.get("fake_ratio", 0),
            "threshold": result.get("threshold", VIDEO_CONFIDENCE_THRESHOLD * 100),
            "total_frames": result.get("total_frames", 0),
            "processed_frames": result.get("processed_frames", 0),
            "faces_processed": result.get("faces_processed", 0),
            "report_url": result.get("report_url", f"/report/{video_id}"),
            "message": result.get("message", "Forensic analysis completed"),
            "calculation_method": "Robust version (15% threshold)"
        }
    
    if "agentic_message" in result:
        response["agentic_info"] = result["agentic_message"]
    if "details" in result:
        response["details"] = result["details"]
    
    return response

@app.get("/agents/status")
def get_agents_status():
    stats = agentic_monitor.get_monitoring_stats()
    return {
        "agentic_ai": "active",
        "mode": "read_only_monitoring",
        "calculation_preservation": "100% original math maintained",
        "monitoring_stats": stats,
        "video_calculation": "Using robust forensic version (15% threshold)"
    }

@app.get("/history")
def get_history():
    data = []
    
    for f in os.listdir(REPORT_DIR):
        if f.endswith(".csv"):
            try:
                df = pd.read_csv(os.path.join(REPORT_DIR, f))
                if len(df) > 0:
                    if "Fake_Probability" in df.columns:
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
                        fake_count = len(df[df["Prediction"] == "FAKE"]) if "Prediction" in df.columns else 0
                        avg_fake_prob = (fake_count / len(df)) * 100
                    
                    # Use robust version threshold (15%)
                    verdict = "DEEPFAKE" if avg_fake_prob > 15 else "REAL"
                    data.append({
                        "id": f.split(".")[0], 
                        "type": "video",
                        "verdict": verdict, 
                        "ratio": round(avg_fake_prob, 2), 
                        "total": len(df),
                        "model": "Celeb-DF (Robust Forensic)",
                        "mode": "Frame-by-frame",
                        "threshold": "15%",
                        "timestamp": os.path.getmtime(os.path.join(REPORT_DIR, f)) * 1000
                    })
            except Exception as e:
                print(f"Error reading {f}: {e}")
                continue
    
    for vid, result in LIVE_RESULTS.items():
        if result.get("status") == "COMPLETED" and result.get("type") == "audio":
            data.append({
                "id": vid,
                "type": "audio",
                "verdict": result.get("verdict", "UNKNOWN"),
                "ratio": result.get("confidence", 0),
                "total": 1,
                "model": result.get("model", "WavLM"),
                "mode": "Audio analysis",
                "threshold": "65%",
                "timestamp": int(pd.Timestamp.now().timestamp() * 1000)
            })
    
    data.sort(key=lambda x: x.get("timestamp", 0), reverse=True)
    
    return data

@app.get("/report/{video_id}")
def download_report(video_id: str):
    csv_path = os.path.join(REPORT_DIR, f"{video_id}.csv")
    
    if not os.path.exists(csv_path):
        result = LIVE_RESULTS.get(video_id)
        if result and result.get("type") == "audio":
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
        filename=f"terminus_forensic_report_{video_id[:8]}.csv"
    )

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "device": DEVICE.upper(),
        "cuda_available": torch.cuda.is_available(),
        "models": {
            "file_model_loaded": file_model is not None,
            "live_model_loaded": live_model is not None,
            "audio_model_loaded": audio_model is not None,
            "yolo_onnx_loaded": face_session is not None
        },
        "agentic_ai": {
            "active": True,
            "mode": "read_only_monitoring",
            "preserves_calculations": True
        },
        "video_calculation": {
            "method": "Robust forensic version",
            "threshold": f"{VIDEO_CONFIDENCE_THRESHOLD*100}%",
            "sequence_length": SEQ_LEN
        },
        "analysis_pending": len([v for v in LIVE_RESULTS.values() if v.get("status") in ["WAITING", "PROCESSING"]]),
        "mode": "Multi-modal forensic analysis (Video + Audio)"
    }

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("🚀 TERMINUS Deepfake Detection v5.0 (Robust Forensic Version)")
    print("=" * 60)
    print("🤖 Agentic AI Mode: Read-Only Monitoring")
    print("✅ Using Robust Forensic Calculation Method")
    print(f"📁 Upload directory: {UPLOAD_DIR}")
    print(f"🎵 Audio upload directory: {AUDIO_UPLOAD_DIR}")
    print(f"📊 Report directory: {REPORT_DIR}")
    print(f"⚡ Device: {DEVICE.upper()}")
    print(f"🔍 File Analysis: Using robust forensic calculation (15% threshold)")
    print(f"🎵 Audio Analysis: WavLM model (65% threshold)")
    print(f"🎥 Live Camera: Krish model with Ultralytics YOLO")
    print(f"📊 Video Threshold: {VIDEO_CONFIDENCE_THRESHOLD*100}% (Fake ratio > {VIDEO_CONFIDENCE_THRESHOLD*100}% = DEEPFAKE)")
    print(f"📊 Sequence length: {SEQ_LEN} frames for LSTM")
    print(f"🎵 Audio duration: {AUDIO_MAX_DURATION}s, Sample rate: {AUDIO_SAMPLE_RATE}Hz")
    print("=" * 60)
    print("🌐 Starting server on http://127.0.0.1:8000")
    print("📚 API Docs: http://127.0.0.1:8000/docs")
    print("=" * 60)
    print("💡 FORENSIC CALCULATION METHOD:")
    print("• Fake ratio = (fake_sequences / total_sequences) * 100%")
    print(f"• If fake ratio > {VIDEO_CONFIDENCE_THRESHOLD*100}% → DEEPFAKE")
    print(f"• If fake ratio ≤ {VIDEO_CONFIDENCE_THRESHOLD*100}% → REAL")
    print("• Agentic AI provides monitoring without affecting calculations")
    print("=" * 60)
     
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")