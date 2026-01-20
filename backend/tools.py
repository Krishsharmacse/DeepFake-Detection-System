# =========================
# TOOLS - UTILITY FUNCTIONS AND WORKERS
# =========================
import os
import cv2
import csv
import threading
import numpy as np
import pandas as pd
import torch
import time
from collections import deque
from PIL import Image
from torchvision import transforms
from agentic_monitor import agentic_monitor
from models import (
    file_model, live_model, audio_feature_extractor, audio_model,
    face_session, input_name, output_name, transform,
    DEVICE, IMG_SIZE, SEQ_LEN, EMA_ALPHA, YOLO_SIZE, CONF_THRES,
    AUDIO_TARGET_CONFIDENCE, AUDIO_MAX_DURATION, AUDIO_SAMPLE_RATE,YOLO_PATH
)
from ultralytics import YOLO
# Global results storage
LIVE_RESULTS = {}

# =========================
# FACE DETECTION FOR FILE ANALYSIS
# =========================

def detect_face_yolo(frame):
    """YOLO face detection for file analysis"""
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
        # Agentic monitoring ONLY - no change to logic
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

    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    
    # Apply transforms
    face_tensor = transform(Image.fromarray(face))
    
    # Agentic monitoring ONLY - no change to logic
    agentic_monitor.log_video_frame(0, True)
    
    return face_tensor, (x1, y1, x2, y2)

# =========================
# AUDIO ANALYSIS WORKER
# =========================

def analyze_audio_worker(audio_path, audio_id):
    """Analyze audio file for deepfake detection"""
    # Initialize status so progress endpoint doesn't 404
    LIVE_RESULTS[audio_id]["status"] = "PROCESSING"
    print(f"🎵 Worker started for ID: {audio_id}")
    
    try:
        # 1. Extract features exactly like the calibration script
        features = audio_feature_extractor.extract_features(audio_path)
        
        if features is None:
            raise ValueError("WavLM failed to extract features from this file.")
        
        # 2. Run Inference - YOUR ORIGINAL CALCULATION
        if audio_model is not None:
            # Note: features is already (1, 1024) or (1, 768)
            prediction = audio_model.predict(features, verbose=0)[0][0]
            confidence = float(prediction)
            
            # Using your 0.65 threshold from config
            is_fake = confidence >= AUDIO_TARGET_CONFIDENCE
            
            # Agentic monitoring ONLY - logs but doesn't change
            agentic_monitor.log_audio_prediction(confidence, "FAKE" if is_fake else "REAL")
            
            # Agentic message for display only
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
                "agentic_message": agentic_message  # For display only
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

# =========================
# WORKER: LIVE CAMERA
# =========================

def live_camera_worker():
    print("🎥 Initializing Live Camera with YOLO and Krish model...")
    try:
        from models import YOLO_PATH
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
                    
                    # YOUR ORIGINAL CALCULATION - UNCHANGED
                    smoothed_prob = (EMA_ALPHA * new_prob) + ((1 - EMA_ALPHA) * smoothed_prob)
                    prob = smoothed_prob
                    label = "FAKE" if smoothed_prob > 0.6 else "REAL"  # YOUR ORIGINAL THRESHOLD
                    color = (0, 0, 255) if label == "FAKE" else (0, 255, 0)
                    
                    # Agentic monitoring ONLY - doesn't change calculations
                    agentic_monitor.log_prediction(smoothed_prob, label, prob)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {prob*100:.1f}%", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Show frame count with Agentic indicator
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "🤖 Agentic AI", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        cv2.imshow("TERMINUS LIVE AGENT (Agentic Monitoring)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🎥 Camera stopped")

# =========================
# WORKER: FILE ANALYSIS
# =========================

def analyze_file_worker(video_path, video_id):
    """Real-time file analysis with frame-by-frame processing"""
    print(f"🔍 Starting REAL-TIME file analysis for {video_id[:8]} with Celeb-DF model...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        LIVE_RESULTS[video_id] = {"status": "ERROR", "error": "Cannot open video file"}
        return
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"📊 Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s")
    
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
    
    # FIX: Initialize current_fake_ratio
    current_fake_ratio = 0.0
    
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
                    "fake_ratio": rolling_fake_ratio,
                    "total": total_frames,
                    "processed": frame_count,
                    "progress": progress,
                    "stage": f"Analyzing... Frame {frame_count}/{total_frames} (no face)"
                }
            
            # Still show frame without face detection
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display_frame, f"Progress: {progress:.1f}%", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display_frame, "🤖 Agentic AI", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            cv2.imshow(window_name, display_frame)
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
                
                # YOUR ORIGINAL CALCULATIONS - UNCHANGED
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
                
                # Agentic monitoring ONLY - doesn't change calculations
                agentic_monitor.log_prediction(fake_prob, label, conf.item())
                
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
                
                # Agentic message for display only
                agentic_message = agentic_monitor.generate_agentic_message(label, fake_prob * 100)
                
                # Update LIVE_RESULTS
                LIVE_RESULTS[video_id] = {
                    "status": "PROCESSING",
                    "fake_ratio": round(current_fake_ratio, 2),
                    "rolling_fake_ratio": round(rolling_fake_ratio, 2),
                    "current_prob": round(fake_prob * 100, 2),
                    "total": total_frames,
                    "processed": frame_count,
                    "faces_processed": processed_count,
                    "progress": progress,
                    "stage": f"Analyzing... Frame {frame_count}/{total_frames}",
                    "prediction": label,
                    "confidence": round(conf.item() * 100, 2),
                    "agentic_message": agentic_message  # For display only
                }
                
            except Exception as e:
                print(f"❌ Inference error at frame {frame_count}: {e}")
        
        # Show progress on frame
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display_frame, f"Progress: {progress:.1f}%", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display_frame, "🤖 Agentic AI", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # current_fake_ratio is now always defined
        cv2.putText(display_frame, f"Fake Ratio: {current_fake_ratio:.1f}%", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Show frame
        cv2.imshow(window_name, display_frame)
        
        # Check for ESC key or window close
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            print("⏹️ Analysis stopped by user")
            LIVE_RESULTS[video_id] = {
                "status": "STOPPED",
                "message": "Analysis stopped by user",
                "processed_frames": frame_count
            }
            break
        
        # Update progress every 30 frames
        if frame_count % 30 == 0:
            print(f"📊 Frame {frame_count}/{total_frames} ({progress:.1f}%) - Fake ratio: {rolling_fake_ratio:.1f}%")
    
    cap.release()
    cv2.destroyWindow(window_name)
    
    # Calculate final results
    if processed_count > 0:
        final_fake_ratio = (fake_count / processed_count) * 100
        final_rolling_ratio = rolling_fake_ratio if 'rolling_fake_ratio' in locals() else final_fake_ratio
        
        # Determine verdict based on final rolling average
        verdict = "DEEPFAKE" if final_rolling_ratio > 50 else "REAL"
        
        # Agentic final message for display only
        agentic_stats = agentic_monitor.get_monitoring_stats()
        agentic_message = f"Agentic Monitoring: {verdict} detected. "
        agentic_message += f"Analyzed {frame_count} frames, {processed_count} with faces. "
        agentic_message += f"Final fake ratio: {final_fake_ratio:.1f}%."
        
        # Save detailed report
        from config import REPORT_DIR
        csv_path = os.path.join(REPORT_DIR, f"{video_id}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Prediction", "Fake_Probability", "Confidence"])
            writer.writerows(logs)
        
        # Store final result
        LIVE_RESULTS[video_id] = {
            "status": "COMPLETED",
            "verdict": verdict,
            "fake_ratio": round(final_fake_ratio, 2),
            "rolling_fake_ratio": round(final_rolling_ratio, 2),
            "total_frames": total_frames,
            "processed_frames": frame_count,
            "faces_processed": processed_count,
            "report_url": f"/report/{video_id}",
            "message": f"Real-time analysis completed: {verdict} (Final fake ratio: {final_fake_ratio:.2f}%)",
            "agentic_message": agentic_message  # For display only
        }
        
        print(f"✅ Real-time analysis completed for {video_id[:8]}: {verdict} ({final_fake_ratio:.2f}% fake frames)")
    else:
        LIVE_RESULTS[video_id] = {
            "status": "ERROR",
            "error": "No faces detected in video"
        }