# =========================
# MAIN APPLICATION WITH API ENDPOINTS
# =========================
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import os
import uuid
import json
import pandas as pd
import numpy as np  # Import numpy here
from config import UPLOAD_DIR, REPORT_DIR, AUDIO_UPLOAD_DIR
from tools import (
    LIVE_RESULTS, analyze_audio_worker, analyze_file_worker, live_camera_worker,
    agentic_monitor
)
from agentic_monitor import agentic_monitor

app = FastAPI(title="TERMINUS Deepfake Detection (Agentic AI Enhanced)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def root():
    return {
        "message": "TERMINUS Deepfake Detection API v5.0 (Agentic AI Enhanced)", 
        "status": "ACTIVE",
        "mode": "Multi-Modal Analysis (Video + Audio) with Agentic AI Monitoring",
        "models": {
            "video_file_analysis": "Celeb-DF model with YOLO ONNX (real-time)",
            "live_camera": "Krish model with Ultralytics YOLO",
            "audio_analysis": "WavLM + Neural Network"
        },
        "agentic_ai": {
            "mode": "read_only_monitoring",
            "preserves_calculations": "100% original math maintained",
            "purpose": "display_and_monitoring_only"
        }
    }

@app.get("/start_camera")
async def start_camera():
    """Start live camera with Krish model"""
    import threading
    threading.Thread(target=live_camera_worker, daemon=True).start()
    return {
        "status": "CAMERA_LAUNCHED", 
        "model": "Krish model", 
        "mode": "Real-time",
        "agentic_ai": "monitoring_active"
    }

@app.get("/camera_status")
async def camera_status():
    """Check camera status"""
    import cv2
    cap = cv2.VideoCapture(0)
    is_opened = cap.isOpened()
    cap.release()
    
    return {
        "status": "active" if is_opened else "inactive",
        "camera_available": is_opened,
        "agentic_ai": "monitoring_active"
    }

@app.post("/analyze")
async def analyze_file(bg_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload and analyze video file with REAL-TIME Celeb-DF model"""
    # Generate unique ID
    vid = str(uuid.uuid4())
    
    # FIX: Proper file extension handling for audio
    filename = file.filename or "uploaded_file"
    file_ext = os.path.splitext(filename)[1].lower()
    
    # Handle audio files
    if file_ext in ['.mp3', '.wav', '.m4a', '.flac', '.ogg']:
        # Save audio file
        audio_path = os.path.join(AUDIO_UPLOAD_DIR, f"{vid}{file_ext}")
        try:
            with open(audio_path, "wb") as f: 
                # Read the file content
                content = await file.read()
                f.write(content)
            
            # Initialize result tracking
            LIVE_RESULTS[vid] = {
                "status": "WAITING", 
                "message": "Audio uploaded, starting analysis...",
                "mode": "Audio deepfake detection",
                "type": "audio"
            }
            
            # Start audio analysis in background
            bg_tasks.add_task(analyze_audio_worker, audio_path, vid)
            
            return {
                "video_id": vid, 
                "status": "STARTED",
                "message": "Audio analysis started with WavLM model",
                "model": "WavLM + Neural Network",
                "type": "audio"
            }
        except Exception as e:
            return JSONResponse(
                status_code=400,
                content={"error": f"Failed to save audio file: {str(e)}"}
            )
    
    # Handle video files (original functionality)
    elif file_ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
        # Save file with original extension
        if not file_ext:
            file_ext = ".mp4"
        
        path = os.path.join(UPLOAD_DIR, f"{vid}{file_ext}")
        
        try:
            with open(path, "wb") as f: 
                content = await file.read()
                f.write(content)
            
            # Initialize result tracking
            LIVE_RESULTS[vid] = {
                "status": "WAITING", 
                "message": "Video uploaded, starting REAL-TIME analysis...",
                "mode": "Real-time frame-by-frame",
                "type": "video"
            }
            
            # Start analysis in background
            bg_tasks.add_task(analyze_file_worker, path, vid)
            
            return {
                "video_id": vid, 
                "status": "STARTED",
                "message": "REAL-TIME analysis started with Celeb-DF model",
                "model": "Celeb-DF",
                "detector": "YOLO ONNX",
                "mode": "Real-time frame-by-frame",
                "type": "video"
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
    """Get REAL-TIME analysis progress"""
    result = LIVE_RESULTS.get(video_id, {"status": "NOT_FOUND"})
    
    if result.get("type") == "audio":
        # Handle audio analysis progress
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
            # Add agentic message if available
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
    
    # Handle video analysis (original functionality)
    if result["status"] == "COMPLETED":
        response = {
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
        # Add agentic message if available
        if "agentic_message" in result:
            response["agentic_info"] = result["agentic_message"]
        return response
    elif result["status"] == "PROCESSING":
        response = {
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
        # Add agentic message if available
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
        # Video result
        response = {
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
    
    # Add agentic info if available
    if "agentic_message" in result:
        response["agentic_info"] = result["agentic_message"]
    
    return response

@app.get("/agents/status")
def get_agents_status():
    """Get Agentic AI monitoring status"""
    stats = agentic_monitor.get_monitoring_stats()
    return {
        "agentic_ai": "active",
        "mode": "read_only_monitoring",
        "calculation_preservation": "100% original math maintained",
        "monitoring_stats": stats
    }

@app.get("/history")
def get_history():
    """Get analysis history"""
    import numpy as np  # Add import here to be safe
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
    from models import (
        DEVICE, file_model, live_model, audio_model, face_session,
        torch
    )
    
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
        "analysis_pending": len([v for v in LIVE_RESULTS.values() if v.get("status") in ["WAITING", "PROCESSING"]]),
        "mode": "Multi-modal analysis (Video + Audio)"
    }


if __name__ == "__main__":
    from models import DEVICE
    
    print("=" * 60)
    print("🚀 TERMINUS Deepfake Detection v5.0 (Agentic AI Enhanced)")
    print("=" * 60)
    print("🤖 Agentic AI Mode: Read-Only Monitoring")
    print("✅ 100% Original Calculations Preserved")
    print(f"📁 Upload directory: {UPLOAD_DIR}")
    print(f"🎵 Audio upload directory: {AUDIO_UPLOAD_DIR}")
    print(f"📊 Report directory: {REPORT_DIR}")
    print(f"⚡ Device: {DEVICE.upper()}")
    print(f"🔍 File Analysis: Celeb-DF model with REAL-TIME processing")
    print(f"🎵 Audio Analysis: WavLM model for deepfake audio detection")
    print(f"🎥 Live Camera: Krish model with Ultralytics YOLO")
    print("=" * 60)
    print("🌐 Starting server on http://127.0.0.1:8000")
    print("📚 API Docs: http://127.0.0.1:8000/docs")
    print("=" * 60)
    print("💡 IMPORTANT:")
    print("• File analysis opens a REAL-TIME window showing each frame")
    print("• Audio analysis supports: MP3, WAV, M4A, FLAC, OGG")
    print("• Press ESC to stop video analysis early")
    print("• Analysis runs frame-by-frame with live progress")
    print("• Agentic AI is READ-ONLY - ALL original calculations preserved")
    print("=" * 60)
    
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")