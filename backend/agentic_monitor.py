# =========================
# AGENTIC AI LAYER (PURE MONITORING - NO CALCULATION CHANGES)
# =========================
import time
import numpy as np

class AgenticAI:
   
    def __init__(self):
        self.start_time = time.time()
        self.frame_count = 0
        self.face_count = 0
        self.predictions_history = []
        self.audio_predictions = []
        print("🤖 Agentic AI Monitoring Layer Initialized (Read-Only Mode)")
    
    def log_video_frame(self, frame_num: int, has_face: bool, prediction: str = None):
        """Log video frame processing - NO CALCULATION CHANGES"""
        self.frame_count += 1
        if has_face:
            self.face_count += 1
        return has_face  # Return original value
    
    def log_prediction(self, fake_prob: float, label: str, confidence: float):
        """Log prediction - NO CALCULATION CHANGES"""
        self.predictions_history.append({
            "fake_prob": fake_prob,
            "label": label,
            "confidence": confidence,
            "timestamp": time.time()
        })
        # Return original values unchanged
        return fake_prob, label, confidence
    
    def log_audio_prediction(self, confidence: float, verdict: str):
        """Log audio prediction - NO CALCULATION CHANGES"""
        self.audio_predictions.append({
            "confidence": confidence,
            "verdict": verdict,
            "timestamp": time.time()
        })
        # Return original values unchanged
        return confidence, verdict
    
    def get_monitoring_stats(self):
        """Get monitoring statistics - FOR DISPLAY ONLY"""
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
        """Generate agentic message - FOR DISPLAY ONLY, NO CALCULATION CHANGES"""
        stats = self.get_monitoring_stats()
        
        if stats["recent_predictions"] > 0:
            consistency_text = "High" if stats["consistency"] > 0.8 else "Moderate" if stats["consistency"] > 0.5 else "Low"
            message = f"Agentic Monitoring: {original_verdict} detected with {original_confidence:.1f}% confidence. "
            message += f"Consistency: {consistency_text}. "
            message += f"Frames analyzed: {self.frame_count}."
        else:
            message = f"Agentic Monitoring: {original_verdict} detected with {original_confidence:.1f}% confidence."
        
        return message

# Initialize Agentic AI (Monitoring Only)
agentic_monitor = AgenticAI()