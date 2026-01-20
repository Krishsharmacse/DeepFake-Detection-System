# =========================
# CONFIGURATION & DIRECTORIES
# =========================
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Directory configurations
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
AUDIO_UPLOAD_DIR = os.path.join(BASE_DIR, "audio_uploads")

# Create directories
for folder in [UPLOAD_DIR, REPORT_DIR, AUDIO_UPLOAD_DIR]:
    os.makedirs(folder, exist_ok=True)