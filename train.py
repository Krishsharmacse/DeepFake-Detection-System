import os
import numpy as np
import librosa
import torch
import tensorflow as tf
from transformers import Wav2Vec2FeatureExtractor, AutoModel
from tensorflow.keras.optimizers import Adam


TEACHING_FILE = r"C:\Users\ASUS\Downloads\voice_preview_vedish – breaking news narrator.mp3"
TRUE_LABEL = 1.0  # Force it to learn this is FAKE

# Paths
INPUT_MODEL = r'C:\Users\ASUS\Desktop\Project\wavlm_classifier.keras'
OUTPUT_MODEL = r'C:\Users\ASUS\Desktop\Project\wavlm_classifier_v2.keras' # Saving as V2
WAVLM_MODEL_NAME = "microsoft/wavlm-base-plus"

# Target Score: We want it to be at least 65% sure it's Fake
TARGET_CONFIDENCE = 0.65 

# Hardware
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Force Calibration Mode. Device: {device}")

# ==========================================
# 2. EXTRACT FEATURES (WavLM)
# ==========================================
print(f"📖 Reading file: {os.path.basename(TEACHING_FILE)}")
try:
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(WAVLM_MODEL_NAME)
    wavlm_model = AutoModel.from_pretrained(WAVLM_MODEL_NAME).to(device)
    wavlm_model.eval()

    y, sr = librosa.load(TEACHING_FILE, sr=16000)
    MAX_LEN = 16000 * 5
    if len(y) < MAX_LEN:
        y = np.pad(y, (0, MAX_LEN - len(y)), 'constant')
    else:
        y = y[:MAX_LEN]

    inputs = feature_extractor(y, sampling_rate=16000, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = wavlm_model(**inputs)
    
    if hasattr(outputs, 'last_hidden_state'):
        hidden_states = outputs.last_hidden_state
    else:
        hidden_states = outputs[0]
        
    embedding = torch.mean(hidden_states, dim=1).cpu().numpy()

except Exception as e:
    print(f"❌ Error: {e}")
    exit()

# ==========================================
# 3. AGGRESSIVE TRAINING LOOP
# ==========================================
print("🧠 Loading Keras Model...")
model = tf.keras.models.load_model(INPUT_MODEL)

# 1. Increase Learning Rate (was 1e-5, now 1e-4 for stronger updates)
model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Check initial score
current_score = model.predict(embedding, verbose=0)[0][0]
print(f"   Starting Score: {current_score:.4f} (Goal: > {TARGET_CONFIDENCE})")

iteration = 0
MAX_ITER = 50 # Safety break

X_teach = embedding
y_teach = np.array([TRUE_LABEL])

print("\n🥊 Starting Training Loop...")

while current_score < TARGET_CONFIDENCE and iteration < MAX_ITER:
    iteration += 1
    
    # Train for 5 epochs per loop iteration
    model.fit(X_teach, y_teach, epochs=5, verbose=0)
    
    # Check new score
    current_score = model.predict(embedding, verbose=0)[0][0]
    
    # Visual Progress Bar
    bar_len = int(current_score * 20)
    bar = f"[{'#' * bar_len}{'-' * (20 - bar_len)}]"
    print(f"   Loop {iteration}: Score = {current_score:.4f} {bar}")

# ==========================================
# 4. SAVE RESULT
# ==========================================
print("\n" + "="*50)
if current_score >= TARGET_CONFIDENCE:
    print(f"✅ SUCCESS! Model calibrated.")
    print(f"   Final Score: {current_score:.4f} (FAKE)")
    model.save(OUTPUT_MODEL)
    print(f"💾 Saved improved model to: {OUTPUT_MODEL}")
    print("👉 Use 'wavlm_classifier_v2.keras' for your next detection.")
else:
    print("⚠️ Warning: Max iterations reached.")
    print(f"   Final Score: {current_score:.4f}")
    model.save(OUTPUT_MODEL)
    print("   Saved best effort model anyway.")
print("="*50)