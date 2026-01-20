import torch
import torch.nn as nn
import torch.onnx
import os
from torchvision.models import mobilenet_v3_large, efficientnet_b0

# =========================
# CONFIGURATION
# =========================
AUDIO_MODEL_PATH = r"C:\Users\ASUS\Desktop\Project\best_audio_mbv3.pt"
VIDEO_MODEL_PATH = r"C:\Users\ASUS\Desktop\Project\best_celebdf_model.pt"
OUTPUT_DIR = "edgu_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cpu")

# =========================
# ARCHITECTURES
# =========================

class MobileNetV3LSTM_Edge(nn.Module):
    def __init__(self):
        super().__init__()
        self.mobilenet = mobilenet_v3_large(weights=None)
        self.mobilenet.features[0][0] = nn.Conv2d(1, 16, 3, 2, 1, bias=False)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 8)) 
        self.lstm = nn.LSTM(960, 128, 2, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(256, 2)

    def forward(self, x):
        x = self.mobilenet.features(x)
        x = self.avg_pool(x) 
        x = x.squeeze(2).transpose(1, 2)
        x, _ = self.lstm(x)
        return self.classifier(x[:, -1, :])

class VideoCNN_BiLSTM_Edge(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = efficientnet_b0(weights=None)
        self.cnn = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.lstm = nn.LSTM(1280, 256, 2, bidirectional=True, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 2)
        )

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.shape
        x = x.view(batch_size * seq_len, c, h, w)
        feats = self.cnn(x)
        feats = self.pool(feats).view(batch_size, seq_len, 1280)
        x, _ = self.lstm(feats)
        return self.classifier(x[:, -1, :])

# =========================
# THE "GOLDEN FIX" EXPORTER
# =========================

def export_golden(model, checkpoint_path, output_name, dummy_input):
    if not os.path.exists(checkpoint_path):
        print(f"❌ File missing: {checkpoint_path}")
        return

    print(f"📦 Loading weights for {output_name}...")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
        
        model.load_state_dict(state_dict, strict=False)
        model.eval()

        output_file = os.path.join(OUTPUT_DIR, f"{output_name}.onnx")
        
        print(f"🚀 Exporting {output_name} (Legacy Engine + Opset 18)...")
        
        # 3. The Winning Combination
        torch.onnx.export(
            model, 
            dummy_input, 
            output_file,
            export_params=True,
            opset_version=18,     # Prevents the "Version Converter" Crash
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
            dynamo=False          # Prevents the "Tiny File" (Empty Weights) issue
        )
        
        size_mb = os.path.getsize(output_file) / (1024 * 1024)
        if size_mb < 1.0:
            print(f"⚠️ FAILED: File is still tiny ({size_mb:.2f} MB).")
        else:
            print(f"✅ SUCCESS: {output_file} saved ({size_mb:.2f} MB)")

    except TypeError:
        # Fallback for versions where 'dynamo' arg might be named differently (rare)
        print("⚠️ 'dynamo' arg rejected. Trying direct legacy call...")
        try:
            torch.onnx.utils.export(
                model, dummy_input, output_file, export_params=True,
                opset_version=18, do_constant_folding=True,
                input_names=['input'], output_names=['output'],
                dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
            )
            size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"✅ SUCCESS (Fallback): {output_file} saved ({size_mb:.2f} MB)")
        except Exception as e:
            print(f"❌ FALLBACK FAILED: {e}")

    except Exception as e:
        print(f"❌ EXCEPTION: {e}")

if __name__ == "__main__":
    # Export Audio
    export_golden(MobileNetV3LSTM_Edge(), AUDIO_MODEL_PATH, "audio_agent", torch.randn(1, 1, 128, 251))
    
    # Export Video
    export_golden(VideoCNN_BiLSTM_Edge(), VIDEO_MODEL_PATH, "video_agent", torch.randn(1, 16, 3, 224, 224))