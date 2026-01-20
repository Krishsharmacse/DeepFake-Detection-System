🛡️ Vishb Raksha Sutra – Multimodal Deepfake Detection System
🔍 Detecting the Deceptive | Securing Digital Trust

Vishb Raksha Sutra is a multimodal deepfake detection system designed to identify and neutralize synthetic media across video and audio domains.
The system leverages state-of-the-art deep learning models, combining computer vision, speech modeling, and temporal sequence learning to detect both static and dynamic deepfakes with high robustness.

This project aligns with the theme “Detect the Deceptive”, focusing on safeguarding digital citizens from AI-generated misinformation, identity fraud, and manipulated media.

🚀 Key Features

✅ Multimodal Deepfake Detection (Video + Audio)

✅ Static & Dynamic Content Analysis

✅ Face-based & Motion-based Video Detection

✅ Speech & Temporal Audio Forgery Detection

✅ Production-ready Backend (FastAPI)

✅ Agentic Monitoring & Report Generation

✅ CyberPeace & Digital Safety Oriented Design

🧠 System Architecture Overview

The system uses four specialized deep learning pipelines:

🎥 Video Deepfake Detection
1️⃣ Static Video Deepfake Detection

Face Detection: MTCNN

Feature Extraction: EfficientNet-B0

Temporal Modeling: BiLSTM

Purpose: Detect frame-level facial artifacts and inconsistencies

2️⃣ Dynamic Video Deepfake Detection

Face Tracking: YOLOv8

Feature Extraction: EfficientNet-B0

Temporal Modeling: BiLSTM

Purpose: Detect motion, lip-sync mismatch, and temporal anomalies

🔊 Audio Deepfake Detection
3️⃣ Static Audio Deepfake Detection

Model: WavLM

Purpose: Detect AI-generated voice artifacts and spectral inconsistencies

4️⃣ Dynamic Audio Deepfake Detection

Feature Extractor: MobileNet

Sequence Model: LSTM

Purpose: Capture temporal voice modulation and speech dynamics

🏗️ Technology Stack

Languages: Python

Frameworks: PyTorch, TensorFlow, Keras

Backend: FastAPI

Vision Models: EfficientNet-B0, YOLOv8, MTCNN

Audio Models: WavLM, MobileNet, LSTM

Deployment Ready: ONNX, Edge-compatible inference

Agentic Components: Automated analysis & monitoring

📂 Project Structure
Vishb-Raksha-Sutra/
│
├── backend/               # FastAPI backend & agents
│   ├── app.py
│   ├── agent.py
│   ├── agentic_monitor.py
│   ├── models.py
│   └── tools.py
│
├── Frontend/              # UI components
├── models/                # Inference models (excluded from Git)
├── edgu_model/            # Edge-optimized models
├── video_ffpp/            # Video dataset structure
├── Test MODEL MTCNN/      # Face detection experiments
│
├── *.pt / *.keras         # Trained models (locally stored)
├── requirements.txt
├── LICENSE
└── README.md


⚠️ Note: Large trained models and datasets are intentionally excluded from version control.

🧪 Proof of Concept (PoC)

✔ Successfully detects real vs fake media across:

Images

Videos

Audio clips

✔ Tested on Celeb-DF, FF++-style data, and custom samples

✔ Generates structured detection reports (CSV / JSON)

✔ Ready for real-time and batch analysis

🔐 Security & Ethics

No biometric data is stored permanently

No personal data is logged

Designed strictly for defensive, ethical, and research purposes

Helps prevent:

Identity fraud

Voice scams

Political misinformation

Social engineering attacks

📜 License
🔒 Proprietary License – All Rights Reserved
Copyright (c) 2026 Krish Sharma

All rights reserved.

This software and associated models are proprietary.
Unauthorized copying, modification, distribution, or commercial use
of this software or any part of it is strictly prohibited without
explicit written permission from the author.


📌 This project is NOT open-source.

🎓 Academic & Research Disclaimer

This project is developed as an independent academic and research initiative.
It is not affiliated with or endorsed by any institution, including IITs or government bodies.

👤 Author

Krish Sharma
Engineer | AI & Cybersecurity Researcher
🔗 GitHub: https://github.com/Krishsharmacse

🔗 LinkedIn: https://www.linkedin.com/in/krish-sharma-212325282

🏁 Conclusion

Vishb Raksha Sutra represents a defensive AI system aimed at restoring trust in the digital ecosystem.
By combining multimodal learning, temporal modeling, and agentic AI, the project contributes toward a safer and more resilient digital future.
