#  FraudGuard: Real-Time AI Fraud Detection System

FraudGuard is a live audio analysis tool designed to detect scam calls in real-time. It uses a multi-layered AI pipeline to analyze Speech, Intent, and Emotion to flag fraudulent activity before damage occurs.

##  Features
- **Live Audio Transcription**: Uses Faster-Whisper (Int8) for sub-second speech-to-text.
- **Intent Recognition**: Zero-shot classification (DistilBART) to detect urgency, threats, and data requests.
- **Weighted Fusion Logic**: Calculates a risk score based on Keywords (50%), Intent (30%), and Emotion (20%).
- **Web Dashboard**: Live WebSocket-based UI with real-time alerts.

##  Installation
1. Clone the repo:
   ```bash
   git clone [https://github.com/prathana-192/FraudGuard.git](https://github.com/prathana-192/FraudGuard.git)
