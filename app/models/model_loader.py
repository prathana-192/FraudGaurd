# app/models/model_loader.py
import os
import torch
from faster_whisper import WhisperModel
from transformers import pipeline

# CONFIGURATION
torch.set_num_threads(4)
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

class AIModels:
    def __init__(self):
        self.whisper = None
        self.emotion = None

    def load_whisper(self):
        if self.whisper is None:
            # 1. Get the Absolute Path to your project folder
            base_dir = os.getcwd() 
            # 2. Build the full path: F:\FraudGaurd\app\models_cache\whisper
            model_path = os.path.join(base_dir, "app", "models_cache", "whisper")

            print(f"[Model] Loading Faster-Whisper from: {model_path}")

            if not os.path.exists(model_path):
                print(f"[CRITICAL ERROR] Folder not found: {model_path}")
                print("Did you create the folder 'app/models_cache/whisper' and put the files inside?")
                return

            try:
                self.whisper = WhisperModel(
                    model_path, 
                    device=DEVICE, 
                    compute_type=COMPUTE_TYPE,
                    local_files_only=True 
                )
                print("[Model] Whisper Loaded successfully.")
            except Exception as e:
                print(f"[CRITICAL ERROR] Failed to load Whisper: {e}")
                self.whisper = None

    def load_emotion(self):
        if self.emotion is None:
            base_dir = os.getcwd()
            model_path = os.path.join(base_dir, "app", "models_cache", "emotion")
            
            print(f"[Model] Loading Emotion from: {model_path}")
            
            if not os.path.exists(model_path):
                print(f"[CRITICAL ERROR] Folder not found: {model_path}")
                return

            try:
                self.emotion = pipeline(
                    "audio-classification", 
                    model=model_path, 
                    device=-1 # Force CPU
                )
                print("[Model] Emotion Model Loaded successfully.")
            except Exception as e:
                print(f"[Error] Failed to load Emotion Model: {e}")
                self.emotion = None

ai_engine = AIModels()