# app/models/speaker_recognition.py
import torch
import numpy as np
from speechbrain.inference.speaker import EncoderClassifier
from pydub import AudioSegment # Using pydub instead of torchaudio
import os

class SpeakerRecognizer:
    def __init__(self):
        base_dir = os.getcwd()
        local_path = os.path.join(base_dir, "app", "models_cache", "speaker_id")
        
        print(f"[System] Loading Speaker Model from: {local_path}")

        if not os.path.exists(local_path):
            print(f"[CRITICAL ERROR] Folder not found: {local_path}")
            self.classifier = None
            return

        try:
            # FIX: Force CPU to avoid memory spikes
            self.classifier = EncoderClassifier.from_hparams(
                source=local_path, 
                savedir=local_path,
                run_opts={"device": "cpu"}
            )
            print("[System] Speaker Model Loaded.")
        except Exception as e:
            print(f"[CRITICAL ERROR] Failed to load Speaker Model: {e}")
            self.classifier = None

    def get_voice_vector(self, audio_path):
        if not self.classifier:
            return None
        try:
            # --- ALTERNATIVE: LOAD WITH PYDUB ---
            # This bypasses the 'TorchCodec' error completely
            audio = AudioSegment.from_file(audio_path)
            audio = audio.set_frame_rate(16000).set_channels(1)
            
            # Convert to numpy array
            samples = np.array(audio.get_array_of_samples())
            
            # Normalize to float32 (-1.0 to 1.0)
            if audio.sample_width == 2:
                samples = samples.astype(np.float32) / 32768.0
            elif audio.sample_width == 4:
                samples = samples.astype(np.float32) / 2147483648.0
            
            # Convert to Torch Tensor
            signal = torch.from_numpy(samples).unsqueeze(0)
            
            # Encode
            embeddings = self.classifier.encode_batch(signal)
            return embeddings[0, 0]
            
        except Exception as e:
            print(f"[Error] Processing voice vector: {e}")
            return None

    def compare_voices(self, vector1, vector2):
        if vector1 is None or vector2 is None:
            return 0.0
        similarity = torch.nn.functional.cosine_similarity(vector1, vector2, dim=0)
        return float(similarity)

speaker_engine = SpeakerRecognizer()