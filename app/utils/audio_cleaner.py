# app/utils/audio_cleaner.py
import os
from pydub import AudioSegment

def clean_audio_file(input_path: str) -> str:
    """
    Alternative Cleaning: Uses simple Bandpass Filtering (High/Low Pass).
    It is 100x faster than AI noise reduction.
    """
    # print(f"[Cleaner] Processing: {input_path}")
    
    try:
        # 1. Load Audio
        audio = AudioSegment.from_file(input_path)
        
        # 2. Format: 16kHz Mono (Required by Whisper)
        audio = audio.set_frame_rate(16000).set_channels(1)

        # 3. FAST CLEANING (Bandpass Filter)
        # Human voice is typically between 300Hz and 3400Hz.
        # We cut out the deep rumbles (<300Hz) and high squeals (>3400Hz).
        audio = audio.high_pass_filter(300)
        audio = audio.low_pass_filter(3400)

        # 4. Save
        output_path = input_path + "_cleaned.wav"
        audio.export(output_path, format="wav")
        
        # print(f"[Cleaner] Saved to: {output_path}")
        return output_path

    except Exception as e:
        print(f"[Cleaner Error] {e}")
        # If cleaning fails, return the original file so the app doesn't crash
        return input_path