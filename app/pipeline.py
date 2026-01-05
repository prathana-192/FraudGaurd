# app/pipeline.py
import os
import torch
from pydub import AudioSegment
from app.models.model_loader import ai_engine
from app.models.speaker_recognition import speaker_engine
from app.models.text_analysis import text_engine 
from app.utils.audio_cleaner import clean_audio_file

def calculate_fusion_score(transcript, text_data, emotion_label, emotion_score, speaker_label):
    """
    The 'Multi-model Fusion Unit' from your architecture.
    Calculates a weighted probability of fraud (0-100%).
    
    Formula: (Keywords * 0.5) + (Intent * 0.3) + (Emotion * 0.2)
    """
    
    # --- 1. KEYWORD SCORE (Weight: 50%) ---
    # The "WHAT" - Specific dangerous words
    kw_score = 0
    kw_flags = []
    text_lower = transcript.lower()
    
    # Rules
    # FIX: Added 'x' between 'for' and 'in'
    if any(x in text_lower for x in ["otp", "cvv", "card number", "password", "pin number"]):
        kw_score = 100
        kw_flags.append("Critical Data Request (+50%)")
    elif any(x in text_lower for x in ["blocked", "verify", "kyc", "refund", "hacked"]):
        kw_score = 50
        kw_flags.append("Suspicious Keywords (+25%)")
    elif any(x in text_lower for x in ["visit branch", "nearest branch"]):
        kw_score = -100 # Strong Safety Signal
        kw_flags.append("Safe: Physical Verification (-50%)")

    # --- 2. INTENT SCORE (Weight: 30%) ---
    # The "WHY" - Context from NLP
    int_score = 0
    int_flags = []
    intent = text_data.get("intent", "neutral")
    
    # Rules
    if intent == "sensitive_data_request":
        int_score = 100
        int_flags.append("Intent: Asking for Secrets (+30%)")
    elif intent == "urgent_security_threat":
        int_score = 80
        int_flags.append("Intent: Creating Panic (+24%)")
    elif intent == "legitimate_bank_service":
        int_score = -50
        int_flags.append("Intent: Service Offer (-15%)")

    # --- 3. EMOTION SCORE (Weight: 20%) ---
    # The "HOW" - Tone of voice
    emo_score = 0
    emo_flags = []
    
    # Rules
    if emotion_label in ['ang', 'fear'] and emotion_score > 0.6:
        emo_score = 100
        emo_flags.append(f"High Stress/Aggression (+20%)")
    
    # --- 4. FUSION CALCULATION ---
    # Formula: sum(Score * Weight)
    final_score = (kw_score * 0.5) + (int_score * 0.3) + (emo_score * 0.2)
    
    # Combine Flags
    all_flags = kw_flags + int_flags + emo_flags

    # --- 5. SPEAKER FILTER (The Owner Guard) ---
    # If Person 1 (Owner) is speaking, they cannot be a fraudster.
    # if "Person 1" in speaker_label:
    #    final_score = 0
    #     all_flags = [] # Clear flags, owner is safe
        
    return max(0, min(100, int(final_score))), all_flags

def process_segment(file_path: str, reference_vector=None):
    response = {}
    
    # --- 1. SILENCE GATE ---
    try:
        audio = AudioSegment.from_file(file_path)
        if audio.dBFS < -60: 
            return {
                "transcript": "", 
                "speaker_label": "Silence", 
                "fraud_score": 0,
                "flags": [], 
                "verdict": "SAFE", 
                "emotions": [],
                "new_reference_vector": reference_vector
            }
    except:
        pass

    # --- 2. CLEANING ---
    try:
        clean_path = clean_audio_file(file_path)
    except:
        clean_path = file_path

    # --- 3. LOAD MODELS ---
    ai_engine.load_whisper()
    # ai_engine.load_emotion() # Disabled to save RAM

    # --- 4. SPEAKER ID ---
    current_vector = speaker_engine.get_voice_vector(clean_path)
    speaker_label = "Detecting..."
    
    if current_vector is not None:
        if reference_vector is None:
            speaker_label = "Person 1"
            response["new_reference_vector"] = current_vector
        else:
            score = speaker_engine.compare_voices(reference_vector, current_vector)
            if score > 0.50: 
                speaker_label = "Person 1"
                response["new_reference_vector"] = reference_vector 
            else:
                speaker_label = "Person 2"
                response["new_reference_vector"] = reference_vector 

    response["speaker_label"] = speaker_label

    # --- 5. TRANSCRIPTION ---
    full_text = ""
    if ai_engine.whisper:
        try:
            segments, info = ai_engine.whisper.transcribe(
                clean_path, 
                beam_size=1, 
                task="translate" 
            )
            for segment in segments:
                full_text += segment.text + " "
        except:
            pass
            
    response["transcript"] = full_text.strip()

    # --- 6. TEXT ANALYSIS (Get Raw Data) ---
    text_data = text_engine.analyze_text(response["transcript"])
    
    # --- 7. EMOTION ANALYSIS (Get Raw Data) ---
    emo_label = "neutral"
    emo_score = 0.0
    response["emotions"] = []
    
    if ai_engine.emotion:
        try:
            emotions = ai_engine.emotion(clean_path, top_k=1)
            if emotions:
                emo_label = emotions[0]['label']
                emo_score = emotions[0]['score']
                response["emotions"] = emotions
        except:
            pass

    # --- 8. FUSION UNIT (Calculate Final Score) ---
    fraud_score, risk_flags = calculate_fusion_score(
        response["transcript"], 
        text_data, 
        emo_label, 
        emo_score, 
        speaker_label
    )
    
    response["fraud_score"] = fraud_score
    response["flags"] = risk_flags
    
    # Verdict Logic
    if fraud_score >= 75: response["verdict"] = "HIGH RISK FRAUD"
    elif fraud_score >= 40: response["verdict"] = "SUSPICIOUS"
    else: response["verdict"] = "SAFE"

    # Cleanup
    try:
        if clean_path != file_path:
            os.remove(clean_path)
    except:
        pass

    return response

# --- Wrapper for File Uploads ---
def run_fraud_analysis(file_path: str, reference_vector=None):
    try:
        audio = AudioSegment.from_file(file_path)
        duration_sec = len(audio) / 1000.0
    except:
        return process_segment(file_path, reference_vector)

    if duration_sec < 15.0:
        return process_segment(file_path, reference_vector)

    # Process Long Files
    print(f"[Pipeline] Processing Long File ({duration_sec}s)...")
    chunk_length_ms = 4000 
    chunks = make_chunks(audio, chunk_length_ms)
    
    final_transcript = ""
    max_risk_score = 0
    all_flags = []
    local_ref = reference_vector 

    for i, chunk in enumerate(chunks):
        chunk_name = f"{file_path}_chunk{i}.wav"
        chunk.export(chunk_name, format="wav")
        result = process_segment(chunk_name, reference_vector=local_ref)
        
        # Lock Person 1
        if "new_reference_vector" in result and local_ref is None:
            local_ref = result["new_reference_vector"]
        
        if result["transcript"]:
            final_transcript += f"{result['transcript']} "
        
        # Accumulate Risk (Take the highest risk segment as the call's risk)
        if result["fraud_score"] > max_risk_score:
            max_risk_score = result["fraud_score"]
        
        if result["flags"]:
            all_flags.extend(result["flags"])

    summary = {
        "transcript": final_transcript,
        "fraud_score": max_risk_score,
        "flags": list(set(all_flags)),
        "speaker_label": "File Analysis", 
        "verdict": "SAFE",
        "emotions": []
    }
    if max_risk_score >= 75: summary["verdict"] = "HIGH RISK FRAUD"
    elif max_risk_score >= 40: summary["verdict"] = "SUSPICIOUS"
    
    try:
        os.remove(file_path)
    except:
        pass
    return summary

def make_chunks(audio_segment, chunk_length):
    return [audio_segment[i:i+chunk_length] for i in range(0, len(audio_segment), chunk_length)]