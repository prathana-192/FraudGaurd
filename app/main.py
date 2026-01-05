# app/main.py
import os
import ssl
import asyncio
import uuid
import torch
import io 
import torchaudio
from pydub import AudioSegment 
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

if not hasattr(torchaudio, "list_audio_backends"):
    def _list_audio_backends():
        return ["soundfile"] # Force 'soundfile' backend for Windows
    torchaudio.list_audio_backends = _list_audio_backends

# --- NUCLEAR SSL BYPASS ---
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# --- IMPORTS ---
from app.pipeline import run_fraud_analysis
from app.models.model_loader import ai_engine
from app.models.speaker_recognition import speaker_engine

app = FastAPI(title="FraudGuard Live + Speaker ID")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

os.makedirs("temp", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def root():
    return RedirectResponse(url="/static/index.html")

# --- CORE ANALYSIS FUNCTION (NON-BLOCKING FIX) ---
async def analyze_buffer(audio_buffer, victim_ref, websocket, session_state):
    if len(audio_buffer) == 0:
        return victim_ref

    # Save to file
    temp_filename = f"temp/live_buffer_{uuid.uuid4()}.wav"
    audio_buffer.export(temp_filename, format="wav")
    
    print(f"[Analysis] Processing {len(audio_buffer)}ms chunk...")
    
    try:
        # Run AI Analysis
        result = await asyncio.to_thread(run_fraud_analysis, temp_filename, victim_ref)
        
        # Update Identity Lock
        if "new_reference_vector" in result:
            new_vec = result.pop("new_reference_vector")
            if victim_ref is None:
                victim_ref = new_vec
                print("[System] Identity LOCKED on Person 1")
        
        # --- MEMORY LOGIC: ACCUMULATE RISK ---
        # 1. Update Max Score
        current_score = result.get("fraud_score", 0)
        if current_score > session_state["max_score"]:
            session_state["max_score"] = current_score
        
        # 2. Accumulate Unique Flags
        new_flags = result.get("flags", [])
        for flag in new_flags:
            if flag not in session_state["flags"]:
                session_state["flags"].append(flag)
                
        # 3. Overwrite Result with Accumulated Data
        # This ensures the UI shows the "Worst Case" seen so far
        result["fraud_score"] = session_state["max_score"]
        result["flags"] = session_state["flags"]
        
        # 4. Recalculate Verdict based on Max Score
        if result["fraud_score"] >= 75: result["verdict"] = "HIGH RISK FRAUD"
        elif result["fraud_score"] >= 40: result["verdict"] = "SUSPICIOUS"
        else: result["verdict"] = "SAFE"

        # Send to UI
        await websocket.send_json(result)
        
    except Exception as e:
        print(f"[Analysis Error] {e}")

    # Cleanup
    try:
        os.remove(temp_filename)
    except:
        pass
        
    return victim_ref

@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("[WS] Client Connected. Initializing Memory...")
    
    victim_ref = None 
    audio_buffer = AudioSegment.empty()
    
    # --- SESSION MEMORY ---
    # Stores the highest risk seen in this specific call
    session_state = {
        "max_score": 0,
        "flags": []
    }
    
    # Pre-load models
    ai_engine.load_whisper()
    # ai_engine.load_emotion()

    try:
        while True:
            # 1. Flexible Receive
            message = await websocket.receive()
            
            # CASE A: Audio Data Received
            if "bytes" in message and message["bytes"]:
                data = message["bytes"]
                try:
                    new_chunk = AudioSegment.from_file(io.BytesIO(data))
                    audio_buffer += new_chunk
                except Exception as e:
                    print(f"[Buffer Error] {e}")
                    continue

                # Trigger Analysis if buffer > 3 seconds
                if len(audio_buffer) >= 3000:
                    # Pass session_state to the analysis function
                    victim_ref = await analyze_buffer(audio_buffer, victim_ref, websocket, session_state)
                    # Keep last 1s for overlap
                    audio_buffer = audio_buffer[-1000:]
            
            # CASE B: "STOP" Command Received
            elif "text" in message and message["text"] == "STOP":
                print("[WS] Stop Signal Received. Flushing remaining audio...")
                if len(audio_buffer) > 0:
                    await analyze_buffer(audio_buffer, victim_ref, websocket, session_state)
                break 

    except WebSocketDisconnect:
        print("[WS] Client Disconnected")
    except Exception as e:
        print(f"[WS] Error: {e}")
        try:
            await websocket.close()
        except:
            pass

@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("[WS] Client Connected. Initializing Memory...")
    
    victim_ref = None 
    audio_buffer = AudioSegment.empty()
    
    # Pre-load models
    ai_engine.load_whisper()
    # ai_engine.load_emotion()

    try:
        while True:
            # 1. Flexible Receive
            message = await websocket.receive()
            
            # CASE A: Audio Data Received
            if "bytes" in message and message["bytes"]:
                data = message["bytes"]
                try:
                    new_chunk = AudioSegment.from_file(io.BytesIO(data))
                    audio_buffer += new_chunk
                except Exception as e:
                    print(f"[Buffer Error] {e}")
                    continue

                # Trigger Analysis if buffer > 3 seconds
                if len(audio_buffer) >= 3000:
                    victim_ref = await analyze_buffer(audio_buffer, victim_ref, websocket)
                    # Keep last 1s for overlap
                    audio_buffer = audio_buffer[-1000:]
            
            # CASE B: "STOP" Command Received
            elif "text" in message and message["text"] == "STOP":
                print("[WS] Stop Signal Received. Flushing remaining audio...")
                if len(audio_buffer) > 0:
                    await analyze_buffer(audio_buffer, victim_ref, websocket)
                break 

    except WebSocketDisconnect:
        print("[WS] Client Disconnected")
    except Exception as e:
        print(f"[WS] Error: {e}")
        try:
            await websocket.close()
        except:
            pass

@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    filename = f"{uuid.uuid4()}_{file.filename}"
    file_path = os.path.join("temp", filename)
    with open(file_path, "wb") as buffer:
        import shutil
        shutil.copyfileobj(file.file, buffer)
    
    result = run_fraud_analysis(file_path)
    if "new_reference_vector" in result:
        del result["new_reference_vector"]
    return result