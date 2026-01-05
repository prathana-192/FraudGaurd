# test_setup.py
import sys
import os

print("--- DIAGNOSTIC START ---")
print(f"Python Version: {sys.version}")

try:
    import torch
    print(f"✅ Torch Imported Successfully. Version: {torch.__version__}")
    print(f"   Location: {torch.__file__}")
except ImportError as e:
    print(f"❌ Torch Import Failed: {e}")
except NameError as e:
    print(f"❌ NameError: {e}")

try:
    from app.models.model_loader import ai_engine
    print("✅ Model Loader Imported.")
    print("   Attempting to load Emotion model...")
    ai_engine.load_emotion()
    if ai_engine.emotion:
        print("✅ Emotion Model Loaded!")
    else:
        print("❌ Emotion Model Load Failed (Check logs above)")
except Exception as e:
    print(f"❌ CRITICAL FAILURE in Model Loader: {e}")

print("--- DIAGNOSTIC END ---")