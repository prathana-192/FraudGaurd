# app/models/text_analysis.py
import spacy
from transformers import pipeline
import warnings

warnings.filterwarnings("ignore")

class TextAnalyzer:
    def __init__(self):
        print("[System] Loading Text Analysis Models...")
        try:
            self.nlp = spacy.load("en_core_web_sm")
            print("[Text] NER Model (spaCy) Loaded.")
        except:
            print("[CRITICAL] Could not load spaCy.")
            self.nlp = None

        try:
            self.classifier = pipeline(
                "zero-shot-classification",
                model="valhalla/distilbart-mnli-12-1", 
                device=-1 
            )
            print("[Text] Intent Classifier Loaded.")
        except Exception as e:
            self.classifier = None

    def analyze_text(self, text):
        results = {
            "intent": "neutral",
            "intent_score": 0.0,
            "risk_flags": [],
            "verdict_score": 0
        }
        
        if not text or len(text) < 5:
            return results
        
        text_lower = text.lower()

        # --- A. INTENT CLASSIFICATION ---
        candidate_labels = [
            "urgent_security_threat", 
            "sensitive_data_request", 
            "legitimate_bank_service",
            "branch_visit_request",
            "greeting_or_neutral"
        ]
        
        is_panic = False # New Flag to track panic

        if self.classifier:
            output = self.classifier(text, candidate_labels)
            top_intent = output['labels'][0]
            top_score = output['scores'][0]
            
            results["intent"] = top_intent
            results["intent_score"] = top_score

            if top_score > 0.4:
                if top_intent == "urgent_security_threat":
                    results["risk_flags"].append("Suspicious: Creating Urgency/Panic")
                    results["verdict_score"] += 40
                    is_panic = True # Mark as panic
                elif top_intent == "sensitive_data_request":
                    results["risk_flags"].append("CRITICAL: Asking for Sensitive Info")
                    results["verdict_score"] += 60
                elif top_intent in ["legitimate_bank_service", "branch_visit_request"]:
                    # FIX: Only apply safety bonus if NO PANIC is detected
                    if not is_panic:
                        results["risk_flags"].append("Safe: Standard Bank Procedure")
                        results["verdict_score"] -= 20 

        # --- B. KEYWORD CHECK (Updated for Electricity/Support Scams) ---
        
        # 1. CRITICAL LIST (Instant High Risk)
        # Added: quick support, teamviewer, anydesk
        critical_terms = ["otp", "cvv", "card number", "password", "pin number", 
                         "remote access", "anydesk", "quick support", "teamviewer", "quicksupport"]
        for term in critical_terms:
            if term in text_lower:
                results["risk_flags"].append(f"CRITICAL KEYWORD: {term.upper()}")
                results["verdict_score"] += 50

        # 2. SUSPICIOUS LIST (Medium Risk)
        # Added: disconnect, power supply, police, warrant, arrest
        suspicious_terms = ["blocked", "verify", "kyc", "refund", "hacked", 
                           "disconnect", "power supply", "police", "arrest", "warrant"]
        for term in suspicious_terms:
            if term in text_lower:
                results["risk_flags"].append(f"Suspicious: {term.upper()}")
                results["verdict_score"] += 20

        # 3. SAFE LIST
        safe_terms = ["visit branch", "nearest branch", "submit kyc documents"]
        for term in safe_terms:
            if term in text_lower:
                results["verdict_score"] -= 30

        return results

text_engine = TextAnalyzer()