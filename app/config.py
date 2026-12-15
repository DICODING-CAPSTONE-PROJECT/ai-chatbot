"""
Konfigurasi terpusat untuk layanan Chatbot RAG Kalerose Florist.
Membaca environment variable dari file .env (jika ada).
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset_dipakai"
KB_CLEAN_PATH = DATASET_DIR / "kalerose_kb_clean.jsonl"
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_db"
DEFAULT_INTENT_MODEL_PATH = BASE_DIR / "models" / "intent" / "intent_tfidf_logreg.joblib"
INTENT_MODEL_PATH = (
    os.getenv("INTENT_MODEL_PATH", "").strip()
    or (str(DEFAULT_INTENT_MODEL_PATH) if DEFAULT_INTENT_MODEL_PATH.exists() else "")
)

# Gemini API Configuration (mendukung primary + backup key otomatis saat rate-limit/429)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_API_KEY_BACKUP = os.getenv("GEMINI_API_KEY_BACKUP", "").strip()
_GEMINI_API_KEYS_EXTRA = [
    k.strip()
    for k in os.getenv("GEMINI_API_KEYS", "").split(",")
    if k.strip()
]

# Gabungkan semua API key unik secara berurutan: primary -> backup -> tambahan
GEMINI_API_KEYS = list(
    dict.fromkeys(
        k for k in [GEMINI_API_KEY, GEMINI_API_KEY_BACKUP, *_GEMINI_API_KEYS_EXTRA] if k
    )
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_TIMEOUT_SECONDS = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "").strip() or "12.0")
GEMINI_KEY_COOLDOWN_SECONDS = float(os.getenv("GEMINI_KEY_COOLDOWN_SECONDS", "").strip() or "60.0")

# Groq API Fallback Configuration (OpenAI-compatible endpoint dengan multi-model fallback otomatis)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
_GROQ_MODELS_RAW = (
    os.getenv("GROQ_MODELS", "").strip()
    or os.getenv("GROQ_MODEL", "").strip()
    or "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
)
GROQ_MODELS = list(dict.fromkeys(m.strip() for m in _GROQ_MODELS_RAW.split(",") if m.strip()))
GROQ_TIMEOUT_SECONDS = float(os.getenv("GROQ_TIMEOUT_SECONDS", "").strip() or "12.0")
GROQ_COOLDOWN_SECONDS = float(os.getenv("GROQ_COOLDOWN_SECONDS", "").strip() or "60.0")

# Local / Open-Source LLM Optional Configuration (Ollama / OpenAI-compatible local endpoint)
LOCAL_LLM_ENABLED = os.getenv("LOCAL_LLM_ENABLED", "false").lower() in ("1", "true", "yes")
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1").strip()
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen2.5:3b").strip()
LOCAL_LLM_TIMEOUT_SECONDS = float(os.getenv("LOCAL_LLM_TIMEOUT_SECONDS", "").strip() or "8.0")

# Kalerose Official Contact
KALEROSE_WA_NUMBER = os.getenv("KALEROSE_WA_NUMBER", "6285174140768").strip()
KALEROSE_WA_DISPLAY = "0851-7414-0768"
KALEROSE_IG = "@kaleroseflorist"
KALEROSE_STORE_ADDRESS = "Jalan Nias 126 (Creative Space No. 316)"
