"""
Fase 4: FastAPI REST API Service — Chatbot RAG Kalerose Florist (A26-CS004).
Menyediakan kontrak API standar (/api/v1/...) dengan validasi Pydantic,
dokumentasi interaktif Swagger/OpenAPI (/docs), dan error handling jelas untuk integrasi Backend Full-Stack.
"""

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.config import (
    GEMINI_API_KEYS,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODELS,
    KALEROSE_WA_DISPLAY,
    LOCAL_LLM_ENABLED,
)
from app.rag_engine import KaleroseRAGChatbot
from app.recommender import recommend_products

app = FastAPI(
    title="Kalerose Florist RAG Chatbot API",
    description=(
        "REST API Layanan Chatbot AI berbasis Retrieval-Augmented Generation (RAG) "
        "dengan Klasifikasi Intent, Slot Extractor, Dialog State Multi-Turn, dan Guardrail "
        "untuk UMKM Kalerose Florist (Tim Capstone Asah 2026 - A26-CS004)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton instance Chatbot RAG
chatbot = KaleroseRAGChatbot()


# ==========================================
# Pydantic Schemas (Kontrak API Full-Stack)
# ==========================================
class ChatRequest(BaseModel):
    session_id: str = Field(
        default="default-session",
        min_length=1,
        max_length=128,
        description="ID unik sesi percakapan pelanggan (untuk menjaga Dialog State multi-turn).",
        examples=["user-session-001"],
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Pesan teks dari pelanggan.",
        examples=["Saya mau cari bunga untuk pacar"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Jumlah dokumen Knowledge Base teratas yang diambil dari ChromaDB.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Pesan pelanggan tidak boleh kosong atau hanya berisi spasi.")
        return cleaned


class SourceItem(BaseModel):
    chunk_id: str
    product_id: str = ""
    product_name: str
    category: str
    sub_category: str
    price_display: str
    image_file: str = ""
    rag_status: str = ""
    doc_type: str
    source_document: str
    similarity_score: float


class ChatResponse(BaseModel):
    status: str = "success"
    session_id: str
    reply: str
    intent: str
    intent_confidence: float
    is_out_of_context: bool
    guardrail_reason: Optional[str] = None
    slots: Dict[str, Any]
    missing_slots: List[str]
    contextual_query: str
    sources: List[SourceItem]
    needs_whatsapp_redirect: bool
    whatsapp_url: str
    generation_engine: str
    turn_count: int


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, examples=["buket bunga matahari untuk wisuda di bawah 350 ribu"])
    top_k: int = Field(default=5, ge=1, le=15)
    intent: Optional[str] = Field(default=None, examples=["rekomendasi_produk"])
    slots: Optional[Dict[str, Any]] = Field(default=None, examples=[{"occasion": "wisuda", "budget_max": 350000}])

class RecommendRequest(BaseModel):
    budget_max: int = Field(..., gt=0, le=100_000_000, description="Anggaran maksimal dalam rupiah.", examples=[300000])
    occasion: Optional[str] = Field(default=None, max_length=50, examples=["wisuda"])
    color: Optional[str] = Field(default=None, max_length=30, description="Kode warna: red, pink, white, yellow, purple, blue, peach, green, colorful.", examples=["pink"])
    category: Optional[str] = Field(default=None, max_length=50, examples=["fresh flower"])
    limit: int = Field(default=5, ge=1, le=10)

# ==========================================
# Custom Error Handlers
# ==========================================
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "error_code": "INVALID_INPUT",
            "message": "Input yang dikirimkan tidak valid. Lihat 'details' untuk isian yang perlu diperbaiki.",
            "details": jsonable_encoder(exc.errors()),
        },
    )


# ==========================================
# API Endpoints (/api/v1/...)
# ==========================================
@app.get("/api/v1/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """Mengecek status kesehatan layanan AI, ChromaDB, dan konfigurasi LLM."""
    return {
        "status": "ok",
        "service": "Kalerose Florist RAG Chatbot API",
        "team_id": "A26-CS004",
        "knowledge_base_chunks": len(chatbot.vector_store.records),
        "vector_store_mode": chatbot.vector_store.mode,
        "chromadb_active": chatbot.vector_store.chroma_collection is not None,
        "gemini_api_configured": bool(GEMINI_API_KEYS),
        "gemini_api_keys_count": len(GEMINI_API_KEYS),
        "gemini_model": GEMINI_MODEL,
        "groq_api_configured": bool(GROQ_API_KEY),
        "groq_models": GROQ_MODELS,
        "local_llm_enabled": LOCAL_LLM_ENABLED,
        "external_intent_model_loaded": chatbot.intent_classifier.external_model is not None,
        "external_intent_model_name": chatbot.intent_classifier.external_model_name,
        "whatsapp_contact": KALEROSE_WA_DISPLAY,
    }


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["Chatbot RAG"])
def chat_endpoint(payload: ChatRequest) -> Dict[str, Any]:
    """
    Endpoint utama Chatbot RAG Kalerose Florist.
    Memproses pesan pelanggan melalui Intent Classifier, Guardrail, Slot Extractor,
    Dialog State Manager, ChromaDB Retrieval, dan Template Prompt per Intent.
    """
    try:
        result = chatbot.chat(
            session_id=payload.session_id,
            message=payload.message,
            top_k=payload.top_k,
        )
        result["status"] = "success"
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "error",
                "error_code": "AI_SERVICE_ERROR",
                "message": (
                    f"Mohon maaf Kak, layanan asisten AI sedang mengalami gangguan sementara. "
                    f"Silakan hubungi admin Kalerose Florist melalui WhatsApp di {KALEROSE_WA_DISPLAY}."
                ),
                "internal_error": str(exc),
            },
        )


@app.get("/api/v1/sessions/{session_id}", tags=["Dialog State"])
def get_session_state(session_id: str) -> Dict[str, Any]:
    """Mengambil state percakapan (slots, riwayat, intent terakhir) untuk session_id tertentu."""
    state = chatbot.dialog_manager.get_session(session_id)
    return {
        "status": "success",
        "session_id": state.session_id,
        "turn_count": state.turn_count,
        "last_intent": state.last_intent,
        "slots": state.slots,
        "last_recommended_products": state.last_recommended_products,
        "history": state.history,
    }


@app.delete("/api/v1/sessions/{session_id}", tags=["Dialog State"])
def reset_session_state(session_id: str) -> Dict[str, Any]:
    """Mereset state percakapan untuk session_id tertentu."""
    chatbot.dialog_manager.reset_session(session_id)
    return {
        "status": "success",
        "message": f"Dialog state untuk sesi '{session_id}' berhasil direset.",
        "session_id": session_id,
    }


@app.post("/api/v1/retrieve", tags=["Retrieval Debug"])
def retrieve_documents(payload: RetrieveRequest) -> Dict[str, Any]:
    """Endpoint utilitas untuk menguji pengambilan dokumen (retrieval) langsung dari ChromaDB."""
    docs = chatbot.vector_store.search(
        query=payload.query,
        top_k=payload.top_k,
        intent=payload.intent,
        slots=payload.slots,
    )
    return {
        "status": "success",
        "query": payload.query,
        "count": len(docs),
        "results": docs,
    }

@app.post("/api/v1/recommend", tags=["Rekomendasi Produk"])
def recommend_endpoint(payload: RecommendRequest) -> Dict[str, Any]:
    if not chatbot.vector_store.records:
        chatbot.vector_store.load_or_build()
    result = recommend_products(
        chatbot.vector_store.records,
        budget_max=payload.budget_max,
        occasion=payload.occasion,
        color=payload.color,
        category=payload.category,
        limit=payload.limit,
    )
    return {"status": "success", **result}
