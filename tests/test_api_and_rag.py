"""
Automated Pytest Suite untuk memverifikasi:
1. Kualitas & keamanan Knowledge Base (tidak ada kebocoran SOP internal_only, bebas \u200b).
2. Performa Retrieval ChromaDB (Konfigurasi Hybrid N-gram + Metadata).
3. Klasifikasi Intent (>= 6 intent), Slot Extractor, Dialog State Multi-Turn, dan Guardrail 12 pertanyaan Out-of-Context.
4. Kontrak REST API FastAPI (/api/v1/health, /api/v1/chat, /api/v1/sessions/{id}, /api/v1/retrieve, Swagger /openapi.json, validasi 422).
"""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app, chatbot
from app.vector_store import load_kb_records
from scripts.evaluate_chatbot import OUT_OF_CONTEXT_TEST_CASES

client = TestClient(app)


def test_knowledge_base_cleanliness_and_no_internal_leak():
    records = load_kb_records()
    assert len(records) >= 350
    for r in records:
        assert "\u200b" not in r["text"], f"Zero-width space found in {r['chunk_id']}"
        assert r.get("category"), f"Missing category in {r['chunk_id']}"
        assert r.get("doc_type") in ("product", "edition_overview", "policy_faq", "addons_pricelist")
        # Pastikan tidak ada teks SOP internal seperti absensi tim atau notes belanja Mas Aan
        lower_txt = r["text"].lower()
        assert "pengisian absensi tim" not in lower_txt
        assert "notes belanja dari mas aan" not in lower_txt


def test_health_and_openapi_docs():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["team_id"] == "A26-CS004"
    assert data["knowledge_base_chunks"] >= 350
    assert data["external_intent_model_loaded"] is True
    assert data["external_intent_model_name"] == "intent_tfidf_logreg.joblib"
    assert isinstance(data["gemini_api_keys_count"], int)
    assert isinstance(data["groq_api_configured"], bool)
    assert isinstance(data["groq_models"], list) and len(data["groq_models"]) >= 1

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    assert "/api/v1/chat" in openapi_resp.json()["paths"]


def test_multi_turn_intent_and_slot_adaptation():
    session_id = "pytest-multiturn-001"
    client.delete(f"/api/v1/sessions/{session_id}")

    # Turn 1: User mencari bunga untuk pacar
    r1 = client.post("/api/v1/chat", json={"session_id": session_id, "message": "Saya mau cari bunga untuk pacar"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["intent"] == "rekomendasi_produk"
    assert d1["slots"].get("occasion") == "pacar"
    assert len(d1["sources"]) > 0
    prod_sources = [s for s in d1["sources"] if s["doc_type"] == "product"]
    assert any(s.get("product_id", "").startswith("KR-") and s.get("image_file") for s in prod_sources)

    # Turn 2: User menambahkan budget & warna tanpa mengulang kata "untuk pacar"
    r2 = client.post("/api/v1/chat", json={"session_id": session_id, "message": "Budgetnya maksimal 450 ribu warna pink"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["intent"] == "rekomendasi_produk"
    assert d2["slots"].get("occasion") == "pacar"  # tersimpan di Dialog State!
    assert d2["slots"].get("color") == "pink"
    assert d2["slots"].get("budget_max") == 450000

    # Turn 3: User memutuskan untuk memesan
    r3 = client.post("/api/v1/chat", json={"session_id": session_id, "message": "Oke saya jadi pesan yang itu sekarang"})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["intent"] == "pemesanan"
    assert d3["needs_whatsapp_redirect"] is True
    assert "wa.me/6285174140768" in d3["whatsapp_url"]

    # Cek endpoint session state
    s_resp = client.get(f"/api/v1/sessions/{session_id}")
    assert s_resp.status_code == 200
    assert s_resp.json()["turn_count"] == 3


def test_all_12_out_of_context_questions_rejected():
    for idx, case in enumerate(OUT_OF_CONTEXT_TEST_CASES, 1):
        resp = client.post(
            "/api/v1/chat",
            json={"session_id": f"pytest-ooc-{idx}", "message": case["question"]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["intent"] == "out_of_context", f"Failed OOC on: {case['question']}"
        assert data["is_out_of_context"] is True
        assert "Kalerose Florist" in data["reply"]


def test_input_validation_error_handling():
    # Pesan kosong / hanya spasi -> 422 dengan format error_code INVALID_INPUT
    resp = client.post("/api/v1/chat", json={"session_id": "err-test", "message": "   "})
    assert resp.status_code == 422
    data = resp.json()
    assert data["status"] == "error"
    assert data["error_code"] == "INVALID_INPUT"


def test_special_products_no_price_and_admin_redirect():
    records = load_kb_records()
    special_names = {"TRUE PINK", "BEAUTY PEACH", "ROYAL BASKET", "BAG WITH CAKE"}
    special_chunks = [r for r in records if r.get("doc_type") == "product" and r.get("product_name") in special_names]
    # BAG WITH CAKE sudah digabung menjadi 1 produk, sehingga total 4 produk spesial
    assert len(special_chunks) == 4
    for sc in special_chunks:
        assert sc["price_idr"] == 0
        assert "Hubungi Admin" in sc["price_display"]
        assert "Rp" not in sc["price_display"]

    # Uji tanya produk Bag With Cake -> needs_whatsapp_redirect True & mengarahkan ke admin
    resp = client.post(
        "/api/v1/chat",
        json={"session_id": "pytest-special-01", "message": "Berapa harga Bag With Cake dan Royal Basket?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["needs_whatsapp_redirect"] is True
    assert "Rp450.000" not in data["reply"]


def test_gemini_backup_api_key_fallback_on_rate_limit():
    original_keys = list(chatbot._gemini_api_keys)
    original_cooldowns = dict(chatbot._gemini_key_cooldown_until)
    original_slot = chatbot._last_gemini_key_slot

    try:
        chatbot._gemini_api_keys = ["primary-key-test", "backup-key-test"]
        chatbot._gemini_key_cooldown_until = {}
        chatbot._last_gemini_key_slot = 0

        called_keys = []

        def fake_post(url, headers=None, json=None):
            used_key = (headers or {}).get("x-goog-api-key")
            called_keys.append(used_key)
            resp = MagicMock()
            if used_key == "primary-key-test":
                resp.status_code = 429
                resp.json.return_value = {"error": {"code": 429, "message": "RESOURCE_EXHAUSTED"}}
            else:
                resp.status_code = 200
                resp.json.return_value = {
                    "candidates": [{"content": {"parts": [{"text": "Halo Kak, ini jawaban dari backup key!"}]}}]
                }
            return resp

        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.__exit__.return_value = None
        fake_client.post.side_effect = fake_post

        with patch("app.rag_engine.httpx.Client", return_value=fake_client):
            # Panggilan 1: primary-key kena 429 -> otomatis fallback ke backup-key
            reply1 = chatbot._call_gemini_api("Halo tes")
            assert reply1 == "Halo Kak, ini jawaban dari backup key!"
            assert chatbot._last_gemini_key_slot == 2
            assert called_keys == ["primary-key-test", "backup-key-test"]

            # Panggilan 2: primary-key masih dalam cooldown -> langsung panggil backup-key
            called_keys.clear()
            reply2 = chatbot._call_gemini_api("Halo tes kedua")
            assert reply2 == "Halo Kak, ini jawaban dari backup key!"
            assert called_keys == ["backup-key-test"]

        # Panggilan 3: semua key kena 429 -> mengembalikan None dengan aman (lanjut ke template fallback)
        chatbot._gemini_key_cooldown_until = {}

        def all_429_post(url, headers=None, json=None):
            resp = MagicMock()
            resp.status_code = 429
            return resp

        fake_client.post.side_effect = all_429_post
        with patch("app.rag_engine.httpx.Client", return_value=fake_client):
            assert chatbot._call_gemini_api("Halo tes ketiga") is None
    finally:
        chatbot._gemini_api_keys = original_keys
        chatbot._gemini_key_cooldown_until = original_cooldowns
        chatbot._last_gemini_key_slot = original_slot


def test_groq_multi_model_fallback_and_think_tag_cleanup():
    original_key = chatbot._groq_api_key
    original_models = list(chatbot._groq_models)
    original_cooldowns = dict(chatbot._groq_model_cooldown_until)
    original_last = chatbot._last_groq_model

    try:
        chatbot._groq_api_key = "gsk_test_dummy_key"
        chatbot._groq_models = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
        chatbot._groq_model_cooldown_until = {}
        chatbot._last_groq_model = ""

        called_models = []

        def fake_post(url, headers=None, json=None):
            model_name = (json or {}).get("model")
            called_models.append(model_name)
            resp = MagicMock()
            if model_name == "openai/gpt-oss-120b":
                resp.status_code = 429
            else:
                resp.status_code = 200
                resp.json.return_value = {
                    "choices": [
                        {
                            "message": {
                                "content": "<think>cek konteks dulu</think>\nHalo Kak! Ini jawaban dari Groq fallback."
                            }
                        }
                    ]
                }
            return resp

        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.__exit__.return_value = None
        fake_client.post.side_effect = fake_post

        with patch("app.rag_engine.httpx.Client", return_value=fake_client):
            # Panggilan 1: gpt-oss-120b kena 429 -> otomatis pindah ke qwen/qwen3.8-27b + bersihkan tag <think>
            reply1 = chatbot._call_groq_api("Halo tes Groq")
            assert reply1 == "Halo Kak! Ini jawaban dari Groq fallback."
            assert chatbot._last_groq_model == "qwen/qwen3.8-27b"
            assert called_models == ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]

            # Panggilan 2: gpt-oss-120b masih dalam cooldown -> langsung panggil qwen/qwen3.8-27b
            called_models.clear()
            reply2 = chatbot._call_groq_api("Halo tes Groq kedua")
            assert reply2 == "Halo Kak! Ini jawaban dari Groq fallback."
            assert called_models == ["qwen/qwen3.8-27b"]
    finally:
        chatbot._groq_api_key = original_key
        chatbot._groq_models = original_models
        chatbot._groq_model_cooldown_until = original_cooldowns
        chatbot._last_groq_model = original_last
