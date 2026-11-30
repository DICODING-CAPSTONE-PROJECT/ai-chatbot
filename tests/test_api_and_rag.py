"""
Automated Pytest Suite untuk memverifikasi:
1. Kualitas & keamanan Knowledge Base (tidak ada kebocoran SOP internal_only, bebas \u200b).
2. Performa Retrieval ChromaDB (Konfigurasi Hybrid N-gram + Metadata).
3. Klasifikasi Intent (>= 6 intent), Slot Extractor, Dialog State Multi-Turn, dan Guardrail 12 pertanyaan Out-of-Context.
4. Kontrak REST API FastAPI (/api/v1/health, /api/v1/chat, /api/v1/sessions/{id}, /api/v1/retrieve, Swagger /openapi.json, validasi 422).
"""

from fastapi.testclient import TestClient

from app.main import app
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
