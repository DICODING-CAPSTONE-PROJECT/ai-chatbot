"""
Fase 3: Core RAG Chatbot Engine Kalerose Florist.
Mengintegrasikan:
1. Dialog State Manager (multi-turn context)
2. Intent Classifier Adapter (>= 6 intent + external model support) & Guardrail Out-of-Context
3. Slot Extractor (occasion, budget, category, sub_category, color, freshness, delivery_method, urgency)
4. ChromaDB Hybrid Vector Store Retrieval
5. Template Prompt per Intent + LLM Generation (Gemini API / Local OpenAI-compatible LLM / Template-Guided RAG Fallback)
6. WhatsApp Click-to-Chat URL Builder (wa.me/6285174140768)
"""

import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional

import httpx

from app.config import (
    GEMINI_API_KEYS,
    GEMINI_KEY_COOLDOWN_SECONDS,
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SECONDS,
    GROQ_API_KEY,
    GROQ_BASE_URL,
    GROQ_COOLDOWN_SECONDS,
    GROQ_MODELS,
    GROQ_TIMEOUT_SECONDS,
    KALEROSE_IG,
    KALEROSE_STORE_ADDRESS,
    KALEROSE_WA_DISPLAY,
    KALEROSE_WA_NUMBER,
    LOCAL_LLM_BASE_URL,
    LOCAL_LLM_ENABLED,
    LOCAL_LLM_MODEL,
    LOCAL_LLM_TIMEOUT_SECONDS,
)
from app.dialog_state import DialogStateManager
from app.intent_slots import IntentClassifierAdapter, extract_slots
from app.prompts import build_rag_prompt
from app.vector_store import KaleroseVectorStore

SPECIAL_ADMIN_PRODUCTS = {"TRUE PINK", "BEAUTY PEACH", "ROYAL BASKET", "BAG WITH CAKE"}


def build_whatsapp_url(intent: str, slots: Dict[str, Any], product_names: Optional[List[str]] = None) -> str:
    """
    Membuat tautan WhatsApp Click-to-Chat (wa.me) dengan pesan terisi otomatis sesuai konteks pelanggan.
    """
    parts = ["Halo Admin Kalerose Florist, saya ingin bertanya/memesan bunga"]
    if product_names:
        parts.append(f"pilihan: {', '.join(product_names[:2])}")
    if slots.get("occasion"):
        parts.append(f"untuk acara/kebutuhan: {slots['occasion']}")
    if slots.get("budget_label"):
        parts.append(f"dengan budget: {slots['budget_label']}")
    if slots.get("color"):
        parts.append(f"nuansa warna: {slots['color']}")
    if intent == "keluhan":
        text = "Halo Admin Kalerose Florist, saya ingin menyampaikan keluhan/konfirmasi terkait pesanan saya."
    else:
        text = " ".join(parts) + "."
    encoded = urllib.parse.quote(text)
    return f"https://wa.me/{KALEROSE_WA_NUMBER}?text={encoded}"


class KaleroseRAGChatbot:
    def __init__(self, vector_store: Optional[KaleroseVectorStore] = None) -> None:
        self.vector_store = vector_store or KaleroseVectorStore(
            collection_name="kalerose_kb_hybrid",
            mode="hybrid_ngram_metadata",
        )
        self.vector_store.load_or_build()
        self.intent_classifier = IntentClassifierAdapter()
        self.dialog_manager = DialogStateManager()
        self._gemini_api_keys: List[str] = list(GEMINI_API_KEYS)
        self._gemini_key_cooldown_until: Dict[int, float] = {}
        self._last_gemini_key_slot: int = 0
        self._groq_api_key: str = GROQ_API_KEY
        self._groq_models: List[str] = list(GROQ_MODELS)
        self._groq_model_cooldown_until: Dict[str, float] = {}
        self._last_groq_model: str = ""

    @staticmethod
    def _clean_llm_output(text: str) -> str:
        """Menghapus tag internal <think>...</think> (jika muncul pada model reasoning) dan merapikan spasi."""
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        return cleaned.strip()

    def _call_gemini_api(self, prompt: str) -> Optional[str]:
        """
        Memanggil Gemini API melalui REST endpoint resmi generativelanguage.googleapis.com.
        Mendukung multi-API-key fallback otomatis (primary -> backup) saat terkena rate limit (429),
        error kuota (403), server error (5xx), atau timeout tanpa crash.
        """
        if not self._gemini_api_keys:
            return None

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 600,
            },
        }

        now = time.monotonic()
        candidate_indices = [
            idx
            for idx in range(len(self._gemini_api_keys))
            if self._gemini_key_cooldown_until.get(idx, 0.0) <= now
        ]
        if not candidate_indices:
            return None

        with httpx.Client(timeout=GEMINI_TIMEOUT_SECONDS) as client:
            for idx in candidate_indices:
                api_key = self._gemini_api_keys[idx]
                try:
                    resp = client.post(
                        url,
                        headers={"x-goog-api-key": api_key},
                        json=payload,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        candidates = data.get("candidates", [])
                        if candidates:
                            parts = candidates[0].get("content", {}).get("parts", [])
                            if parts and parts[0].get("text"):
                                self._gemini_key_cooldown_until.pop(idx, None)
                                self._last_gemini_key_slot = idx + 1
                                return str(parts[0]["text"]).strip()
                    elif resp.status_code in (429, 403):
                        if GEMINI_KEY_COOLDOWN_SECONDS > 0:
                            self._gemini_key_cooldown_until[idx] = time.monotonic() + GEMINI_KEY_COOLDOWN_SECONDS
                        continue
                    else:
                        continue
                except Exception:
                    continue
        return None

    def _call_groq_api(self, prompt: str) -> Optional[str]:
        """
        Memanggil Groq API (OpenAI-compatible) sebagai fallback lintas-provider saat seluruh
        API key Gemini sedang rate-limit/gangguan. Mendukung multi-model fallback otomatis
        (mis. openai/gpt-oss-120b -> qwen/qwen3.8-27b -> openai/gpt-oss-20b) dengan cooldown 429.
        """
        if not self._groq_api_key or not self._groq_models:
            return None

        url = f"{GROQ_BASE_URL.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._groq_api_key}",
            "Content-Type": "application/json",
        }

        now = time.monotonic()
        candidate_models = [
            m for m in self._groq_models if self._groq_model_cooldown_until.get(m, 0.0) <= now
        ]
        if not candidate_models:
            return None

        with httpx.Client(timeout=GROQ_TIMEOUT_SECONDS) as client:
            for model_name in candidate_models:
                payload: Dict[str, Any] = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_completion_tokens": 700,
                }
                if "gpt-oss" in model_name.lower():
                    payload["reasoning_effort"] = "low"

                try:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        choices = data.get("choices", [])
                        if choices:
                            content = choices[0].get("message", {}).get("content") or ""
                            cleaned = self._clean_llm_output(str(content))
                            if cleaned:
                                self._groq_model_cooldown_until.pop(model_name, None)
                                self._last_groq_model = model_name
                                return cleaned
                    elif resp.status_code in (429, 403):
                        if GROQ_COOLDOWN_SECONDS > 0:
                            self._groq_model_cooldown_until[model_name] = time.monotonic() + GROQ_COOLDOWN_SECONDS
                        continue
                    else:
                        continue
                except Exception:
                    continue
        return None

    def _call_local_llm(self, prompt: str) -> Optional[str]:
        """
        Opsional: Memanggil SLM/LLM open-source lokal (mis. Ollama / LM Studio).
        """
        if not LOCAL_LLM_ENABLED:
            return None
        url = f"{LOCAL_LLM_BASE_URL.rstrip('/')}/chat/completions"
        payload = {
            "model": LOCAL_LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 500,
        }
        try:
            with httpx.Client(timeout=LOCAL_LLM_TIMEOUT_SECONDS) as client:
                resp = client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
        return None

    def _generate_grounded_template_reply(
        self,
        user_message: str,
        intent: str,
        guardrail_reason: Optional[str],
        slots: Dict[str, Any],
        missing_slots: List[str],
        retrieved_docs: List[Dict[str, Any]],
        wa_url: str,
    ) -> str:
        """
        Generator jawaban deterministik berbasis Template Prompt per Intent & Konteks RAG.
        Menjamin jawaban 100% bebas halusinasi, sesuai SOP Kalerose No. 316, dan selalu berfungsi
        baik saat Gemini API aktif maupun saat offline / terkena rate limit kuota gratis.
        """
        # 1. Guardrail Out-of-Context
        if intent == "out_of_context":
            topic_info = f" seputar **{guardrail_reason}**" if guardrail_reason else " tersebut"
            return (
                f"Halo Kak! Mohon maaf ya Kak, sebagai asisten virtual **Kalerose Florist**, aku belum bisa membantu menjawab pertanyaan{topic_info} "
                "karena berada di luar layanan toko bunga kami.\n\n"
                "Tapi kalau Kakak sedang mencari **buket bunga segar (Fresh Flower)**, **Artificial Flower**, **Money Bouquet**, **Bloombox/Vas**, "
                "atau butuh rekomendasi hadiah untuk orang spesial (seperti pacar, wisuda, atau ulang tahun), aku siap banget bantu pilihkan ya Kak!"
            )

        # 2. Sapaan Awal
        if intent == "sapaan":
            return (
                "Hi Kak, *welcome* di **Kalerose Florist**! Senang bisa bantu Kakak hari ini.\n\n"
                "Kakak lagi cari rangkaian bunga untuk momen apa nih? (Misalnya hadiah untuk **pacar/anniversary**, **wisuda**, **ulang tahun**, atau **ibu**?) "
                "Boleh sebutkan juga kisaran **budget** atau **warna favoritnya** ya Kak, nanti aku bantu pilihkan yang paling cocok!"
            )

        # 3. Keluhan / Komplain (LISTEN -> APOLOGIZE -> SOLVE -> REPORT)
        if intent == "keluhan":
            return (
                "Maaf banget ya Kak atas ketidaknyamanan yang Kakak alami terkait pesanan atau layanan kami. "
                "Kami sangat memahami kekecewaan Kakak dan ingin segera membantu menyelesaikan kendala ini.\n\n"
                f"Agar tim dan owner Kalerose dapat langsung memeriksa pesanan Kakak serta memberikan solusi terbaik, "
                f"mohon hubungi admin kami melalui WhatsApp resmi di **{KALEROSE_WA_DISPLAY}** (atau klik tautan ini: {wa_url}) "
                "dengan menyertakan nama pemesan dan foto kondisi produknya ya, Kak. Terima kasih banyak atas masukannya, Kak."
            )

        # 4. Pemesanan / Checkout
        if intent == "pemesanan":
            slot_summary_parts = []
            if slots.get("occasion"):
                slot_summary_parts.append(f"kebutuhan **{slots['occasion']}**")
            if slots.get("category") or slots.get("sub_category"):
                slot_summary_parts.append(f"koleksi **{slots.get('sub_category') or slots.get('category')}**")
            if slots.get("color"):
                slot_summary_parts.append(f"nuansa warna **{slots['color']}**")
            if slots.get("budget_label"):
                slot_summary_parts.append(f"budget **{slots['budget_label']}**")

            pref_text = (
                f" untuk {', '.join(slot_summary_parts)}"
                if slot_summary_parts
                else ""
            )
            top_prods = [d for d in retrieved_docs if d.get("doc_type") == "product"][:3]
            prod_lines = ""
            if top_prods:
                items = "\n".join([f"- **{p['product_name']}** ({p['sub_category']}) — **{p['price_display']}**" for p in top_prods])
                prod_lines = f"\n\n**Pilihan produk yang relevan:**\n{items}"

            return (
                f"Siap Kak! Senang banget bisa bantu pesanan Kakak{pref_text}.{prod_lines}\n\n"
                "**Langkah mudah untuk menyelesaikan pemesanan di Kalerose Florist:**\n"
                f"1. Klik tautan WhatsApp Admin Kalerose berikut: {wa_url} (Nomor resmi: **{KALEROSE_WA_DISPLAY}**).\n"
                "2. Isi **format order** dari admin dengan lengkap (nama, produk & warna pilihan, isi *Greeting Card* gratis, tanggal & jam kebutuhan, serta alamat pengiriman atau *pickup*).\n"
                "3. Lakukan pembayaran melalui transfer setelah *invoice* diberikan (bisa **lunas** atau **DP minimal 50%**).\n\n"
                "Kalau masih ada yang mau ditanyakan sebelum lanjut ke WhatsApp, beri tahu aku ya Kak!"
            )

        # 5. Info Layanan & Kebijakan
        if intent == "info_layanan":
            policy_docs = [d for d in retrieved_docs if d.get("doc_type") in ("policy_faq", "addons_pricelist")]
            target_docs = policy_docs[:2] if policy_docs else retrieved_docs[:2]
            if not target_docs:
                return (
                    f"Aku coba bantu cek dulu ya, Kak. Untuk informasi detail layanan tersebut, Kakak bisa langsung mengonfirmasi ke admin Kalerose "
                    f"melalui WhatsApp di **{KALEROSE_WA_DISPLAY}** ({wa_url})."
                )
            body = "\n\n".join([d["text"] for d in target_docs])
            return (
                f"Halo Kak! Berikut informasi resmi mengenai layanan **Kalerose Florist**:\n\n"
                f"{body}\n\n"
                "Apakah ada lagi yang bisa aku bantu jelaskan atau Kakak ingin sekalian lihat rekomendasi buket bunganya?"
            )

        # 6. Tanya Produk & Rekomendasi Produk
        product_docs = [d for d in retrieved_docs if d.get("doc_type") == "product"]
        edition_docs = [d for d in retrieved_docs if d.get("doc_type") == "edition_overview"]

        # Filter ketat berdasarkan budget_max jika user sudah menetapkan budget
        budget_max = slots.get("budget_max")
        if budget_max and product_docs:
            within_budget = [
                d for d in product_docs
                if int(d.get("price_idr") or 0) > 0 and int(d.get("price_idr") or 0) <= budget_max
            ]
            if within_budget:
                product_docs = within_budget
            else:
                # Tidak ada produk katalog standar di bawah budget tersebut
                min_available = min([int(d.get("price_idr") or 9999999) for d in product_docs if int(d.get("price_idr") or 0) > 0] or [185000])
                return (
                    f"Halo Kak! Untuk anggaran **{slots.get('budget_label')}**, saat ini rangkaian buket katalog standar kami dimulai dari kisaran **Rp185.000 - Rp200.000** "
                    f"(atau untuk koleksi tersebut mulai dari **Rp{min_available:,}**).\n\n".replace(",", ".")
                    + "Tapi tenang saja Kak, di Kalerose Florist Kakak tetap bisa konsultasi **custom sesuai budget** atau memilih ukuran *Cut Flower / Kale Mini* bersama admin kami melalui WhatsApp di "
                    + f"**{KALEROSE_WA_DISPLAY}** ({wa_url}). Apakah Kakak mau aku tampilkan pilihan buket di kisaran Rp200 ribuan dulu?"
                )

        # Susun konteks sapaan berdasarkan slot yang terdeteksi
        intro_parts = []
        if slots.get("occasion"):
            intro_parts.append(f"kebutuhan **{slots['occasion']}**")
        if slots.get("sub_category") or slots.get("category"):
            intro_parts.append(f"koleksi **{slots.get('sub_category') or slots.get('category')}**")
        if slots.get("color"):
            intro_parts.append(f"nuansa warna **{slots['color']}**")
        if slots.get("budget_label"):
            intro_parts.append(f"anggaran **{slots['budget_label']}**")

        if intro_parts:
            intro = f"Halo Kak! Untuk {', '.join(intro_parts)}, aku bantu pilihkan rangkaian bunga terbaik dari katalog **Kalerose Florist 2026** ya:"
        else:
            intro = "Halo Kak! Berikut informasi produk dan rekomendasi dari katalog **Kalerose Florist 2026**:"

        lines = [intro, ""]
        selected_prods = product_docs[:4]
        msg_lower = user_message.lower()
        asked_special_product = any(sp.lower() in msg_lower for sp in SPECIAL_ADMIN_PRODUCTS)
        if asked_special_product:
            special_matches = [
                p for p in product_docs
                if p.get("product_name", "").upper() in SPECIAL_ADMIN_PRODUCTS
                and p.get("product_name", "").lower() in msg_lower
            ]
            if special_matches:
                selected_prods = special_matches

        has_special_admin_product = any(
            p.get("product_name", "").upper() in SPECIAL_ADMIN_PRODUCTS for p in selected_prods
        )

        if selected_prods:
            for idx, p in enumerate(selected_prods, 1):
                fresh_label = {
                    "fresh": "Bunga Segar (Fresh Flower)",
                    "artificial": "Bunga Artificial (Awet)",
                    "money": "Buket Uang (Money Bouquet)",
                    "fresh_or_special": "Special Arrangement",
                }.get(p.get("flower_freshness", ""), p.get("category", ""))
                special_note = ""
                if "Ketentuan Khusus & Harga:" in p["text"]:
                    note_body = p["text"].split("Ketentuan Khusus & Harga:")[-1].split("Makna & Kecocokan:")[0].strip()
                    special_note = f"   - *Ketentuan Harga*: {note_body}\n"
                lines.append(
                    f"{idx}. **{p['product_name']}** — **{p['price_display']}**\n"
                    f"   - *Koleksi*: {p['category']} ({p['sub_category']}) | *Jenis*: {fresh_label}\n"
                    f"{special_note}"
                    f"   - *Karakter*: {p['text'].split('Makna & Kecocokan:')[-1].split('Direkomendasikan untuk:')[0].strip()}"
                )
        elif edition_docs:
            ed = edition_docs[0]
            lines.append(ed["text"])
        else:
            return (
                f"Aku coba cek dulu ya, Kak. Untuk produk dengan kriteria tersebut belum ditemukan secara spesifik di katalog, "
                f"namun Kakak bisa request custom langsung bersama admin kami di WhatsApp **{KALEROSE_WA_DISPLAY}** ({wa_url})."
            )

        lines.append("")
        if has_special_admin_product:
            lines.append("*(Setiap pembelian sudah mendapatkan **Greeting Card gratis**.)*")
        else:
            lines.append("*(Setiap pembelian sudah mendapatkan **Greeting Card gratis**, serta **Paperbag gratis** untuk transaksi minimal Rp250.000.)*")

        # Follow-up question mengikuti prinsip SOP "Jangan hanya menjawab - bantu!"
        if intent == "rekomendasi_produk" and missing_slots:
            if not slots.get("budget_max") and not slots.get("budget_min"):
                lines.append(
                    "\nSupaya rekomendasinya makin pas, Kakak ada kisaran **budget** tertentu atau lebih suka **bunga segar (Fresh Flower)** / **bunga awet (Artificial)**?"
                )
            elif not slots.get("color"):
                lines.append(
                    "\nDari pilihan di atas, apakah ada nuansa **warna** tertentu yang paling disukai penerimanya, atau Kakak mau langsung lanjut pesan via WhatsApp?"
                )
            else:
                lines.append(
                    f"\nApakah ada dari pilihan di atas yang Kakak suka? Kalau sudah cocok, Kakak bisa langsung klik link WhatsApp ini untuk pesan ya: {wa_url}"
                )
        else:
            lines.append(
                f"\nKalau Kakak tertarik memesan salah satu produk di atas atau ingin custom, bisa beri tahu aku atau langsung lanjut ke WhatsApp Admin Kalerose ya: {wa_url}"
            )

        return "\n".join(lines)

    def chat(self, session_id: str, message: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Fungsi utama pemrosesan pesan chatbot:
        1. Ambil Dialog State berdasarkan session_id
        2. Klasifikasi Intent & Guardrail Check
        3. Ekstrak & Update Slots ke Dialog State
        4. Bangun Contextual Query & lakukan Retrieval ke ChromaDB
        5. Bangun Prompt per Intent & panggil LLM (Gemini / Local LLM / Grounded Template Generator)
        6. Kembalikan respons terstruktur sesuai Kontrak API Full-Stack
        """
        session_state = self.dialog_manager.get_session(session_id)

        # 1. Klasifikasi Intent & Guardrail
        intent, confidence, guardrail_reason = self.intent_classifier.predict(
            message=message,
            current_slots=session_state.slots,
            last_intent=session_state.last_intent,
        )

        # 2. Ekstraksi Slot & Pembaruan Dialog State
        new_slots = extract_slots(message)
        if intent != "out_of_context":
            merged_slots = self.dialog_manager.update_slots(session_id, new_slots)
        else:
            merged_slots = dict(session_state.slots)

        missing_slots = self.dialog_manager.get_missing_recommendation_slots(session_id)

        # 3. Retrieval dari ChromaDB (lewati jika out_of_context atau sapaan murni)
        retrieved_docs: List[Dict[str, Any]] = []
        contextual_query = message
        if intent not in ("out_of_context", "sapaan"):
            contextual_query = self.dialog_manager.build_contextual_query(
                session_id=session_id,
                current_message=message,
                intent=intent,
            )
            retrieved_docs = self.vector_store.search(
                query=contextual_query,
                top_k=top_k,
                intent=intent,
                slots=merged_slots,
            )

        top_prod_names = [
            d["product_name"]
            for d in retrieved_docs
            if d.get("doc_type") == "product"
        ][:3]

        wa_url = build_whatsapp_url(
            intent=intent,
            slots=merged_slots,
            product_names=top_prod_names or session_state.last_recommended_products,
        )

        asked_special_admin = any(sp.lower() in message.lower() for sp in SPECIAL_ADMIN_PRODUCTS)
        needs_wa_redirect = (
            intent in ("pemesanan", "keluhan")
            or bool(merged_slots.get("is_urgent"))
            or asked_special_admin
            or (bool(top_prod_names) and top_prod_names[0].upper() in SPECIAL_ADMIN_PRODUCTS)
        )

        # 4. Susun Prompt Terstruktur per Intent
        prompt = build_rag_prompt(
            user_message=message,
            intent=intent,
            slots=merged_slots,
            missing_slots=missing_slots,
            retrieved_docs=retrieved_docs,
            history=session_state.history,
        )

        # 5. Generasi Jawaban (Gemini API -> Groq API -> Local LLM -> Grounded Template Generator)
        generation_source = "grounded_rag_template"
        reply_text: Optional[str] = None

        if intent != "out_of_context":
            gemini_reply = self._call_gemini_api(prompt)
            if gemini_reply:
                reply_text = gemini_reply
                if self._last_gemini_key_slot > 1:
                    generation_source = f"gemini_api ({GEMINI_MODEL}, backup #{self._last_gemini_key_slot})"
                else:
                    generation_source = f"gemini_api ({GEMINI_MODEL})"
            else:
                groq_reply = self._call_groq_api(prompt)
                if groq_reply:
                    reply_text = groq_reply
                    generation_source = f"groq_api ({self._last_groq_model})"
                else:
                    local_reply = self._call_local_llm(prompt)
                    if local_reply:
                        reply_text = local_reply
                        generation_source = f"local_llm ({LOCAL_LLM_MODEL})"

        if not reply_text:
            reply_text = self._generate_grounded_template_reply(
                user_message=message,
                intent=intent,
                guardrail_reason=guardrail_reason,
                slots=merged_slots,
                missing_slots=missing_slots,
                retrieved_docs=retrieved_docs,
                wa_url=wa_url,
            )

        # 6. Catat turn ke Dialog State
        self.dialog_manager.record_turn(
            session_id=session_id,
            user_message=message,
            bot_reply=reply_text,
            intent=intent,
            recommended_products=top_prod_names,
        )

        sources_payload = [
            {
                "chunk_id": d["chunk_id"],
                "product_id": d.get("product_id", ""),
                "product_name": d.get("product_name", ""),
                "category": d.get("category", ""),
                "sub_category": d.get("sub_category", ""),
                "price_display": d.get("price_display", ""),
                "image_file": d.get("image_file", ""),
                "rag_status": d.get("rag_status", ""),
                "doc_type": d.get("doc_type", ""),
                "source_document": d.get("source_document", ""),
                "similarity_score": d.get("similarity_score", 0.0),
            }
            for d in retrieved_docs
        ]

        return {
            "session_id": session_id,
            "reply": reply_text,
            "intent": intent,
            "intent_confidence": confidence,
            "is_out_of_context": intent == "out_of_context",
            "guardrail_reason": guardrail_reason,
            "slots": merged_slots,
            "missing_slots": missing_slots,
            "contextual_query": contextual_query,
            "sources": sources_payload,
            "needs_whatsapp_redirect": needs_wa_redirect,
            "whatsapp_url": wa_url,
            "generation_engine": generation_source,
            "turn_count": session_state.turn_count,
        }
