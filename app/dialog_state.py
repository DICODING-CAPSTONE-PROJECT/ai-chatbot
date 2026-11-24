"""
Fase 3: Modul Dialog State Manager (Multi-Turn Context Management).
Menyimpan slot yang sudah dikumpulkan, riwayat percakapan, intent terakhir, dan rekomendasi produk
untuk setiap session_id agar jawaban chatbot berikutnya selalu menyesuaikan konteks sebelumnya.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SessionState:
    session_id: str
    slots: Dict[str, Any] = field(default_factory=dict)
    last_intent: Optional[str] = None
    turn_count: int = 0
    history: List[Dict[str, str]] = field(default_factory=list)
    last_recommended_products: List[str] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


class DialogStateManager:
    """
    Pengelola state percakapan multi-turn berbasis session_id.
    """

    def __init__(self, max_history_turns: int = 10) -> None:
        self.sessions: Dict[str, SessionState] = {}
        self.max_history_turns = max_history_turns

    def get_session(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState(session_id=session_id)
        return self.sessions[session_id]

    def reset_session(self, session_id: str) -> SessionState:
        self.sessions[session_id] = SessionState(session_id=session_id)
        return self.sessions[session_id]

    def update_slots(self, session_id: str, new_slots: Dict[str, Any]) -> Dict[str, Any]:
        state = self.get_session(session_id)
        for k, v in new_slots.items():
            if v is not None and v != "":
                state.slots[k] = v
        state.updated_at = time.time()
        return dict(state.slots)

    def record_turn(
        self,
        session_id: str,
        user_message: str,
        bot_reply: str,
        intent: str,
        recommended_products: Optional[List[str]] = None,
    ) -> SessionState:
        state = self.get_session(session_id)
        state.turn_count += 1
        state.last_intent = intent
        if recommended_products:
            state.last_recommended_products = recommended_products
        state.history.append({"role": "user", "content": user_message})
        state.history.append({"role": "assistant", "content": bot_reply})
        if len(state.history) > self.max_history_turns * 2:
            state.history = state.history[-(self.max_history_turns * 2):]
        state.updated_at = time.time()
        return state

    def build_contextual_query(self, session_id: str, current_message: str, intent: str) -> str:
        """
        Menggabungkan pesan terbaru user dengan slot yang sudah terkumpul di Dialog State
        supaya retrieval ChromaDB pada percakapan multi-turn tetap akurat.
        Contoh:
        Turn 1: "Saya mau cari bunga untuk pacar" -> slots: {occasion: "pacar"}
        Turn 2: "Budgetnya 400 ribuan warna pink" -> query diperkaya dengan "pacar pink budget 400000"
        """
        state = self.get_session(session_id)
        if intent not in ("rekomendasi_produk", "tanya_produk"):
            return current_message

        enrich_parts = [current_message]
        slots = state.slots
        if slots.get("occasion") and slots["occasion"] not in current_message.lower():
            enrich_parts.append(f"acara {slots['occasion']}")
        if slots.get("category") and slots["category"].lower() not in current_message.lower():
            enrich_parts.append(slots["category"])
        if slots.get("sub_category") and slots["sub_category"].lower() not in current_message.lower():
            enrich_parts.append(slots["sub_category"])
        if slots.get("color") and slots["color"].lower() not in current_message.lower():
            enrich_parts.append(f"warna {slots['color']}")
        if slots.get("freshness") and slots["freshness"].lower() not in current_message.lower():
            enrich_parts.append(slots["freshness"])
        if slots.get("budget_label") and "rp" not in current_message.lower():
            enrich_parts.append(slots["budget_label"])

        return " | ".join(enrich_parts)

    def get_missing_recommendation_slots(self, session_id: str) -> List[str]:
        """
        Mengecek slot yang belum diisi pelanggan agar chatbot menerapkan prinsip SOP Kalerose:
        'Jangan hanya menjawab — bantu!' (menanyakan occasion, budget, atau preferensi warna/jenis bunga).
        """
        slots = self.get_session(session_id).slots
        missing = []
        if not slots.get("occasion"):
            missing.append("occasion (untuk acara/siapa, misal: pacar, wisuda, ulang tahun, ibu)")
        if not slots.get("budget_max") and not slots.get("budget_min"):
            missing.append("budget (kisaran anggaran)")
        if not slots.get("color") and not slots.get("category") and not slots.get("sub_category"):
            missing.append("preferensi warna atau jenis rangkaian (Fresh Flower, Artificial, Money Bouquet, atau Bloombox/Vas)")
        return missing
