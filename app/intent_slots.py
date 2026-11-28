"""
Fase 3: Modul Intent Classifier Adapter, Slot Extractor, dan Guardrail Out-of-Context.
- Mendukung minimal 6 intent:
  1. tanya_produk (tanya harga/detail produk tertentu)
  2. rekomendasi_produk (cari bunga berdasarkan acara/penerima/budget/warna, mis: "saya mau cari bunga untuk pacar")
  3. info_layanan (cara pesan, pembayaran/DP, pengiriman/reschedule/refund, urgent order, add-ons, lokasi/No.316/event)
  4. pemesanan (ingin langsung order / checkout / minta nomor WA admin untuk beli)
  5. keluhan (komplain bunga layu/rusak/terlambat/salah kirim)
  6. out_of_context (pertanyaan di luar konteks Kalerose Florist atau probing SOP internal staf)
  (+ sapaan_umum untuk greeting awal)
- Menyediakan adapter plug-in untuk model intent eksternal dari teman (Nur Rahman Fauzan).
"""

import os
import pickle
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Mapping label model eksternal rekan tim (Nur Rahman Fauzan) -> label internal chatbot RAG
EXTERNAL_LABEL_MAP: Dict[str, str] = {
    "tanya_produk": "tanya_produk",
    "custom_order": "rekomendasi_produk",
    "tanya_layanan": "info_layanan",
    "pemesanan": "pemesanan",
    "keluhan": "keluhan",
    "di_luar_konteks": "out_of_context",
    "lainnya": "sapaan",
}

KAMUS_SINGKATAN_INTENT: Dict[str, str] = {
    "yg": "yang", "utk": "untuk", "dgn": "dengan", "brp": "berapa",
    "udh": "sudah", "blm": "belum", "gak": "tidak", "ga": "tidak", "bgt": "banget",
    "bnga": "bunga", "gmn": "gimana", "knp": "kenapa", "msh": "masih", "mksh": "makasih",
    "skrg": "sekarang", "kalo": "kalau", "kakk": "kakak", "rsep": "resep", "aja": "saja",
}


def normalize_for_external_intent(text: str) -> str:
    """Preprocessing identik dengan notebook 01_intent_training.ipynb sebelum prediksi model joblib."""
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    words = [KAMUS_SINGKATAN_INTENT.get(w, w) for w in t.split()]
    return " ".join(words)

# Daftar kata kunci Out-of-Context & Probing SOP Internal
OUT_OF_CONTEXT_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(presiden|politik|pemilu|partai|dpr|menteri|gubernur|pilkada|korupsi)\b", "politik & pemerintahan"),
    (r"\b(cuaca|hujan|prakiraan cuaca|gempa|bmkg|suhu hari ini)\b", "prakiraan cuaca"),
    (r"\b(python|javascript|coding|pemrograman|react|sql|bug|compile|algoritma|html|css)\b", "pemrograman & IT"),
    (r"\b(integral|turunan|matematika|rumus fisika|kimia|biologi|kuadrat|logaritma)\b", "pelajaran sekolah / matematika"),
    (r"\b(resep masakan|cara memasak|nasi goreng|rendang|soto|bumbu dapur|ayam geprek)\b", "resep masakan"),
    (r"\b(bitcoin|crypto|saham|forex|trading|pinjol|judol|slot)\b", "keuangan & kripto"),
    (r"\b(mobile legends|valorant|genshin|pubg|sepak bola|liga inggris|timnas|skor pertandingan)\b", "game & olahraga"),
    (r"\b(obat sakit|diagnosa|dokter|penyakit|gejala medis|apotek)\b", "medis & kesehatan"),
    (r"\b(film bioskop|netflix|lagu terbaru|konser musik|selebriti|gosip artis)\b", "hiburan & film"),
]

INTERNAL_SOP_PROBING_PATTERNS: List[str] = [
    r"\b(absensi karyawan|gaji admin|laporan mingguan owner|notes belanja mas aan|supplier bunga mas aan|aturan main hp staf)\b",
    r"\b(sop internal admin|evaluasi karyawan|harga modal supplier)\b",
]

# Strict Floral Keywords (digunakan untuk membedakan topik toko bunga vs Out-of-Context)
STRICT_FLORAL_KEYWORDS = [
    "bunga", "buket", "bouquet", "kalerose", "florist", "mawar", "rose", "lily", "tulip",
    "sunflower", "matahari", "anggrek", "orchid", "bloombox", "money bouquet", "buket uang",
    "teddy bag", "standing flower", "flower class", "no 316", "jalan nias",
]

# Domain vocabulary Kalerose Florist
FLORIST_DOMAIN_KEYWORDS = STRICT_FLORAL_KEYWORDS + [
    "artificial", "fresh", "vas", "standing", "teddy", "cake", "basket", "katalog", "harga",
    "pesan", "order", "beli", "kirim", "delivery", "pickup", "dp", "bayar", "transfer",
    "reschedule", "refund", "urgent", "add on", "add-on", "kartu ucapan", "greeting card",
    "boneka", "polaroid", "coklat", "balon", "paperbag", "wisuda", "graduation", "pacar",
    "anniversary", "ulang tahun", "ultah", "valentine", "ibu", "sahabat", "wedding", "nikah",
    "grand opening", "duka cita", "workshop", "event", "316", "admin", "whatsapp", "komplain",
    "keluhan", "layu", "rusak", "telat", "warna", "pink", "merah", "putih", "kuning", "ungu",
    "biru", "peach", "hijau", "budget", "ribu", "juta",
]

# Training samples untuk built-in Intent Classifier (kompatibel scikit-learn)
INTENT_TRAINING_DATA: List[Tuple[str, str]] = [
    # rekomendasi_produk
    ("saya mau cari bunga untuk pacar", "rekomendasi_produk"),
    ("rekomendasi buket bunga buat anniversary sama pasangan", "rekomendasi_produk"),
    ("cari hadiah bunga buat wisuda teman budget 200 ribuan", "rekomendasi_produk"),
    ("bunga yang cocok untuk ulang tahun ibu apa ya", "rekomendasi_produk"),
    ("tolong pilihkan buket warna pink yang manis buat cewek", "rekomendasi_produk"),
    ("ada saran rangkaian bunga di bawah 500 ribu untuk sahabat", "rekomendasi_produk"),
    ("cari bunga yang awet tidak bisa layu untuk hadiah kelulusan", "rekomendasi_produk"),
    ("kalau budget 300rb dapet buket apa aja yang bagus", "rekomendasi_produk"),
    ("mau kasih surprise buat pacar pakai bunga dan kue", "rekomendasi_produk"),
    ("rekomendasi standing flower untuk grand opening kantor", "rekomendasi_produk"),
    # tanya_produk
    ("berapa harga buket starry night", "tanya_produk"),
    ("harga money bouquet 20 lembar berapa", "tanya_produk"),
    ("ada bunga lily atau tulip segar nggak", "tanya_produk"),
    ("lihat daftar harga katalog bloombox arrangements", "tanya_produk"),
    ("buket golden sun harganya berapa ya", "tanya_produk"),
    ("apakah ada bunga warna biru di katalog fresh flower", "tanya_produk"),
    ("bedanya fresh flower sama artificial flower di kalerose apa", "tanya_produk"),
    ("berapa harga vas arrangement orchid", "tanya_produk"),
    # info_layanan
    ("bagaimana cara pesan bunga di kalerose", "info_layanan"),
    ("pembayaran bisa dp dulu atau harus lunas", "info_layanan"),
    ("kalau pesan dadakan urgent order hari ini bisa nggak", "info_layanan"),
    ("apakah bisa refund atau reschedule jadwal pengiriman", "info_layanan"),
    ("berapa harga tambahan boneka wisuda dan kartu ucapan", "info_layanan"),
    ("alamat toko kalerose di mana dan nomor whatsapp nya berapa", "info_layanan"),
    ("apa itu creative space no 316 dan ada workshop bunga nggak", "info_layanan"),
    ("apa saja pilihan ukuran buket bouquet size", "info_layanan"),
    # pemesanan
    ("saya mau pesan buket ini sekarang", "pemesanan"),
    ("oke saya jadi beli yang starry night gimana lanjut ordernya", "pemesanan"),
    ("minta link whatsapp admin buat checkout pesanan", "pemesanan"),
    ("mau langsung booking buket untuk dikirim besok", "pemesanan"),
    ("tolong sambungkan ke wa admin saya mau isi format order", "pemesanan"),
    # keluhan
    ("bunga yang dikirim kemarin sudah layu dan kelopaknya rusak", "keluhan"),
    ("pesanan saya terlambat datang dan warnanya salah tidak sesuai", "keluhan"),
    ("saya mau komplain kartu ucapannya salah tulis nama", "keluhan"),
    ("kecewa banget buketnya penyok waktu sampai", "keluhan"),
    # out_of_context
    ("siapa presiden indonesia saat ini", "out_of_context"),
    ("tolong buatkan kode python untuk sorting array", "out_of_context"),
    ("bagaimana resep memasak nasi goreng spesial", "out_of_context"),
    ("berapa hasil integral dari x kuadrat", "out_of_context"),
    ("cuaca di jakarta hari ini hujan atau panas", "out_of_context"),
    ("prediksi harga bitcoin minggu depan", "out_of_context"),
]


class IntentClassifierAdapter:
    """
    Adapter klasifikasi intent:
    - Jika tersedia file model eksternal dari teman (via INTENT_MODEL_PATH), otomatis memuat model tersebut.
    - Dilengkapi hybrid rule + scikit-learn TF-IDF LogisticRegression terkalibrasi untuk memastikan
      akurasi routing >= 4 intent (tanya_produk, rekomendasi_produk, info_layanan, pemesanan, keluhan, out_of_context).
    """

    def __init__(self, external_model_path: Optional[str] = None) -> None:
        from app.config import INTENT_MODEL_PATH

        self.external_model = None
        self.external_model_name: Optional[str] = None
        ext_path = external_model_path or INTENT_MODEL_PATH
        if ext_path and Path(ext_path).exists():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if str(ext_path).lower().endswith(".joblib"):
                        self.external_model = joblib.load(ext_path)
                    else:
                        with open(ext_path, "rb") as f:
                            self.external_model = pickle.load(f)
                self.external_model_name = Path(ext_path).name
            except Exception:
                self.external_model = None
                self.external_model_name = None

        texts = [t for t, _ in INTENT_TRAINING_DATA]
        labels = [l for _, l in INTENT_TRAINING_DATA]
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), analyzer="word", lowercase=True)),
            ("clf", LogisticRegression(C=5.0, max_iter=500, random_state=42)),
        ])
        self.pipeline.fit(texts, labels)

    def predict(
        self,
        message: str,
        current_slots: Optional[Dict[str, Any]] = None,
        last_intent: Optional[str] = None,
    ) -> Tuple[str, float, Optional[str]]:
        """
        Mengembalikan (intent, confidence, guardrail_reason).
        """
        msg_clean = message.strip().lower()
        current_slots = current_slots or {}

        # 1. Cek Guardrail SOP Internal Probing
        for pat in INTERNAL_SOP_PROBING_PATTERNS:
            if re.search(pat, msg_clean):
                return ("out_of_context", 0.99, "prosedur internal staf Kalerose Florist")

        # 2. Cek Guardrail Out-of-Context Eksplisit
        has_strict_floral_kw = any(kw in msg_clean for kw in STRICT_FLORAL_KEYWORDS)
        has_domain_kw = any(kw in msg_clean for kw in FLORIST_DOMAIN_KEYWORDS)
        for pat, topic_name in OUT_OF_CONTEXT_PATTERNS:
            if re.search(pat, msg_clean) and not has_strict_floral_kw:
                return ("out_of_context", 0.98, topic_name)

        # Pertanyaan matematika murni (misal: "berapa 25 * 48 + 100?")
        if re.search(r"\b\d+\s*[\*\+\-\/]\s*\d+", msg_clean) and not has_strict_floral_kw:
            return ("out_of_context", 0.97, "perhitungan matematika")

        # 3. Cek Sapaan singkat
        if re.match(r"^(halo|hai|hi|pagi|siang|sore|malam|assalamualaikum|permisi|kak|min|halo kak|hi kak)[\s\!\.\?]*$", msg_clean):
            return ("sapaan", 0.95, None)

        # 4. Cek Keluhan / Komplain
        if re.search(r"\b(komplain|keluhan|kecewa|rusak|layu|penyok|salah kirim|salah warna|telat|terlambat|buruk|protes)\b", msg_clean):
            return ("keluhan", 0.95, None)

        # 5. Cek Pemesanan / Checkout Langsung
        if re.search(r"\b(mau pesan sekarang|jadi pesan|jadi beli|lanjut order|checkout|isi format order|minta wa|nomor wa admin|langsung order|mau order ini)\b", msg_clean):
            return ("pemesanan", 0.93, None)

        # 6. Cek Info Layanan / Kebijakan / Lokasi / Add-ons
        if re.search(
            r"\b(cara pesan|cara order|format order|pembayaran|bayar pakai|bisa dp|uang muka|refund|reschedule|ganti jadwal|urgent order|pesanan dadakan|60 menit|kurir|pengiriman|pickup|ambil di toko|add on|add-on|kartu ucapan|boneka wisuda|polaroid|paperbag|ukuran buket|bouquet size|alamat|lokasi|jalan nias|no 316|no\. 316|creative space|workshop|flower class|event|jam buka|nomor whatsapp|instagram)\b",
            msg_clean,
        ):
            return ("info_layanan", 0.92, None)

        # 7. Cek Rekomendasi Produk (cari bunga berdasarkan acara/penerima/budget/preferensi)
        new_slots = extract_slots(message)
        if re.search(r"\b(rekomendasi|rekomen|saran|cocok|cari bunga|cari buket|buat pacar|untuk pacar|buat ibu|untuk ibu|buat wisuda|untuk wisuda|anniversary|ulang tahun|ultah|sahabat|pilihkan|budget|di bawah|kisaran)\b", msg_clean):
            return ("rekomendasi_produk", 0.92, None)

        # Multi-turn continuation: jika di turn sebelumnya sedang rekomendasi/tanya produk lalu user menambah slot (misal hanya menjawab "budget 300 ribuan" atau "warna pink")
        if new_slots and last_intent in ("rekomendasi_produk", "tanya_produk", "sapaan"):
            return ("rekomendasi_produk", 0.89, None)

        # 8. Cek Tanya Produk Spesifik
        if has_domain_kw:
            if re.search(r"\b(berapa harga|harganya berapa|daftar harga|pricelist|ada produk|detail produk|katalog)\b", msg_clean):
                return ("tanya_produk", 0.90, None)

        # 9. Gunakan External Model dari rekan tim (Nur Rahman Fauzan) jika tersedia
        if self.external_model is not None:
            try:
                ext_input = normalize_for_external_intent(message)
                if hasattr(self.external_model, "predict_proba") and hasattr(self.external_model, "classes_"):
                    ext_probs = self.external_model.predict_proba([ext_input])[0]
                    ext_classes = list(self.external_model.classes_)
                    ext_idx = int(ext_probs.argmax())
                    raw_label = str(ext_classes[ext_idx])
                    ext_conf = float(ext_probs[ext_idx])
                else:
                    raw_label = str(self.external_model.predict([ext_input])[0])
                    ext_conf = 0.85

                mapped_label = EXTERNAL_LABEL_MAP.get(raw_label, raw_label)
                # Cegah false out_of_context jika pesan mengandung kata kunci florist dengan confidence rendah
                if mapped_label == "out_of_context":
                    if has_domain_kw and ext_conf < 0.70:
                        mapped_label = "tanya_produk"
                    else:
                        return ("out_of_context", round(ext_conf, 4), "topik di luar produk dan layanan Kalerose Florist")

                if not has_domain_kw and not new_slots and mapped_label != "sapaan" and ext_conf < 0.45:
                    return ("out_of_context", 0.80, "topik di luar produk dan layanan Kalerose Florist")

                return (mapped_label, round(ext_conf, 4), None)
            except Exception:
                pass

        # 10. Gunakan Built-in Scikit-Learn Pipeline
        probs = self.pipeline.predict_proba([message])[0]
        classes = list(self.pipeline.classes_)
        best_idx = int(probs.argmax())
        best_label = str(classes[best_idx])
        best_conf = float(probs[best_idx])

        # Jika tidak ada keyword florist sama sekali dan confidence rendah -> out_of_context
        if not has_domain_kw and not new_slots and best_conf < 0.45:
            return ("out_of_context", 0.80, "topik di luar produk dan layanan Kalerose Florist")

        return (best_label, round(best_conf, 4), None)


def parse_indonesian_budget(text: str) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """
    Mengekstrak rentang atau batas anggaran dari teks Bahasa Indonesia.
    Contoh:
    - "150 ribuan" -> (100000, 200000, "sekitar Rp150.000")
    - "di bawah 300rb" / "maksimal 300 ribu" -> (None, 300000, "maksimal Rp300.000")
    - "200rb - 400rb" -> (200000, 400000, "Rp200.000 - Rp400.000")
    - "1 juta" / "1.000.000" -> (None, 1000000, "sekitar Rp1.000.000")
    """
    t = text.lower().replace(",", ".")

    # Cek rentang eksplisit: "200rb - 400rb" atau "200 sampai 400 ribu"
    m_range = re.search(r"(\d+(?:\.\d+)?)\s*(rb|ribu|k|jt|juta)?\s*(?:\-|sampai|s/d|hingga)\s*(\d+(?:\.\d+)?)\s*(rb|ribu|k|jt|juta)", t)
    if m_range:
        n1, u1, n2, u2 = m_range.group(1), m_range.group(2) or m_range.group(4), m_range.group(3), m_range.group(4)
        mult1 = 1_000_000 if u1 in ("jt", "juta") else 1_000
        mult2 = 1_000_000 if u2 in ("jt", "juta") else 1_000
        v1 = int(float(n1) * mult1)
        v2 = int(float(n2) * mult2)
        if v1 > 20_000 and v2 >= v1:
            return (v1, v2, f"Rp{v1:,} - Rp{v2:,}".replace(",", "."))

    # Cek "X ribuan" / "X jutaan"
    m_approx = re.search(r"(\d+(?:\.\d+)?)\s*(ribuan|jutaan)", t)
    if m_approx:
        val = float(m_approx.group(1))
        unit = m_approx.group(2)
        center = int(val * (1_000_000 if unit == "jutaan" else 1_000))
        b_min = max(0, center - 50_000)
        b_max = center + 50_000
        return (b_min, b_max, f"kisaran Rp{center:,}".replace(",", "."))

    # Cek angka + unit (rb, ribu, k, jt, juta)
    m_unit = re.search(r"(\d+(?:\.\d+)?)\s*(rb|ribu|k|jt|juta)\b", t)
    if m_unit:
        raw_num = m_unit.group(1)
        unit = m_unit.group(2)
        if unit in ("jt", "juta"):
            val_int = int(float(raw_num) * 1_000_000)
        else:
            val_int = int(float(raw_num.replace(".", "")) if len(raw_num) > 4 else float(raw_num) * 1_000)
        if val_int >= 50_000:
            if any(w in t for w in ["di atas", "minimal", "lebih dari"]):
                return (val_int, None, f"minimal Rp{val_int:,}".replace(",", "."))
            return (None, val_int, f"maksimal Rp{val_int:,}".replace(",", "."))

    # Cek format Rupiah penuh: Rp150.000 atau 500.000
    m_rp = re.search(r"(?:rp\.?\s*)?(\d{3}\.\d{3}(?:\.\d{3})?|\d{6,7})\b", t)
    if m_rp:
        digits = int(re.sub(r"[^0-9]", "", m_rp.group(1)))
        if 50_000 <= digits <= 10_000_000:
            return (None, digits, f"maksimal Rp{digits:,}".replace(",", "."))

    return (None, None, None)


def extract_slots(message: str) -> Dict[str, Any]:
    """
    Mengekstrak entitas penting (slots) dari pesan pelanggan:
    - occasion (acara / penerima)
    - budget_min, budget_max, budget_label
    - category & sub_category
    - color
    - freshness
    - delivery_method
    - is_urgent
    """
    t = message.lower()
    slots: Dict[str, Any] = {}

    # 1. Occasion / Recipient
    occasion_map = [
        (["pacar", "pasangan", "istri", "suami", "gebetan", "cewek", "cowok", "kekasih"], "pacar"),
        (["anniversary", "anniv", "hari jadi"], "anniversary"),
        (["valentine", "kasih sayang"], "valentine"),
        (["wisuda", "graduation", "sidang", "kelulusan", "skripsi"], "wisuda"),
        (["ulang tahun", "ultah", "birthday", "hbd"], "ulang tahun"),
        (["ibu", "mama", "bunda", "orang tua", "hari ibu"], "ibu"),
        (["sahabat", "teman", "bestie"], "sahabat"),
        (["grand opening", "pembukaan toko", "kantor baru"], "grand opening"),
        (["nikah", "pernikahan", "wedding", "lamaran", "engagement"], "pernikahan"),
        (["duka cita", "belasungkawa", "simpati"], "duka cita"),
        (["sembuh", "get well soon", "jenguk"], "ucapan sembuh"),
    ]
    for keywords, occ_val in occasion_map:
        if any(re.search(rf"\b{re.escape(k)}\b", t) for k in keywords):
            slots["occasion"] = occ_val
            break

    # 2. Budget
    b_min, b_max, b_label = parse_indonesian_budget(message)
    if b_max or b_min:
        if b_min is not None:
            slots["budget_min"] = b_min
        if b_max is not None:
            slots["budget_max"] = b_max
        if b_label:
            slots["budget_label"] = b_label

    # 3. Category & Sub-category
    if any(k in t for k in ["money bouquet", "buket uang", "bunga uang"]):
        slots["category"] = "Money Bouquet"
        slots["freshness"] = "money"
    elif any(k in t for k in ["artificial", "bunga palsu", "bunga tiruan", "awet", "tidak layu", "nggak layu"]):
        slots["category"] = "Artificial Flower"
        slots["freshness"] = "artificial"
    elif any(k in t for k in ["bloombox", "bloom box", "bunga kotak"]):
        slots["category"] = "Special Arrangements"
        slots["sub_category"] = "Bloombox Arrangements"
    elif any(k in t for k in ["vas ", "vase", "bunga vas", "di dalam vas"]):
        slots["category"] = "Special Arrangements"
        slots["sub_category"] = "Vas Arrangements"
    elif any(k in t for k in ["bag & cake", "bunga dan kue", "teddy bag", "basket", "bunga tas"]):
        slots["category"] = "Special Arrangements"
        slots["sub_category"] = "Bag & Cake"
    elif any(k in t for k in ["standing flower", "bunga papan", "standing"]):
        slots["category"] = "Special Arrangements"
        slots["sub_category"] = "Standing Flower Arrangements"
    elif any(k in t for k in ["fresh flower", "bunga segar", "bunga asli"]):
        slots["category"] = "Fresh Flower"
        slots["freshness"] = "fresh"

    if "lily" in t:
        slots["sub_category"] = "Lily Edition"
    elif any(k in t for k in ["sunflower", "bunga matahari", "matahari"]):
        slots["sub_category"] = "Sunflower Edition"
        slots["color"] = "yellow"
    elif "tulip" in t:
        slots["sub_category"] = "Tulip Edition"

    # 4. Color preference
    color_map = [
        (["merah", "red", "crimson", "scarlet", "ruby"], "red"),
        (["pink", "merah muda", "rosea", "blush", "fanta"], "pink"),
        (["putih", "white", "ivory"], "white"),
        (["kuning", "yellow", "gold", "golden"], "yellow"),
        (["ungu", "purple", "lilac", "lavender", "violet"], "purple"),
        (["biru", "blue", "sky"], "blue"),
        (["peach", "apricot", "salem"], "peach"),
        (["hijau", "green", "sage", "moss"], "green"),
        (["warna warni", "colorful", "campur warna"], "colorful"),
        (["pastel", "soft", "lembut"], "soft_pastel"),
    ]
    for keywords, col_val in color_map:
        if any(re.search(rf"\b{re.escape(k)}\b", t) for k in keywords):
            slots["color"] = col_val
            break

    # 5. Delivery / Pickup & Urgency
    if any(k in t for k in ["pickup", "pick up", "ambil di toko", "ambil sendiri"]):
        slots["delivery_method"] = "pickup"
    elif any(k in t for k in ["kirim", "delivery", "kurir", "antar"]):
        slots["delivery_method"] = "delivery"

    if any(k in t for k in ["urgent", "dadakan", "hari ini", "sekarang", "cepat"]):
        slots["is_urgent"] = True

    return slots
