"""
Fase 1: Script Preprocessing & Pembangunan Knowledge Base Bersih Kalerose Florist.
- Hard-exclude seluruh 28 chunk SOP internal_only (termasuk koreksi RAG-0032, RAG-0035, RAG-0036, RAG-0041).
- Ekstrak & rewrite fakta layanan pelanggan dari SOP + header katalog menjadi dokumen FAQ/kebijakan yang utuh & bebas karakter \u200b.
- Parsing 4 katalog bunga (Money Bouquet, Fresh Flower, Artificial Flower, Special Arrangements) dengan penanganan anomali harga (0, -, Contact Us) & duplikasi.
- Menambahkan metadata lengkap: category, sub_category, price_idr, price_tier, color_theme, occasions, flower_freshness, doc_type, source_document.
"""

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset_dipakai"
KATALOG_DIR = DATASET_DIR / "katalog_bunga"
SOP_REVIEW_PATH = DATASET_DIR / "kalerose_rag_review_recommendations.csv"
HANDOVER_DIR = DATASET_DIR / "catalog_handover"
OUTPUT_KB_PATH = DATASET_DIR / "kalerose_kb_clean.jsonl"
OUTPUT_REPORT_PATH = DATASET_DIR / "kb_preprocessing_report.json"

# Manual corrections on hasil_teman CSV review
MANUAL_INTERNAL_ONLY_OVERRIDES = {"RAG-0032", "RAG-0035", "RAG-0036", "RAG-0041"}
SYSTEM_PROMPT_ONLY_CHUNKS = {"RAG-0027", "RAG-0028", "RAG-0042"}

# Produk spesial yang harganya tidak disebut dalam angka nominal dan langsung diarahkan ke Admin WhatsApp
SPECIAL_CONFIRM_PRODUCTS: Dict[str, Dict[str, str]] = {
    "TRUE PINK": {
        "price_display": "Hubungi Admin (Harga Menyesuaikan)",
        "reason": (
            "Harga menyesuaikan (konfirmasi langsung ke Admin WhatsApp) karena aksesoris/printilan tambahan berasal dari customer, "
            "sedangkan Kalerose Florist hanya menyediakan bunga dan jasa rangkaiannya (arrangement)."
        ),
    },
    "BEAUTY PEACH": {
        "price_display": "Hubungi Admin (Harga Menyesuaikan)",
        "reason": (
            "Harga menyesuaikan (konfirmasi langsung ke Admin WhatsApp) karena aksesoris/printilan tambahan berasal dari customer, "
            "sedangkan Kalerose Florist hanya menyediakan bunga dan jasa rangkaiannya (arrangement)."
        ),
    },
    "ROYAL BASKET": {
        "price_display": "Hubungi Admin (By Request / Occasional)",
        "reason": (
            "Produk ini bersifat occasional (khusus acara tertentu) dan dipesan secara by request "
            "(umumnya untuk pemesanan lebih dari 5 rangkaian). Silakan hubungi Admin WhatsApp untuk konsultasi dan penyesuaian harga."
        ),
    },
    "BAG WITH CAKE": {
        "price_display": "Hubungi Admin (Harga Menyesuaikan Varian Tas & Cake)",
        "reason": (
            "Varian Bag With Cake di katalog merupakan satu produk yang sama dengan pilihan warna tas dan jenis kue (cake) yang berbeda. "
            "Silakan hubungi Admin WhatsApp untuk konfirmasi pilihan warna tas, jenis cake, dan penyesuaian harganya."
        ),
    },
}


def clean_text(text: str) -> str:
    """Hapus zero-width space (\u200b), BOM (\ufeff), dan rapikan spasi."""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def get_price_tier(price_idr: Optional[int]) -> str:
    if not price_idr or price_idr <= 0:
        return "custom_or_confirm"
    if price_idr <= 300_000:
        return "under_300k"
    if price_idr <= 600_000:
        return "300k_to_600k"
    if price_idr <= 1_000_000:
        return "600k_to_1m"
    return "above_1m"


def infer_metadata_from_edition(category: str, edition: str, prod_name: str) -> Dict[str, str]:
    ed_upper = edition.upper()
    name_upper = prod_name.upper()

    # Flower freshness
    if category == "Money Bouquet":
        freshness = "money"
    elif category == "Fresh Flower":
        freshness = "fresh"
    elif category == "Artificial Flower" or name_upper.startswith("AR_"):
        freshness = "artificial"
    else:
        freshness = "fresh_or_special"

    # Color theme & Occasions mapping
    color = "mixed"
    occasions = ["hadiah", "ulang tahun", "ucapan selamat"]
    character_indo = "Cocok untuk berbagai momen spesial."

    if "RED" in ed_upper or "RED" in name_upper or "CRIMSON" in name_upper or "SCARLET" in name_upper or "RUBY" in name_upper:
        color = "red"
        occasions = ["pacar", "pasangan", "istri", "romantis", "anniversary", "valentine", "ulang tahun", "lamaran"]
        character_indo = "Melambangkan cinta mendalam, gairah, dan keberanian. Sangat cocok untuk pacar, pasangan, anniversary, atau momen romantis."
    elif "PINK" in ed_upper or "PINK" in name_upper or "BLUSH" in name_upper or "ROSY" in name_upper or "FANTA" in name_upper:
        color = "pink"
        occasions = ["pacar", "pasangan", "ibu", "sahabat", "ulang tahun", "anniversary", "wisuda", "romantis", "kasih sayang"]
        character_indo = "Melambangkan kasih sayang yang lembut, kehangatan, manis, dan perhatian tulus. Cocok untuk pacar, sahabat, ibu, ulang tahun, atau wisuda."
    elif "SUNFLOWER" in ed_upper or "YELLOW" in ed_upper or "SUN" in name_upper or "YELLOW" in name_upper or "GOLDEN" in name_upper:
        color = "yellow"
        occasions = ["wisuda", "graduation", "sahabat", "teman", "ulang tahun", "semangat", "ucapan selamat"]
        character_indo = "Melambangkan optimisme, keceriaan, energi positif, dan persahabatan. Sangat populer untuk hadiah wisuda (graduation), sahabat, atau memberi semangat."
    elif "LILY" in ed_upper or "LILY" in name_upper:
        color = "white_pink_lily"
        occasions = ["ibu", "orang tua", "pasangan", "anniversary", "ulang tahun", "ucapan terima kasih", "elegan", "formal"]
        character_indo = "Bunga lily melambangkan kemurnian, ketenangan, harapan, dan keanggunan. Cocok untuk ibu, pasangan yang elegan, anniversary, atau apresiasi."
    elif "TULIP" in ed_upper or "TULIP" in name_upper:
        color = "tulip_pastel"
        occasions = ["pacar", "pasangan", "anniversary", "ulang tahun", "wisuda", "romantis", "elegan"]
        character_indo = "Bunga tulip melambangkan keanggunan yang tenang, awal yang baru, dan ketulusan perasaan. Cocok untuk pacar, pasangan, atau hadiah spesial yang berkelas."
    elif "PURPLE" in ed_upper or "LILAC" in name_upper or "VIOLET" in name_upper or "ORCHID" in name_upper or "AMETHYST" in name_upper:
        color = "purple"
        occasions = ["ibu", "orang tua", "dosen", "atasan", "ulang tahun", "wisuda", "anniversary", "apresiasi", "elegan"]
        character_indo = "Warna ungu melambangkan keanggunan, kemewahan, kekaguman, dan penghormatan mendalam. Cocok untuk ibu, orang yang dikagumi, wisuda, atau acara formal."
    elif "BLUE" in ed_upper or "BLUE" in name_upper or "SKY" in name_upper or "SEA" in name_upper:
        color = "blue"
        occasions = ["wisuda", "graduation", "pacar", "pria", "sahabat", "ulang tahun", "ketenangan"]
        character_indo = "Warna biru melambangkan ketenangan, kepercayaan, kesetiaan, dan kebijaksanaan. Cocok untuk wisuda, hadiah untuk pria maupun wanita, sahabat, atau pasangan."
    elif "WHITE" in ed_upper or "WHITE" in name_upper or "IVORY" in name_upper:
        color = "white"
        occasions = ["pernikahan", "wedding", "lamaran", "ibu", "simpati", "ucapan terima kasih", "anniversary", "formal"]
        character_indo = "Warna putih melambangkan ketulusan, kemurnian, kedamaian, dan awal yang baru. Cocok untuk pernikahan, lamaran, ibu, atau momen sakral."
    elif "PEACH" in ed_upper or "PEACH" in name_upper or "APRICOT" in name_upper:
        color = "peach"
        occasions = ["sahabat", "ibu", "pacar", "ucapan terima kasih", "ulang tahun", "wisuda", "apresiasi"]
        character_indo = "Warna peach melambangkan kehangatan, rasa syukur, kelembutan, dan ketulusan. Cocok untuk ucapan terima kasih, ulang tahun, wisuda, atau orang tersayang."
    elif "GREEN" in ed_upper or "GREEN" in name_upper or "FOREST" in name_upper or "SAGE" in name_upper or "MOSS" in name_upper:
        color = "green"
        occasions = ["sahabat", "orang tua", "ucapan sembuh", "get well soon", "ulang tahun", "wisuda", "natural"]
        character_indo = "Warna hijau melambangkan harmoni, kesegaran alam, pertumbuhan, dan keseimbangan. Cocok untuk pecinta nuansa natural, ucapan lekas sembuh, atau wisuda."
    elif "SOFT" in ed_upper:
        color = "soft_pastel"
        occasions = ["pacar", "sahabat", "ibu", "ulang tahun", "anniversary", "wisuda", "romantis"]
        character_indo = "Perpaduan warna pastel lembut yang melambangkan kehangatan emosional, kelembutan, dan kasih sayang yang menenangkan."
    elif "COLORFUL" in ed_upper:
        color = "colorful"
        occasions = ["wisuda", "graduation", "ulang tahun", "sahabat", "perayaan", "ucapan selamat"]
        character_indo = "Perpaduan warna cerah dan beragam yang melambangkan kebahagiaan, antusiasme, dan perayaan. Sangat cocok untuk wisuda dan ulang tahun."

    # Special Arrangements overrides/additions
    if "BLOOMBOX" in ed_upper:
        occasions = list(dict.fromkeys(occasions + ["anniversary", "ulang tahun", "hadiah meja", "grand opening", "pacar"]))
        character_indo += " Dirangkai dalam bloombox eksklusif yang rapi, tahan lama, dan praktis dipajang."
    elif "VAS" in ed_upper:
        occasions = list(dict.fromkeys(occasions + ["dekorasi rumah", "ibu", "orang tua", "ucapan selamat", "grand opening", "kantor"]))
        character_indo += " Dirangkai di dalam vas cantik yang elegan untuk dekorasi ruangan, hadiah ibu, atau relasi."
    elif "BAG & CAKE" in ed_upper:
        occasions = list(dict.fromkeys(["ulang tahun", "anniversary", "pacar", "sahabat", "kejutan", "surprise"] + occasions))
        character_indo = "Rangkaian bunga spesial berbentuk tas/keranjang atau dipadukan dengan kue (cake/teddy bag), sangat cocok untuk kejutan ulang tahun, anniversary, atau hadiah manis untuk pacar dan sahabat."
    elif "STANDING" in ed_upper:
        occasions = ["grand opening", "pernikahan", "wedding", "duka cita", "simpati", "acara resmi", "ucapan selamat"]
        character_indo = "Standing flower arrangement yang megah dan penuh penghormatan, cocok untuk acara pembukaan toko (grand opening), pernikahan, perayaan besar, maupun ucapan simpati/duka cita."
    elif category == "Money Bouquet":
        color = "money_gold"
        occasions = ["wisuda", "graduation", "ulang tahun", "anniversary", "pacar", "orang tua", "hadiah uang"]
        character_indo = "Buket uang (Money Bouquet) dengan bunga pemanis, kartu ucapan, dan jasa tukar uang baru. Sangat populer untuk hadiah wisuda, ulang tahun, dan anniversary."

    return {
        "flower_freshness": freshness,
        "color_theme": color,
        "occasions": ", ".join(occasions),
        "character_indo": character_indo,
    }


def build_policy_and_sop_chunks() -> List[Dict[str, Any]]:
    """
    Membangun chunk kebijakan katalog & SOP yang sudah difilter (hanya customer-facing)
    dan ditulis ulang dalam Bahasa Indonesia yang jelas.
    """
    chunks = [
        {
            "chunk_id": "KB-POL-001",
            "doc_type": "policy_faq",
            "category": "Layanan & Kebijakan",
            "sub_category": "Cara Pemesanan & Format Order",
            "product_name": "Panduan Cara Pemesanan (How to Order)",
            "price_idr": 0,
            "price_display": "Tidak Berlaku",
            "price_tier": "not_applicable",
            "color_theme": "all",
            "occasions": "pemesanan, cara pesan, format order, revisi",
            "flower_freshness": "all",
            "source_document": "Katalog Kalerose 2026 & SOP Admin Operasional",
            "text": (
                "Cara Pemesanan (How to Order) di Kalerose Florist:\n"
                "1. Pelanggan memilih produk melalui katalog atau berkonsultasi mengenai kebutuhan acara (occasion), preferensi bunga/warna, dan anggaran.\n"
                "2. Pemesanan dilanjutkan melalui WhatsApp resmi Kalerose Florist di nomor 0851-7414-0768.\n"
                "3. Pelanggan wajib mengisi format order yang diberikan oleh admin Kalerose dengan jelas dan lengkap (mencakup nama pemesan, nomor WhatsApp, nama produk/detail bunga, warna, isi kartu ucapan, tanggal & jam kebutuhan, serta alamat pengiriman atau jadwal pickup).\n"
                "4. Jika ada perubahan pada format order yang telah diisi, mohon segera mengonfirmasi kepada admin Kalerose.\n"
                "5. Kesalahan akibat pengisian format order yang kurang jelas berada di luar tanggung jawab Kalerose.\n"
                "6. Revisi setelah produk selesai dirangkai akan dikenakan biaya tambahan (kecuali jika kesalahan berasal dari pihak Kalerose)."
            ),
        },
        {
            "chunk_id": "KB-POL-002",
            "doc_type": "policy_faq",
            "category": "Layanan & Kebijakan",
            "sub_category": "Pembayaran & DP",
            "product_name": "Ketentuan Pembayaran (Payment & DP)",
            "price_idr": 0,
            "price_display": "DP Minimal 50% / Lunas",
            "price_tier": "not_applicable",
            "color_theme": "all",
            "occasions": "pembayaran, payment, transfer, dp, uang muka, invoice",
            "flower_freshness": "all",
            "source_document": "Katalog Kalerose 2026",
            "text": (
                "Ketentuan Pembayaran (Payment) Kalerose Florist:\n"
                "- Pembayaran dilakukan melalui transfer (atau QRIS/rekening resmi di WhatsApp) setelah invoice diberikan oleh admin.\n"
                "- Pelanggan dapat melakukan pembayaran secara penuh (lunas) atau menggunakan sistem DP (Down Payment) dengan minimal 50% dari total pembayaran.\n"
                "- Pesanan baru akan diproses setelah pembayaran dikonfirmasi."
            ),
        },
        {
            "chunk_id": "KB-POL-003",
            "doc_type": "policy_faq",
            "category": "Layanan & Kebijakan",
            "sub_category": "Pengiriman, Reschedule, & Refund",
            "product_name": "Ketentuan Pengiriman (Delivery), Pickup, Reschedule, dan Refund",
            "price_idr": 0,
            "price_display": "Tidak Berlaku",
            "price_tier": "not_applicable",
            "color_theme": "all",
            "occasions": "pengiriman, delivery, kurir, pickup, ambil di toko, reschedule, refund, batal",
            "flower_freshness": "all",
            "source_document": "Katalog Kalerose 2026 & SOP Admin Operasional",
            "text": (
                "Ketentuan Pengiriman (Delivery), Pickup, dan Perubahan Jadwal Kalerose Florist:\n"
                "- Sebelum pesanan dikirim, admin Kalerose akan mengirimkan konfirmasi foto produk kepada pelanggan. Pengiriman baru akan diproses setelah mendapat persetujuan customer.\n"
                "- Produk dapat diambil langsung di toko (pickup) atau dikirim menggunakan kurir online (motor/bike atau mobil/car).\n"
                "- Kerusakan atau keterlambatan yang terjadi selama perjalanan oleh kurir berada di luar tanggung jawab Kalerose.\n"
                "- Perubahan hari atau waktu pengiriman/pengambilan wajib dikonfirmasi ke admin Kalerose minimal H-1 hari (pada jam kerja).\n"
                "- Produk yang sudah dibayar tidak dapat di-refund (uangkan kembali), namun jadwalnya dapat di-reschedule minimal H-2 hari (pada jam kerja)."
            ),
        },
        {
            "chunk_id": "KB-POL-004",
            "doc_type": "policy_faq",
            "category": "Layanan & Kebijakan",
            "sub_category": "Urgent Order / Pesanan Dadakan",
            "product_name": "Ketentuan Urgent Order (Pesanan Mendadak / Hari yang Sama)",
            "price_idr": 0,
            "price_display": "Sesuai Custom Budget",
            "price_tier": "not_applicable",
            "color_theme": "all",
            "occasions": "urgent order, pesanan dadakan, cepat, hari ini, same day",
            "flower_freshness": "all",
            "source_document": "Katalog Kalerose 2026",
            "text": (
                "Ketentuan Urgent Order (Pesanan Dadakan / Cepat) di Kalerose Florist:\n"
                "- Untuk urgent order, bentuk rangkaian bunga dan warna tidak bisa mirip 100% menyerupai katalog karena jenis bunga, wrapping paper, dan pita menyesuaikan stok yang tersedia di toko saat itu.\n"
                "- Pelanggan hanya bisa melakukan custom berdasarkan budget (anggaran) dan nuansa warna yang diinginkan.\n"
                "- Pesanan urgent order akan langsung diproses setelah pelanggan menyelesaikan pembayaran.\n"
                "- Estimasi waktu pengerjaan untuk urgent order adalah kurang lebih 60 menit (1 jam) setelah pembayaran, tergantung pada ukuran (size) rangkaian."
            ),
        },
        {
            "chunk_id": "KB-POL-005",
            "doc_type": "addons_pricelist",
            "category": "Add-Ons",
            "sub_category": "Tambahan & Ukuran Buket",
            "product_name": "Daftar Harga Add-Ons & Pilihan Ukuran Buket (Bouquet Size)",
            "price_idr": 10000,
            "price_display": "Gratis s/d Rp85.000",
            "price_tier": "under_300k",
            "color_theme": "all",
            "occasions": "add-ons, tambahan, kartu ucapan, greeting card, boneka wisuda, coklat, balon, polaroid, ukuran buket, paperbag",
            "flower_freshness": "all",
            "source_document": "Katalog Kalerose 2026",
            "text": (
                "Pilihan Ukuran Buket (Bouquet Size) dan Daftar Harga Add-Ons Kalerose Florist:\n"
                "Pilihan Ukuran Buket: Cut Flower, Kale Mini, Kale Small, Kale Medium, dan Kale Large.\n\n"
                "Daftar Harga Add-Ons (Item Tambahan):\n"
                "- Greeting Card (Kartu Ucapan): Gratis (Free)\n"
                "- Paperbag: Gratis untuk minimal pembelian Rp250.000 (atau Rp10.000 untuk pembelian di bawah Rp250.000)\n"
                "- Butterfly (Hiasan Kupu-kupu): Rp10.000\n"
                "- Premium Gold Stick (Tusukan Kartu Emas): Rp15.000\n"
                "- Premium Photocard: Rp15.000\n"
                "- Premium Envelope (Amplop Premium): Rp25.000\n"
                "- Polaroid (Cetak Foto Polaroid): Rp30.000\n"
                "- Chocolate (Coklat): Rp30.000\n"
                "- Graduation Doll (Boneka Wisuda): Rp40.000\n"
                "- Transparent Balloon (Balon Transparan): Rp85.000"
            ),
        },
        {
            "chunk_id": "KB-POL-006",
            "doc_type": "policy_faq",
            "category": "Layanan & Kebijakan",
            "sub_category": "Kontak, Lokasi, & Creative Space No. 316",
            "product_name": "Informasi Kontak, Alamat Toko, Workshop, Event, dan Creative Space NO. 316",
            "price_idr": 0,
            "price_display": "Tidak Berlaku",
            "price_tier": "not_applicable",
            "color_theme": "all",
            "occasions": "alamat, lokasi, kontak, whatsapp, instagram, workshop, event, flower class, nongkrong, no 316",
            "flower_freshness": "all",
            "source_document": "Katalog Kalerose 2026 & SOP Operasional Kalerose No. 316",
            "text": (
                "Informasi Kontak, Lokasi Toko, dan Creative Space Kalerose Florist:\n"
                "- WhatsApp Resmi: 0851-7414-0768 (wa.me/6285174140768)\n"
                "- Instagram: @kaleroseflorist\n"
                "- Alamat Store di Katalog: Jalan Nias 126\n"
                "- Konsep Kalerose di NO. 316 ('More Than A Space' / 'Everyone Is Welcome'): Kalerose bukan hanya toko bunga, tetapi juga bagian dari creative space (dilengkapi garden & common area) yang terbuka dan nyaman untuk dikunjungi.\n"
                "- Pengunjung bebas datang untuk melihat-lihat bunga, bertanya-tanya, nongkrong, bekerja, meeting, berfoto/membuat konten, atau mengikuti kegiatan seperti Flower Workshop, Flower Class, dan event tahunan (Flower Party) tanpa wajib membeli.\n"
                "- Standar Layanan Pelanggan: Admin Kalerose menargetkan respons awal maksimal 5 menit selama jam kerja. Untuk permintaan custom khusus, komplain, atau diskusi detail, pelanggan akan dibantu dan dikoordinasikan langsung dengan admin/owner melalui WhatsApp."
            ),
        },
    ]
    return chunks


def parse_money_bouquet() -> List[Dict[str, Any]]:
    """Parsing 1_Catalogue_Money_Bouquet_Kalerose_2026.txt."""
    tiers = [
        ("1 - 20 Lembar", 280_000, "Rp280.000"),
        ("21 - 30 Lembar", 350_000, "Rp350.000"),
        ("31 - 50 Lembar", 440_000, "Rp440.000"),
        ("51 - 70 Lembar", 530_000, "Rp530.000"),
        ("71 - 90 Lembar", 700_000, "Rp700.000"),
        ("91 - 100 Lembar", 880_000, "Rp880.000"),
        ("> 100 Lembar", 0, "Hubungi Admin (Contact Us)"),
    ]
    chunks: List[Dict[str, Any]] = []

    # Summary chunk for Money Bouquet
    tier_lines = "\n".join([f"- Money Bouquet {label}: {pdisp}" for label, _, pdisp in tiers])
    chunks.append({
        "chunk_id": "KB-ED-MONEY",
        "doc_type": "edition_overview",
        "category": "Money Bouquet",
        "sub_category": "Money Bouquet Pricelist",
        "product_name": "Katalog Lengkap Money Bouquet (Buket Uang) Kalerose 2026",
        "price_idr": 280_000,
        "price_display": "Rp280.000 - Rp880.000 (jasa rangkai)",
        "price_tier": "under_300k",
        "color_theme": "money_gold",
        "occasions": "wisuda, graduation, ulang tahun, anniversary, pacar, orang tua, hadiah uang",
        "flower_freshness": "money",
        "source_document": "1_Catalogue_Money_Bouquet_Kalerose_2026.txt",
        "text": (
            "Katalog Money Bouquet (Buket Uang) Kalerose Florist 2026:\n"
            "Money bouquet juga tersedia dalam bentuk Bloombox Arrangements.\n"
            "Daftar Harga Jasa Rangkai Berdasarkan Jumlah Lembar Uang:\n"
            f"{tier_lines}\n\n"
            "Ketentuan Harga Money Bouquet:\n"
            "- Harga di atas SUDAH TERMASUK: bunga pemanis (baby breath / caspea / sejenisnya), greeting card (kartu ucapan), jasa tukar uang baru terupdate, serta garansi keamanan saat pengiriman dan penitipan.\n"
            "- Harga BELUM TERMASUK: nominal uang asli yang digunakan di dalam buket, dan biaya tambahan jika klien ingin menambah jenis bunga utama lainnya (seperti mawar/rose, gompie, dll.)."
        ),
    })

    for idx, (label, pidr, pdisp) in enumerate(tiers, 1):
        chunks.append({
            "chunk_id": f"KB-PROD-MB-{idx:02d}",
            "doc_type": "product",
            "category": "Money Bouquet",
            "sub_category": "Money Bouquet",
            "product_name": f"Money Bouquet ({label})",
            "price_idr": pidr,
            "price_display": pdisp,
            "price_tier": get_price_tier(pidr),
            "color_theme": "money_gold",
            "occasions": "wisuda, graduation, ulang tahun, anniversary, pacar, orang tua, hadiah uang",
            "flower_freshness": "money",
            "source_document": "1_Catalogue_Money_Bouquet_Kalerose_2026.txt",
            "text": (
                f"Produk: Money Bouquet ({label}) | Kategori: Money Bouquet (Buket Uang) | Harga Jasa: {pdisp}.\n"
                "Sudah termasuk: bunga pemanis (baby breath/caspea), greeting card gratis, jasa tukar uang baru, dan garansi keamanan pengiriman/penitipan. "
                "Belum termasuk nominal uang yang dirangkai dan tambahan bunga utama (seperti rose/gompie). Cocok untuk hadiah wisuda, ulang tahun, anniversary, atau kejutan spesial."
            ),
        })

    return chunks


def parse_edition_catalogue(
    filepath: Path,
    category: str,
    prefix: str,
    anomalies_log: List[Dict[str, Any]],
    duplicates_log: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Parsing file katalog berbasis EDITION (Fresh Flower, Artificial Flower, Special Arrangements).
    """
    raw = clean_text(filepath.read_text(encoding="utf-8"))
    lines = [line.strip() for line in filepath.read_text(encoding="utf-8").splitlines()]

    # Split sections by '=================================================='
    sections: List[Tuple[str, List[str]]] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("===="):
            # Look for title line
            title_lines = []
            i += 1
            while i < len(lines) and not lines[i].startswith("===="):
                if lines[i].strip():
                    title_lines.append(lines[i].strip())
                i += 1
            title = " ".join(title_lines)
            i += 1  # skip closing ====
            body_lines = []
            while i < len(lines) and not lines[i].startswith("===="):
                body_lines.append(lines[i])
                i += 1
            sections.append((title, body_lines))
        else:
            i += 1

    chunks: List[Dict[str, Any]] = []
    prod_counter = 0
    ed_counter = 0
    seen_in_file: Dict[str, int] = {}

    for title, body_lines in sections:
        if "CATALOGUE 2026" in title.upper():
            continue  # Header section already covered in policy_faq chunks

        ed_counter += 1
        edition_name = clean_text(title).title()
        philosophy_paragraphs: List[str] = []
        products: List[Tuple[str, Optional[int], str]] = []

        in_table = False
        for bline in body_lines:
            sline = clean_text(bline)
            if not sline:
                continue
            if sline.startswith("-----") or sline.upper().startswith("CONTACT") or sline.startswith("Instagram") or sline.startswith("WhatsApp") or sline.startswith("Store"):
                if sline.upper().startswith("CONTACT"):
                    break
                continue
            if sline.startswith("Produk") and "Harga" in sline:
                in_table = True
                continue
            if sline.startswith("Halaman lanjutan"):
                continue

            if in_table:
                # Match product name and price at end of line
                m = re.match(r"^(.+?)\s+([0-9][0-9\.]*|0|-|Contact Us)$", sline, re.IGNORECASE)
                if m:
                    pname = clean_text(m.group(1))
                    pname_upper = pname.upper()
                    praw = clean_text(m.group(2))
                    digits = re.sub(r"[^0-9]", "", praw)
                    special_cfg = SPECIAL_CONFIRM_PRODUCTS.get(pname_upper)

                    if special_cfg:
                        pidr = 0
                        pdisp = special_cfg["price_display"]
                        anomalies_log.append({
                            "source_document": filepath.name,
                            "edition": edition_name,
                            "product_name": pname,
                            "raw_price": praw,
                            "action": f"Set price_idr=0 dan price_display='{pdisp}' ({special_cfg['reason']})",
                        })
                    elif not digits or int(digits) == 0:
                        pidr = 0
                        pdisp = "Hubungi Admin (Harga Konfirmasi)"
                        anomalies_log.append({
                            "source_document": filepath.name,
                            "edition": edition_name,
                            "product_name": pname,
                            "raw_price": praw,
                            "action": "Set price_idr=0 dan price_display='Hubungi Admin (Harga Konfirmasi)'",
                        })
                    else:
                        pidr = int(digits)
                        pdisp = f"Rp{pidr:,}".replace(",", ".")

                    key = f"{edition_name}::{pname}"
                    seen_in_file[key] = seen_in_file.get(key, 0) + 1
                    if seen_in_file[key] > 1:
                        duplicates_log.append({
                            "source_document": filepath.name,
                            "edition": edition_name,
                            "product_name": pname,
                            "price_display": pdisp,
                            "occurrence": seen_in_file[key],
                            "action": "Digabungkan menjadi 1 produk (varian warna tas & jenis cake)" if pname_upper == "BAG WITH CAKE" else "Dicatat",
                        })
                        if pname_upper == "BAG WITH CAKE":
                            continue

                    products.append((pname, pidr, pdisp))
            else:
                philosophy_paragraphs.append(sline)

        philosophy_text = " ".join(philosophy_paragraphs)
        valid_prices = [p[1] for p in products if p[1] and p[1] > 0]
        min_p = min(valid_prices) if valid_prices else 0
        max_p = max(valid_prices) if valid_prices else 0
        range_disp = (
            f"Rp{min_p:,} - Rp{max_p:,}".replace(",", ".")
            if min_p and max_p
            else "Hubungi Admin"
        )

        meta_sample = infer_metadata_from_edition(category, edition_name, edition_name)

        # 1. Edition Overview Chunk
        prod_bullet_list = ", ".join([f"{pn} ({pd})" for pn, _, pd in products])
        chunks.append({
            "chunk_id": f"KB-ED-{prefix}-{ed_counter:02d}",
            "doc_type": "edition_overview",
            "category": category,
            "sub_category": edition_name,
            "product_name": f"Koleksi {category} - {edition_name}",
            "price_idr": min_p,
            "price_display": range_disp,
            "price_tier": get_price_tier(min_p),
            "color_theme": meta_sample["color_theme"],
            "occasions": meta_sample["occasions"],
            "flower_freshness": meta_sample["flower_freshness"],
            "source_document": filepath.name,
            "text": (
                f"Koleksi {category} — {edition_name} (Kalerose Florist 2026):\n"
                f"Rentang Harga: {range_disp} | Jenis Bunga: {meta_sample['flower_freshness']}.\n"
                f"Karakter & Makna: {meta_sample['character_indo']} {philosophy_text}\n"
                f"Cocok untuk acara/penerima: {meta_sample['occasions']}.\n"
                f"Daftar Produk ({len(products)} pilihan): {prod_bullet_list}."
            ),
        })

        # 2. Individual Product Chunks
        for pname, pidr, pdisp in products:
            prod_counter += 1
            pmeta = infer_metadata_from_edition(category, edition_name, pname)
            special_cfg = SPECIAL_CONFIRM_PRODUCTS.get(pname.upper())
            if special_cfg:
                product_text = (
                    f"Produk: {pname} | Kategori: {category} ({edition_name}) | Harga: {pdisp} | Jenis: {pmeta['flower_freshness']}.\n"
                    f"Ketentuan Khusus & Harga: {special_cfg['reason']}\n"
                    f"Makna & Kecocokan: {pmeta['character_indo']} "
                    f"Direkomendasikan untuk: {pmeta['occasions']}. "
                    "Tersedia gratis kartu ucapan (Greeting Card)."
                )
            else:
                product_text = (
                    f"Produk: {pname} | Kategori: {category} ({edition_name}) | Harga: {pdisp} | Jenis: {pmeta['flower_freshness']}.\n"
                    f"Makna & Kecocokan: {pmeta['character_indo']} "
                    f"Direkomendasikan untuk: {pmeta['occasions']}. "
                    "Tersedia gratis kartu ucapan (Greeting Card) dan gratis paperbag untuk pembelian minimal Rp250.000."
                )
            chunks.append({
                "chunk_id": f"KB-PROD-{prefix}-{prod_counter:03d}",
                "doc_type": "product",
                "category": category,
                "sub_category": edition_name,
                "product_name": pname,
                "price_idr": pidr or 0,
                "price_display": pdisp,
                "price_tier": get_price_tier(pidr),
                "color_theme": pmeta["color_theme"],
                "occasions": pmeta["occasions"],
                "flower_freshness": pmeta["flower_freshness"],
                "source_document": filepath.name,
                "text": product_text,
            })

    return chunks


def audit_sop_filtering() -> Dict[str, Any]:
    """Ringkas hasil filtering dari kalerose_rag_review_recommendations.csv."""
    csv_path = SOP_REVIEW_PATH
    excluded_internal = []
    excluded_sysprompt = []
    rewritten_into_policies = []

    with open(csv_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            cid = clean_text(r.get("\ufeffchunk_id") or r.get("chunk_id") or "")
            rec = r.get("recommended_access", "")
            if rec == "internal_only" or cid in MANUAL_INTERNAL_ONLY_OVERRIDES:
                excluded_internal.append(cid)
            elif cid in SYSTEM_PROMPT_ONLY_CHUNKS:
                excluded_sysprompt.append(cid)
            else:
                rewritten_into_policies.append(cid)

    return {
        "total_original_sop_chunks": 43,
        "hard_excluded_internal_chunks_count": len(excluded_internal),
        "hard_excluded_internal_chunk_ids": excluded_internal,
        "moved_to_system_prompt_count": len(excluded_sysprompt),
        "moved_to_system_prompt_chunk_ids": excluded_sysprompt,
        "consolidated_and_rewritten_source_chunk_ids": rewritten_into_policies,
    }


def _norm_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _load_handover_csv(filename: str) -> List[Dict[str, str]]:
    path = HANDOVER_DIR / filename
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def enrich_chunks_with_handover(all_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Memperkaya chunk Knowledge Base dengan dataset handover lokal (dataset/catalog_handover/):
    - product_master.csv -> product_id kanonik (KR-...), image_file, validation_status
    - product_attributes.csv -> arrangement_type, hint_flower, hint_occasion
    - product_knowledge.csv -> rag_status, price_validation_result
    """
    pm_rows = _load_handover_csv("product_master.csv")
    pa_rows = _load_handover_csv("product_attributes.csv")
    pk_rows = _load_handover_csv("product_knowledge.csv")

    pa_by_id = {r["product_id"]: r for r in pa_rows if r.get("product_id")}
    pk_by_id = {r["product_id"]: r for r in pk_rows if r.get("product_id")}

    cat_map = {
        "Fresh Flower": "FRESH",
        "Artificial Flower": "ARTIFICIAL",
        "Special Arrangements": "SPECIAL",
    }

    by_cat_name: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for r in pm_rows:
        sc = r.get("source_catalog", "")
        for col in ("name_std", "name_raw"):
            key = (sc, _norm_key(r.get(col, "")))
            if key[1]:
                by_cat_name.setdefault(key, []).append(r)

    used_ids = set()
    matched_products = 0
    rag_status_counts: Dict[str, int] = {}

    for chunk in all_chunks:
        # Default fields for uniform schema across all doc_types
        chunk.setdefault("product_id", "")
        chunk.setdefault("image_file", "")
        chunk.setdefault("rag_status", "ready")
        chunk.setdefault("price_validation_result", "")

        if chunk.get("doc_type") != "product" or chunk.get("category") == "Money Bouquet":
            continue

        sc = cat_map.get(chunk.get("category", ""), "")
        candidates = by_cat_name.get((sc, _norm_key(chunk.get("product_name", ""))), [])
        if not candidates:
            continue

        # Disambiguate duplicate names by unused product_id, price_idr, and collection
        unused = [c for c in candidates if c["product_id"] not in used_ids] or candidates
        chunk_price = int(chunk.get("price_idr") or 0)
        chunk_sub = _norm_key(chunk.get("sub_category", ""))

        def _score_candidate(cand: Dict[str, str]) -> Tuple[int, int]:
            cand_price = int(float(cand.get("price_idr") or 0))
            price_match = 1 if cand_price == chunk_price else 0
            cand_col = _norm_key(cand.get("collection", ""))
            col_match = 1 if cand_col and cand_col in chunk_sub else 0
            return (price_match, col_match)

        best = max(unused, key=_score_candidate)
        pid = best["product_id"]
        used_ids.add(pid)
        matched_products += 1

        pa = pa_by_id.get(pid, {})
        pk = pk_by_id.get(pid, {})

        chunk["product_id"] = pid
        chunk["image_file"] = best.get("image_file", "")
        chunk["rag_status"] = pk.get("rag_status") or "ready"
        chunk["price_validation_result"] = pk.get("price_validation_result", "")

        rag_status_counts[chunk["rag_status"]] = rag_status_counts.get(chunk["rag_status"], 0) + 1

        # Enrich occasions with handover hints if available
        extra_hints = [
            h.strip()
            for h in (pa.get("hint_occasion", ""), pa.get("hint_flower", ""), pa.get("arrangement_type", ""))
            if h and h.strip()
        ]
        if extra_hints:
            existing_occ = [o.strip() for o in chunk.get("occasions", "").split(",") if o.strip()]
            merged_occ = list(dict.fromkeys(existing_occ + extra_hints))
            chunk["occasions"] = ", ".join(merged_occ)

    return {
        "handover_dir_present": HANDOVER_DIR.exists(),
        "product_master_rows": len(pm_rows),
        "matched_products_with_canonical_id": matched_products,
        "matched_with_image_file": sum(1 for c in all_chunks if c.get("image_file")),
        "rag_status_distribution": rag_status_counts,
    }


def main() -> None:
    anomalies_log: List[Dict[str, Any]] = []
    duplicates_log: List[Dict[str, Any]] = []

    all_chunks: List[Dict[str, Any]] = []

    # 1. Policy & Rewritten Customer SOP chunks
    policy_chunks = build_policy_and_sop_chunks()
    all_chunks.extend(policy_chunks)

    # 2. Money Bouquet
    mb_chunks = parse_money_bouquet()
    all_chunks.extend(mb_chunks)

    # 3. Fresh Flower
    ff_chunks = parse_edition_catalogue(
        KATALOG_DIR / "2_Catalogue_Fresh_Flower_Kalerose_2026.txt",
        category="Fresh Flower",
        prefix="FF",
        anomalies_log=anomalies_log,
        duplicates_log=duplicates_log,
    )
    all_chunks.extend(ff_chunks)

    # 4. Artificial Flower
    af_chunks = parse_edition_catalogue(
        KATALOG_DIR / "3_Catalogue_Artificial_Flower_Kalerose_2026.txt",
        category="Artificial Flower",
        prefix="AF",
        anomalies_log=anomalies_log,
        duplicates_log=duplicates_log,
    )
    all_chunks.extend(af_chunks)

    # 5. Special Arrangements
    sa_chunks = parse_edition_catalogue(
        KATALOG_DIR / "4_Catalogue_Special_Arrangements_Kalerose_2026.txt",
        category="Special Arrangements",
        prefix="SA",
        anomalies_log=anomalies_log,
        duplicates_log=duplicates_log,
    )
    all_chunks.extend(sa_chunks)

    # 6. Enrich with local handover CSVs (product_id, image_file, rag_status, hints)
    handover_summary = enrich_chunks_with_handover(all_chunks)

    # Write clean JSONL
    with open(OUTPUT_KB_PATH, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    # Build preprocessing report
    sop_audit = audit_sop_filtering()
    doc_type_counts: Dict[str, int] = {}
    cat_counts: Dict[str, int] = {}
    for c in all_chunks:
        doc_type_counts[c["doc_type"]] = doc_type_counts.get(c["doc_type"], 0) + 1
        cat_counts[c["category"]] = cat_counts.get(c["category"], 0) + 1

    report = {
        "total_clean_kb_chunks": len(all_chunks),
        "by_doc_type": doc_type_counts,
        "by_category": cat_counts,
        "handover_enrichment_summary": handover_summary,
        "sop_filtering_summary": sop_audit,
        "price_anomalies_handled": anomalies_log,
        "duplicate_entries_detected": duplicates_log,
    }
    with open(OUTPUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(all_chunks)} chunks to {OUTPUT_KB_PATH}")
    print(f"By doc_type: {doc_type_counts}")
    print(f"By category: {cat_counts}")
    print(f"Price anomalies handled: {len(anomalies_log)}")
    print(f"Duplicate entries detected: {len(duplicates_log)}")


if __name__ == "__main__":
    main()
