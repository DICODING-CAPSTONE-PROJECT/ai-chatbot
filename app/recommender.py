"""
Rekomendasi produk berbasis aturan untuk quiz di web.
Ini bukan model terlatih: produk disaring dan diurutkan dengan aturan tetap.
"""

from typing import Any, Dict, List, Optional


def harga(rec: Dict[str, Any]) -> int:
    """Mengambil harga sebagai angka. Produk tanpa harga tetap menghasilkan 0."""
    try:
        return int(rec.get("price_idr") or 0)
    except (TypeError, ValueError):
        return 0


def recommend_products(
    records: List[Dict[str, Any]],
    budget_max: int,
    occasion: Optional[str] = None,
    color: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = 5,
) -> Dict[str, Any]:
    occasion = (occasion or "").strip().lower()
    color = (color or "").strip().lower()
    category = (category or "").strip().lower()

    produk = [r for r in records if r.get("doc_type") == "product" and harga(r) > 0]

    def cocok_warna(r: Dict[str, Any]) -> bool:
        return not color or color in str(r.get("color_theme", "")).lower()

    def cocok_kategori(r: Dict[str, Any]) -> bool:
        gabungan = f"{r.get('category', '')} {r.get('sub_category', '')}".lower()
        return not category or category in gabungan

    def cocok_acara(r: Dict[str, Any]) -> bool:
        return bool(occasion) and occasion in str(r.get("occasions", "")).lower()

    def saring(pakai_warna: bool, pakai_kategori: bool) -> List[Dict[str, Any]]:
        return [
            r for r in produk
            if harga(r) <= budget_max
            and (not pakai_warna or cocok_warna(r))
            and (not pakai_kategori or cocok_kategori(r))
        ]

    # Anggaran tidak pernah dilonggarkan lebih dulu: yang dilepas warna, lalu kategori.
    match_type = "exact"
    dilonggarkan: List[str] = []
    hasil = saring(True, True)
    if not hasil and color:
        hasil = saring(False, True)
        match_type = "relaxed"
        dilonggarkan.append("color")
    if not hasil and category:
        hasil = saring(False, False)
        match_type = "relaxed"
        dilonggarkan.append("category")

    if hasil:
        # Acara yang cocok didahulukan, lalu harga yang paling dekat dengan anggaran.
        hasil.sort(key=lambda r: (not cocok_acara(r), -harga(r)))
    else:
        # Tidak ada produk dalam anggaran: tampilkan yang harganya paling dekat.
        kandidat = [r for r in produk if cocok_warna(r) and cocok_kategori(r)] or produk
        hasil = sorted(kandidat, key=harga)
        match_type = "nearest_price"
        dilonggarkan = ["budget_max"]

    pesan = {
        "exact": "Berikut produk yang sesuai dengan pilihan Kakak.",
        "relaxed": "Belum ada produk yang cocok dengan semua pilihan, jadi sebagian pilihan kami longgarkan.",
        "nearest_price": "Belum ada produk dalam anggaran tersebut. Berikut produk dengan harga terdekat.",
    }[match_type]

    return {
        "match_type": match_type,
        "message": pesan,
        "relaxed_filters": dilonggarkan,
        "count": len(hasil[:limit]),
        "results": [
            {
                "product_id": str(r.get("product_id", "")),
                "product_name": str(r.get("product_name", "")),
                "category": str(r.get("category", "")),
                "sub_category": str(r.get("sub_category", "")),
                "price_idr": harga(r),
                "price_display": str(r.get("price_display", "")),
                "color_theme": str(r.get("color_theme", "")),
                "image_file": str(r.get("image_file", "")),
                "occasion_match": cocok_acara(r),
            }
            for r in hasil[:limit]
        ],
    }