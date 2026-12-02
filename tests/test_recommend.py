from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_anggaran_di_bawah_harga_termurah_memberi_harga_terdekat():
    r = client.post("/api/v1/recommend", json={"budget_max": 150000, "occasion": "wisuda"})
    data = r.json()
    assert r.status_code == 200
    assert data["match_type"] == "nearest_price"
    assert data["relaxed_filters"] == ["budget_max"]
    harga = [p["price_idr"] for p in data["results"]]
    assert harga == sorted(harga)


def test_hasil_sesuai_anggaran_dan_warna():
    r = client.post("/api/v1/recommend", json={"budget_max": 300000, "color": "pink"})
    data = r.json()
    assert r.status_code == 200
    assert data["match_type"] == "exact"
    assert data["results"]
    assert all(p["price_idr"] <= 300000 for p in data["results"])
    assert all("pink" in p["color_theme"].lower() for p in data["results"])


def test_limit_membatasi_jumlah_hasil():
    r = client.post("/api/v1/recommend", json={"budget_max": 300000, "limit": 3})
    assert r.status_code == 200
    assert r.json()["count"] == 3


def test_anggaran_bukan_angka_ditolak():
    r = client.post("/api/v1/recommend", json={"budget_max": "abc"})
    assert r.status_code == 422


def test_anggaran_kosong_ditolak():
    r = client.post("/api/v1/recommend", json={})
    assert r.status_code == 422
    assert "budget_max" in str(r.json()["details"])
    assert "'message'" not in r.json()["message"]