"""Helper data untuk halaman Dashboard dan galeri motif.

Fungsi murni tanpa Streamlit supaya bisa diuji langsung oleh tests.
"""

from pathlib import Path

import pandas as pd


def pilih_contoh(berkas: list[Path], jumlah: int = 6) -> list[Path]:
    """Pilih `jumlah` berkas tersebar merata dari daftar terurut."""
    kandidat = sorted(berkas)
    if jumlah <= 0 or not kandidat:
        return []
    if len(kandidat) <= jumlah:
        return kandidat
    langkah = len(kandidat) / jumlah
    return [kandidat[min(len(kandidat) - 1, int(i * langkah + langkah / 2))]
            for i in range(jumlah)]


def ringkas_pemakaian(log: pd.DataFrame) -> dict:
    """Ringkasan log prediksi untuk kartu Dashboard."""
    if log.empty:
        return {"total": 0, "dijawab": 0, "tidak_yakin": 0,
                "median_ms": 0.0, "rata_ms": 0.0, "distribusi": {}}
    label = log["label"].astype(str).str.strip().str.lower()
    tidak_yakin = int((label == "tidak yakin").sum())
    durasi = pd.to_numeric(log.get("durasi_ms"), errors="coerce").dropna()
    return {
        "total": int(len(log)),
        "dijawab": int(len(log) - tidak_yakin),
        "tidak_yakin": tidak_yakin,
        "median_ms": float(durasi.median()) if len(durasi) else 0.0,
        "rata_ms": float(durasi.mean()) if len(durasi) else 0.0,
        "distribusi": {k: int(v) for k, v in label.value_counts().items()},
    }
