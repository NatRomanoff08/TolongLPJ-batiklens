"""Kontrak data aplikasi: validasi input, gerbang kain, keputusan, dan log prediksi.

Tanpa Streamlit, supaya bisa diuji tanpa menjalankan aplikasi.
"""

from datetime import datetime
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MAX_MB = 5
MIN_SIDE = 224
AMBANG_YAKIN = 0.60
AMBANG_KEMIRIPAN = 0.34
# sama persis dengan notebooks/01_data_clean_baseline.ipynb langkah 2.8 (fitur_periksa, AMBANG_PUTIH)
AMBANG_PUTIH = 0.45

KOLOM_LOG = ["waktu", "hash_foto", "label", "keyakinan", "top3", "versi_model", "durasi_ms",
             "peringatan_non_kain"]


def validasi(sisi_terpendek: int, nbytes: int,
             rerata_kecerahan: float, simpangan_kecerahan: float) -> list[str]:
    """Kembalikan daftar alasan penolakan; daftar kosong berarti input lolos."""
    masalah: list[str] = []
    if nbytes > MAX_MB * 1024 * 1024:
        masalah.append(f"Ukuran file {nbytes / 1e6:.1f} MB melebihi batas {MAX_MB} MB.")
    if sisi_terpendek < MIN_SIDE:
        masalah.append(
            f"Sisi terpendek {sisi_terpendek} px, minimal {MIN_SIDE} px. "
            "Coba foto dari jarak lebih dekat."
        )
    if rerata_kecerahan < 35:
        masalah.append(
            "Foto terlalu gelap. Coba di tempat lebih terang atau buka tutup kamera."
        )
    elif simpangan_kecerahan < 12:
        masalah.append(
            "Foto nyaris polos, tidak tampak motif. Dekatkan kamera ke kain."
        )
    return masalah


def rasio_latar_putih(im: Image.Image) -> float:
    """Fraksi piksel dengan rata-rata RGB > 240, setelah diperkecil ke 96x96 LANCZOS."""
    arr = np.asarray(im.convert("RGB").resize((96, 96), Image.Resampling.LANCZOS),
                     dtype=np.float32)
    return float((arr.mean(axis=2) > 240).mean())


def mungkin_bukan_kain(im: Image.Image) -> bool:
    return rasio_latar_putih(im) > AMBANG_PUTIH


def kemiripan_maksimum(fitur: list[float], centroids: list[list[float]]) -> float:
    """Cosine similarity tertinggi antara fitur gambar dan centroid kelas."""
    norm_fitur = sqrt(sum(float(x) * float(x) for x in fitur))
    if norm_fitur == 0 or not centroids:
        return 0.0
    terbaik = 0.0
    for centroid in centroids:
        norm_c = sqrt(sum(float(x) * float(x) for x in centroid))
        if norm_c == 0:
            continue
        skor = sum(float(a) * float(b) for a, b in zip(fitur, centroid))
        skor /= norm_fitur * norm_c
        if skor > terbaik:
            terbaik = skor
    return terbaik


def putuskan(label: str, keyakinan: float, kemiripan: float, *,
             ambang_yakin: float = AMBANG_YAKIN,
             ambang_kemiripan: float = AMBANG_KEMIRIPAN) -> tuple[str, str]:
    """Kembalikan (status, label_keluar).

    status: ``yakin`` | ``tidak_yakin`` | ``tidak_dikenali``.
    Foto yang kemiripan kainnya rendah ditolak lebih dulu, sebelum ambang
    keyakinan, supaya selfie atau tangkapan layar tidak dilabeli motif.
    """
    if kemiripan < ambang_kemiripan:
        return "tidak_dikenali", "tidak yakin"
    if keyakinan < ambang_yakin:
        return "tidak_yakin", "tidak yakin"
    return "yakin", label


def catat_log(path: Path, hash_foto, label, keyakinan, top3, versi, durasi, peringatan_non_kain):
    # log dari versi lama punya kolom lebih sedikit: tulis ulang sekali dengan kolom baru, baris lama tetap ada
    if path.is_file() and pd.read_csv(path, nrows=0).columns.tolist() != KOLOM_LOG:
        pd.read_csv(path).reindex(columns=KOLOM_LOG).to_csv(path, index=False)
    baris = pd.DataFrame([{
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "hash_foto": hash_foto,
        "label": label,
        "keyakinan": round(float(keyakinan), 4),
        "top3": "|".join(f"{k}:{v:.3f}" for k, v in top3),
        "versi_model": versi,
        "durasi_ms": int(durasi * 1000),
        "peringatan_non_kain": bool(peringatan_non_kain),
    }], columns=KOLOM_LOG)
    baris.to_csv(path, mode="a", header=not path.is_file(), index=False)
