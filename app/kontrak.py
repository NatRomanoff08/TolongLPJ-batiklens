"""Kontrak data aplikasi: peringatan non-kain dan log prediksi. Tanpa Streamlit, supaya bisa dites."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# sama persis dengan notebooks/01_data_clean_baseline.ipynb langkah 2.8 (fitur_periksa, AMBANG_PUTIH)
AMBANG_PUTIH = 0.45

KOLOM_LOG = ["waktu", "hash_foto", "label", "keyakinan", "top3", "versi_model", "durasi_ms",
             "peringatan_non_kain"]


def rasio_latar_putih(im: Image.Image) -> float:
    """Fraksi piksel dengan rata-rata RGB > 240, setelah diperkecil ke 96x96 LANCZOS."""
    arr = np.asarray(im.convert("RGB").resize((96, 96), Image.Resampling.LANCZOS),
                     dtype=np.float32)
    return float((arr.mean(axis=2) > 240).mean())


def mungkin_bukan_kain(im: Image.Image) -> bool:
    return rasio_latar_putih(im) > AMBANG_PUTIH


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
