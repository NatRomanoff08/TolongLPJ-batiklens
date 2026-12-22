"""Tes kontrak aplikasi. Jalankan: pytest tests/test_kontrak.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.kontrak import KOLOM_LOG, catat_log, mungkin_bukan_kain, rasio_latar_putih  # noqa: E402


def test_gambar_putih_polos_terdeteksi_bukan_kain():
    im = Image.new("RGB", (300, 300), (255, 255, 255))
    assert rasio_latar_putih(im) == 1.0
    assert mungkin_bukan_kain(im)


def test_gambar_bermotif_warna_warni_bukan_peringatan():
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 256, (300, 300, 3), dtype=np.uint8))
    assert not mungkin_bukan_kain(im)


def test_batas_ambang_45_persen():
    # 96x96 tidak diresample; 43 baris putih = 44,8%, 44 baris = 45,8%
    def gambar(n_baris_putih):
        arr = np.zeros((96, 96, 3), dtype=np.uint8)
        arr[:n_baris_putih] = 255
        return Image.fromarray(arr)

    assert not mungkin_bukan_kain(gambar(43))
    assert mungkin_bukan_kain(gambar(44))


def test_log_punya_kolom_peringatan(tmp_path):
    log = tmp_path / "prediction_log.csv"
    catat_log(log, "abc", "parang", 0.9, [("parang", 0.9)], "v2", 0.05, True)
    catat_log(log, "def", "tidak yakin", 0.4, [("ceplok", 0.4)], "v2", 0.05, False)
    df = pd.read_csv(log)
    assert df.columns.tolist() == KOLOM_LOG
    assert df["peringatan_non_kain"].tolist() == [True, False]


def test_log_lama_dimigrasi_tanpa_kehilangan_baris(tmp_path):
    log = tmp_path / "prediction_log.csv"
    pd.DataFrame([{k: "x" for k in KOLOM_LOG[:-1]}]).to_csv(log, index=False)
    catat_log(log, "abc", "parang", 0.9, [("parang", 0.9)], "v2", 0.05, False)
    df = pd.read_csv(log)
    assert df.columns.tolist() == KOLOM_LOG
    assert len(df) == 2
