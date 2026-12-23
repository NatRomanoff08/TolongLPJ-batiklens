"""Cek mandiri Checkpoint 2: pastikan angka di README sama dengan keluaran notebook."""
from pathlib import Path

import joblib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"

tabel = pd.read_csv(P / "model_table_v2.csv")
kartu = json.loads((ROOT / "models" / "model_card_v2.json").read_text(encoding="utf-8"))
split = pd.read_csv(P / "split.csv")

# 1. jumlah foto per split sama dengan yang dilaporkan
n = split["split"].value_counts().to_dict()
assert n == {"train": 192, "val": 38, "test": 39}, n

# 2. baseline dan model terbaik ada di tabel, terpilih yang tertinggi
assert len(tabel) == 5, len(tabel)
assert tabel.iloc[0]["terpilih"] == "ya"
assert tabel.iloc[0]["kandidat"].startswith("K4")
assert abs(tabel.iloc[0]["cv_macro_f1"] - 0.6758) < 0.001, tabel.iloc[0]["cv_macro_f1"]
assert abs(tabel.iloc[0]["cv_f1_std"] - 0.0784) < 0.001, tabel.iloc[0]["cv_f1_std"]
assert abs(tabel.iloc[0]["cv_akurasi"] - 0.6874) < 0.001, tabel.iloc[0]["cv_akurasi"]

# 3. model card konsisten dengan tabel dan memuat ketidakpastian
uji = kartu["metrik_uji"]
assert abs(uji["macro_f1"] - 0.8237) < 0.001, uji
assert abs(uji["macro_f1"] - tabel.iloc[0]["uji_macro_f1"]) < 0.001
assert abs(kartu["metrik_cv"][tabel.iloc[0]["kandidat"]]["macro_f1"] - 0.6758) < 0.001
assert kartu["jumlah_foto"] == {"train": 192, "val": 38, "test": 39}
assert abs(uji["macro_f1_ci95"][0] - 0.6824) < 0.001, uji["macro_f1_ci95"]
assert abs(uji["macro_f1_ci95"][1] - 0.9253) < 0.001, uji["macro_f1_ci95"]
assert abs(uji["akurasi_ci95"][0] - 0.6733) < 0.001, uji["akurasi_ci95"]
assert abs(uji["akurasi_ci95"][1] - 0.9102) < 0.001, uji["akurasi_ci95"]

# 4. artefak model bisa dimuat, kelas dan gerbang kemiripan lengkap
bundle = joblib.load(ROOT / "models" / "batiklens_v2.joblib")
assert sorted(bundle["classes"]) == sorted(["parang", "tambal", "ceplok", "megamendung",
                                            "sidomukti", "kawung"])
assert bundle["threshold"] == 0.60
assert bundle["feature"] == "mobilenet"
assert bundle["ood_threshold"] == 0.34
assert bundle["centroids"].shape == (6, 1280)
assert np.isfinite(bundle["centroids"]).all()

# gerbang 0,34 tidak menolak satu pun foto dataset (min 0,348)
df = split[split["motif"].isin(bundle["classes"])].reset_index(drop=True)
X = np.load(P / "features_v2.npz")["mnv"]
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
sim = (Xn @ bundle["centroids"].T).max(axis=1)
assert len(df) == len(sim) == 269, (len(df), len(sim))
assert sim.min() >= bundle["ood_threshold"], sim.min()
assert int((sim < bundle["ood_threshold"]).sum()) == 0

# 5. sepuluh kesalahan validasi ada, dan semuanya benar-benar salah
salah = pd.read_csv(P / "kesalahan_validasi.csv")
assert len(salah) == 10, len(salah)
assert (salah["asli"] != salah["prediksi"]).all()
assert int((salah["keyakinan"] >= 0.60).sum()) == 5

# 6. split tidak bocor: satu grup hanya di satu split
per_grup = split.groupby("group_id")["split"].nunique()
assert per_grup.max() == 1, "ada grup di dua split"

# 7. README, catatan, dan poster memuat angka yang sama
readme = (ROOT / "README.md").read_text(encoding="utf-8")
for teks in ["0,676 ± 0,078", "0,687 ± 0,087", "0,824", "0,682–0,925",
             "0,673–0,910", "0,34", "0,393", "(269, 15)", "(983, 3)"]:
    assert teks in readme, f"README tidak memuat {teks}"

for nama in ["catatan_checkpoint2.html", "poster.html"]:
    berkas = ROOT / "reports" / nama
    assert berkas.is_file(), f"{nama} belum ada"
    isi = berkas.read_text(encoding="utf-8")
    for teks in ["0,676", "0,078", "0,824", "0,682", "0,925"]:
        assert teks in isi, f"{nama} tidak memuat {teks}"

# 8. confusion matrix uji konsisten dengan model card dan recall per motif
cm = pd.read_csv(P / "confusion_uji.csv", index_col=0)
assert list(cm.index) == list(cm.columns)
assert int(cm.to_numpy().sum()) == 39
assert list(cm.sum(axis=1)) == [7, 7, 6, 7, 6, 6]
for motif, recall in kartu["recall_uji_per_motif"].items():
    assert abs(cm.loc[motif, motif] / cm.loc[motif].sum() - recall) < 0.001, motif

# 9. aplikasi punya 3 halaman dan helper galeri/ringkasan sudah ada
app_src = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
for teks in ["MENU_DASHBOARD", "MENU_KENALI", "MENU_ENSIKLOPEDIA",
             "def render_dashboard", "def render_kenali", "def render_ensiklopedia",
             "def galeri_motif", "light-dark("]:
    assert teks in app_src, f"streamlit_app.py tidak memuat {teks}"
config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
for teks in ["[theme.light]", "[theme.dark]"]:
    assert teks in config, f"config.toml tidak memuat {teks}"

import sys
sys.path.insert(0, str(ROOT))
from app.konten import pilih_contoh, ringkas_pemakaian

berkas = [ROOT / f"{i}.jpg" for i in range(10)]
pilihan = pilih_contoh(berkas, 4)
assert len(pilihan) == 4 and len(set(pilihan)) == 4 and all(p in berkas for p in pilihan)
assert pilih_contoh(berkas[:2], 4) == berkas[:2]
kosong = pd.DataFrame(columns=["label", "durasi_ms"])
assert ringkas_pemakaian(kosong)["total"] == 0
log = pd.DataFrame({"label": ["parang", "tidak yakin", "parang"], "durasi_ms": [100, 200, 300]})
r = ringkas_pemakaian(log)
assert (r["total"], r["dijawab"], r["tidak_yakin"], r["median_ms"]) == (3, 2, 1, 200.0), r

print("Semua cek lolos.")
print(f"train/val/test = {n} | model terpilih = {tabel.iloc[0]['kandidat']}")
print(f"CV macro F1 = {tabel.iloc[0]['cv_macro_f1']:.3f} | uji = {uji['macro_f1']:.3f}")
