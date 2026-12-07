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
assert abs(tabel.iloc[0]["cv_macro_f1"] - 0.680) < 0.001, tabel.iloc[0]["cv_macro_f1"]

# 3. model card konsisten dengan tabel
assert abs(kartu["metrik_uji"]["macro_f1"] - 0.824) < 0.001, kartu["metrik_uji"]
assert abs(kartu["metrik_cv"][tabel.iloc[0]["kandidat"]]["macro_f1"] - 0.680) < 0.001
assert kartu["jumlah_foto"] == {"train": 192, "val": 38, "test": 39}

# 4. artefak model bisa dimuat dan kelasnya lengkap
bundle = joblib.load(ROOT / "models" / "batiklens_v2.joblib")
assert sorted(bundle["classes"]) == sorted(["parang", "tambal", "ceplok", "megamendung",
                                            "sidomukti", "kawung"])
assert bundle["threshold"] == 0.60
assert bundle["feature"] == "mobilenet"

# 5. sepuluh kesalahan validasi ada, dan semuanya benar-benar salah
salah = pd.read_csv(P / "kesalahan_validasi.csv")
assert len(salah) == 10, len(salah)
assert (salah["asli"] != salah["prediksi"]).all()

# 6. split tidak bocor: satu grup hanya di satu split
per_grup = split.groupby("group_id")["split"].nunique()
assert per_grup.max() == 1, "ada grup di dua split"

# 7. README memuat angka yang sama
readme = (ROOT / "README.md").read_text(encoding="utf-8")
for teks in ["0,680 ± 0,073", "0,824", "0,393", "(269, 15)", "(983, 3)"]:
    assert teks in readme, f"README tidak memuat {teks}"

print("Semua cek lolos.")
print(f"train/val/test = {n} | model terpilih = {tabel.iloc[0]['kandidat']}")
print(f"CV macro F1 = {tabel.iloc[0]['cv_macro_f1']:.3f} | uji = {kartu['metrik_uji']['macro_f1']}")
