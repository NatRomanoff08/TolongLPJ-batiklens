"""Cek logika kontrak tanpa Streamlit: input, gerbang non-kain, keputusan."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.kontrak import (AMBANG_KEMIRIPAN, AMBANG_YAKIN, kemiripan_maksimum,
                         putuskan, validasi)

# Input: batas ukuran, sisi, kecerahan, dan foto polos.
assert validasi(224, 5 * 1024 * 1024, 120, 40) == []
assert any("melebihi batas" in a for a in validasi(224, 5 * 1024 * 1024 + 1, 120, 40))
assert any("Sisi terpendek" in a for a in validasi(223, 1000, 120, 40))
assert any("terlalu gelap" in a for a in validasi(500, 1000, 20, 40))
assert any("nyaris polos" in a for a in validasi(500, 1000, 120, 5))

# Kemiripan cosine: vektor ortogonal -> 0, searah -> 1, berlawanan -> 0.
assert abs(kemiripan_maksimum([1, 0], [[0, 1], [1, 0]]) - 1) < 1e-9
assert abs(kemiripan_maksimum([1, 0], [[0, 1], [-1, 0]])) < 1e-9

# Selfie: keyakinan model bisa saja 0,388 (Parang), tetap ditolak gerbang kain.
assert putuskan("parang", 0.388, 0.233) == ("tidak_dikenali", "tidak yakin")
assert putuskan("parang", 0.997, 0.339) == ("tidak_dikenali", "tidak yakin")
assert putuskan("parang", 0.997, AMBANG_KEMIRIPAN) == ("yakin", "parang")
assert putuskan("tambal", 0.550, 0.700) == ("tidak_yakin", "tidak yakin")
assert putuskan("megamendung", 0.999, 0.780) == ("yakin", "megamendung")
assert putuskan("tambal", AMBANG_YAKIN, 0.500) == ("yakin", "tambal")

print("Semua cek kontrak lolos.")
