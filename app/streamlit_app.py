"""BatikLens — aplikasi Streamlit untuk demo pameran.

Jalankan:  streamlit run app/streamlit_app.py
Butuh:     models/batiklens_v2.joblib  dan  models/mobilenet_v2_imagenet.pth
Tidak butuh internet setelah kedua berkas itu ada.
"""

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "batiklens_v2.joblib"
WEIGHTS_PATH = ROOT / "models" / "mobilenet_v2_imagenet.pth"
CARD_PATH = ROOT / "models" / "model_card_v2.json"
LOG_PATH = ROOT / "prediction_log.csv"

MAX_MB = 5
MIN_SIDE = 224
AMBANG = 0.60

INFO = {
    "parang": "Parang — garis miring menyerupai huruf S yang berulang. Dahulu termasuk motif "
              "larangan keraton dan lazim dipakai untuk kain pusaka.",
    "tambal": "Tambal — susunan potongan motif berbeda dalam satu kain, melambangkan "
              "kehidupan yang saling menambal.",
    "ceplok": "Ceplok — motif geometris simetris berulang, biasanya berpusat pada satu titik.",
    "megamendung": "Megamendung — awan bergelombang bergradasi biru, khas Cirebon.",
    "sidomukti": "Sidomukti — dipakai dalam upacara pernikahan Jawa, bermakna harapan "
                 "kehidupan yang baik dan mulia.",
    "kawung": "Kawung — empat bulatan lonjong mengelilingi satu titik, salah satu motif "
              "tertua di Jawa.",
}


@st.cache_resource(show_spinner=False)
def load_model():
    import joblib

    if not MODEL_PATH.is_file():
        st.error(
            f"Model belum ada di `{MODEL_PATH.relative_to(ROOT)}`. "
            "Jalankan `notebooks/02_model_error_prototype.ipynb` lebih dulu."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_backbone():
    from torchvision.models import mobilenet_v2

    if not WEIGHTS_PATH.is_file():
        st.error(
            f"Bobot backbone belum ada di `{WEIGHTS_PATH.relative_to(ROOT)}`. "
            "Jalankan `notebooks/02_model_error_prototype.ipynb` lebih dulu."
        )
        st.stop()
    net = mobilenet_v2(weights=None).features.eval()
    net.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    with torch.inference_mode():  # pemanasan, supaya durasi yang ditampilkan hanya inferensi
        net(torch.zeros(1, 3, 224, 224))
    return net


def mobilenet_features(im: Image.Image) -> np.ndarray:
    from torchvision.models import MobileNet_V2_Weights

    net = load_backbone()
    tensor = MobileNet_V2_Weights.DEFAULT.transforms()(im.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        f = net(tensor)
        f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
    return f.numpy().astype(np.float32)


def validasi(im: Image.Image, nbytes: int) -> list[str]:
    """Kontrak input dari proposal. Mengembalikan daftar alasan penolakan."""
    masalah = []
    if nbytes > MAX_MB * 1024 * 1024:
        masalah.append(f"Ukuran file {nbytes / 1e6:.1f} MB melebihi batas {MAX_MB} MB.")
    if min(im.size) < MIN_SIDE:
        masalah.append(
            f"Sisi terpendek {min(im.size)} px, minimal {MIN_SIDE} px. "
            "Coba foto dari jarak lebih dekat."
        )
    abu = np.asarray(im.convert("L"), dtype=np.float32)
    if abu.mean() < 35:
        masalah.append("Foto terlalu gelap. Coba di tempat lebih terang atau buka tutup kamera.")
    elif abu.std() < 12:
        masalah.append("Foto nyaris polos, tidak tampak motif. Dekatkan kamera ke kain.")
    return masalah


def catat_log(hash_foto, label, keyakinan, top3, versi, durasi):
    baris = pd.DataFrame([{
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "hash_foto": hash_foto,
        "label": label,
        "keyakinan": round(float(keyakinan), 4),
        "top3": "|".join(f"{k}:{v:.3f}" for k, v in top3),
        "versi_model": versi,
        "durasi_ms": int(durasi * 1000),
    }])
    baris.to_csv(LOG_PATH, mode="a", header=not LOG_PATH.is_file(), index=False)


st.set_page_config(page_title="BatikLens", page_icon="🧵", layout="centered")

st.title("BatikLens")
st.caption("Tebak motif batik dari satu foto kain. 6 motif: Parang, Tambal, Ceplok, "
           "Megamendung, Sidomukti, Kawung.")

bundle = load_model()
versi = bundle.get("version", "v2")

with st.sidebar:
    st.subheader("Tentang")
    st.write(
        "Aplikasi ini hanya mengenal 6 motif. Motif lain akan dijawab salah atau "
        '"tidak yakin".'
    )
    st.write("Jika keyakinan di bawah 60%, program tidak memaksa menjawab.")
    st.divider()
    st.write(f"Versi model: `{versi}`")
    if CARD_PATH.is_file():
        kartu = json.loads(CARD_PATH.read_text(encoding="utf-8"))
        m = kartu.get("metrik_uji", {})
        st.write(f"Macro F1 uji: {m.get('macro_f1', '-')}")
        st.write(f"Coverage: {m.get('coverage', '-')}")
    st.divider()
    st.write("Foto pengunjung tidak disimpan. Hanya hash-nya yang dicatat untuk menghitung "
             "coverage.")

tab_kamera, tab_unggah = st.tabs(["Kamera", "Unggah foto"])

sumber = None
with tab_kamera:
    foto_kamera = st.camera_input("Ambil foto kain", key="cam")
    if foto_kamera is not None:
        sumber = foto_kamera

with tab_unggah:
    foto_unggah = st.file_uploader("Pilih foto (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if foto_unggah is not None:
        sumber = foto_unggah

if sumber is None:
    st.info("Ambil foto lewat kamera atau unggah berkas untuk mulai.")
    st.stop()

data = sumber.getvalue()
try:
    im = Image.open(sumber)
    im.load()
except Exception:
    st.error("Berkas ini tidak bisa dibaca sebagai gambar. Coba JPG atau PNG lain.")
    st.stop()

alasan = validasi(im, len(data))
if alasan:
    for a in alasan:
        st.error(a)
    st.stop()

t0 = time.perf_counter()
fitur = mobilenet_features(im)
proba = bundle["pipeline"].predict_proba(fitur)[0]
kelas = list(bundle["pipeline"].classes_)
durasi = time.perf_counter() - t0

if "warm" not in st.session_state:
    # prediksi pertama sudah terpakai untuk memanaskan cache; tampilkan pesan jujur
    st.session_state["warm"] = True
    durasi_catatan = "pertama kali (model baru dimuat)"
else:
    durasi_catatan = f"{durasi * 1000:.0f} ms"

urut = np.argsort(-proba)
top3 = [(kelas[i], float(proba[i])) for i in urut[:3]]
label, keyakinan = top3[0]

hash_foto = hashlib.sha256(data).hexdigest()[:16]

kol_kiri, kol_kanan = st.columns([1, 1])
with kol_kiri:
    st.image(im, caption="Foto yang dianalisis", use_container_width=True)

with kol_kanan:
    if keyakinan < AMBANG:
        st.warning("Tidak yakin")
        st.write(
            f"Keyakinan tertinggi hanya {keyakinan:.0%}, di bawah ambang {AMBANG:.0%}. "
            "Coba foto lebih dekat dan pastikan kain mengisi sebagian besar bingkai."
        )
        label_keluar = "tidak yakin"
    else:
        st.success(f"{label.capitalize()} — {keyakinan:.0%} yakin")
        st.write(INFO.get(label, ""))
        label_keluar = label

    st.write("**Tiga tebakan teratas**")
    for nama, p in top3:
        st.progress(min(p, 1.0), text=f"{nama.capitalize()} — {p:.0%}")

catat_log(hash_foto, label_keluar, keyakinan, top3, versi, durasi)

st.caption(f"Diproses dalam {durasi_catatan} · model {versi} · hash {hash_foto}")

with st.expander("Lihat log prediksi"):
    if LOG_PATH.is_file():
        st.dataframe(pd.read_csv(LOG_PATH).tail(20), use_container_width=True)
    else:
        st.write("Belum ada prediksi.")
