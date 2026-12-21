"""BatikLens — aplikasi Streamlit untuk demo pameran.

Jalankan:  streamlit run app/streamlit_app.py
Butuh:     models/batiklens_v2.joblib  dan  models/mobilenet_v2_imagenet.pth
Tidak butuh internet setelah kedua berkas itu ada.
"""

import hashlib
import base64
from io import BytesIO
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
FEEDBACK_PATH = ROOT / "prediction_feedback.csv"
RAW_IMAGES_PATH = ROOT / "data" / "raw" / "indonesian-batik-motifs"
MOTIF_ILLUSTRATIONS_PATH = ROOT / "app" / "assets" / "motifs"
MOTIF_PHOTOS_PATH = ROOT / "app" / "assets" / "motif_photos"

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

MOTIF_DETAILS = {
    "parang": {
        "ringkas": "Pola diagonal berulang dengan garis lengkung yang menyerupai huruf S.",
        "ciri": "Arah miringnya kuat dan ritmenya berulang; ukuran dan kerapatan parang beragam.",
        "asal_makna": "Sering dikaitkan dengan tradisi Jawa, terutama Yogyakarta dan Surakarta. "
                       "Makna serta aturan pemakaian berbeda menurut varian dan konteks.",
        "image_alt": "Contoh kain bermotif parang dengan garis diagonal berulang",
    },
    "tambal": {
        "ringkas": "Kain tersusun dari bidang-bidang atau petak dengan ragam isi yang berbeda.",
        "ciri": "Kesan tambal muncul dari pembagian bidang; isi tiap petak dapat berupa motif "
                "geometris, flora, atau ornamen lain.",
        "asal_makna": "Nama dan susunannya mengingatkan pada bagian-bagian yang disatukan. "
                       "Penafsiran simboliknya dapat berbeda antar sumber dan pembuat.",
        "image_alt": "Contoh kain batik dengan susunan motif tambal",
    },
    "ceplok": {
        "ringkas": "Ragam hias geometris yang tersusun berulang dan sering berpusat pada bentuk inti.",
        "ciri": "Bisa berbentuk lingkaran, belah ketupat, bintang, atau bunga geometris yang "
                "membentuk kisi berulang.",
        "asal_makna": "Ceplok memiliki banyak variasi lokal. Perhatikan susunan geometrisnya, "
                      "bukan hanya warna kain.",
        "image_alt": "Contoh motif ceplok geometris berulang",
    },
    "megamendung": {
        "ringkas": "Motif awan bergelombang yang lekat dengan tradisi batik Cirebon.",
        "ciri": "Bentuk awan bertumpuk dengan garis lengkung berlapis; biru sering dijumpai, "
                "tetapi warna motif tidak selalu sama.",
        "asal_makna": "Dikenal sebagai salah satu motif khas Cirebon. Bentuk, jumlah lapisan, "
                      "warna, dan tafsirnya memiliki variasi.",
        "image_alt": "Contoh kain bermotif awan Megamendung",
    },
    "sidomukti": {
        "ringkas": "Motif batik bernama Sidomukti yang banyak dikenal dalam tradisi Jawa.",
        "ciri": "Sering memiliki komposisi ornamen berulang dalam bidang-bidang, dengan ragam "
                "hias yang dapat mencakup tumbuhan atau simbol lainnya.",
        "asal_makna": "Kerap dipakai dalam konteks upacara pernikahan Jawa dan dikaitkan dengan "
                      "harapan kehidupan yang baik. Detail motif dan pemakaiannya bervariasi.",
        "image_alt": "Ilustrasi ornamen simetris motif Sidomukti",
    },
    "kawung": {
        "ringkas": "Pola geometris berulang dari empat bentuk lonjong yang bertemu di bagian tengah.",
        "ciri": "Susunannya cenderung simetris dan berulang; sebagian orang mengaitkan bentuk "
                "lonjongnya dengan buah aren atau kolang-kaling.",
        "asal_makna": "Dikenal luas sebagai salah satu motif klasik Jawa. Tafsir simbolik dapat "
                      "berbeda menurut tradisi dan sumber.",
        "image_alt": "Contoh kain dengan pola empat bentuk lonjong Kawung",
    },
}


def motif_image_data(motif: str) -> tuple[str, str, str]:
    """Return a local photo when possible, otherwise a licensed remote photo or illustration."""
    illustration_path = MOTIF_ILLUSTRATIONS_PATH / f"{motif}.svg"
    fallback = "data:image/svg+xml;base64," + base64.b64encode(
        illustration_path.read_bytes()
    ).decode("ascii")

    folder = RAW_IMAGES_PATH / f"batik-{motif}"
    if folder.is_dir():
        candidates = sorted(
            path for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if candidates:
            path = candidates[0]
            with Image.open(path) as sample:
                sample = sample.convert("RGB")
                sample.thumbnail((900, 600), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                sample.save(buffer, format="JPEG", quality=82, optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return (
                f"data:image/jpeg;base64,{encoded}",
                "Foto dataset · Kaggle CC0",
                "https://www.kaggle.com/datasets/dionisiusdh/indonesian-batik-motifs",
            )

    photo = MOTIF_PHOTOS.get(motif)
    if photo:
        image_path = MOTIF_PHOTOS_PATH / photo["file"] if "file" in photo else None
        if image_path and image_path.is_file():
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                image.thumbnail((900, 650), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=84, optimize=True)
            image_uri = "data:image/jpeg;base64," + base64.b64encode(
                buffer.getvalue()
            ).decode("ascii")
        else:
            image_uri = photo["url"]
        return image_uri, photo["credit"], photo["page"]

    return fallback, "Ilustrasi motif", ""


def render_info_batik() -> None:
    st.markdown(
        """
        <section class="info-intro">
            <div class="info-eyebrow">Cerita, teknik, dan ragam hias</div>
            <h2>Mengenal Batik</h2>
            <p>Batik adalah seni menghias kain dengan ragam hias dan teknik pewarnaan.
            Dalam teknik batik tulis, perajin menggambar titik dan garis menggunakan malam
            panas agar bagian kain tertentu menahan warna. Ada banyak teknik dan tradisi
            batik di berbagai daerah Indonesia.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="fact-row">
            <div class="fact-card"><strong>2009</strong><span>Batik Indonesia tercatat UNESCO
            sebagai Warisan Budaya Takbenda pada Daftar Representatif.</span></div>
            <div class="fact-card"><strong>Ragam</strong><span>Motif, warna, teknik, dan makna
            berkembang berbeda menurut daerah, perajin, dan konteks pemakaian.</span></div>
            <div class="fact-card"><strong>Amati</strong><span>Perhatikan bentuk inti, arah pola,
            pengulangan, dan susunan bidang saat mengenali motif.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Enam motif yang dikenali BatikLens")
    st.caption(
        "Foto digunakan jika lisensinya dapat ditampilkan dan dikreditkan; motif tanpa foto "
        "yang lisensinya terverifikasi tetap menggunakan ilustrasi."
    )

    motifs = list(MOTIF_DETAILS.items())
    for start in range(0, len(motifs), 3):
        columns = st.columns(3, gap="large")
        for column, (motif, detail) in zip(columns, motifs[start:start + 3]):
            image_uri, image_source, image_page = motif_image_data(motif)
            credit = (
                f'<a href="{image_page}" target="_blank" rel="noopener noreferrer">'
                f"{MOTIF_PHOTOS[motif]['title']} · {image_source} · Wikimedia Commons</a>"
                if image_page and "commons.wikimedia.org" in image_page
                else (
                    f'<a href="{image_page}" target="_blank" rel="noopener noreferrer">'
                    f"{image_source}</a>"
                    if image_page else image_source
                )
            )
            with column:
                st.markdown(
                    f"""
                    <article class="motif-card">
                        <img src="{image_uri}" alt="{detail['image_alt']}" />
                        <div class="motif-card-body">
                            <div class="motif-card-kicker">Motif Nusantara</div>
                            <h3>{motif.capitalize()}</h3>
                            <p class="motif-summary">{detail['ringkas']}</p>
                            <p><strong>Ciri visual</strong><br>{detail['ciri']}</p>
                            <p><strong>Konteks</strong><br>{detail['asal_makna']}</p>
                            <span class="image-source">{credit}</span>
                        </div>
                    </article>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown(
        """
        <p class="source-note">Foto Commons dioptimalkan ukurannya untuk tampilan. Sumber
        informasi umum: UNESCO, “Indonesian Batik” —
        <a href="https://ich.unesco.org/en/RL/indonesian-batik-00170" target="_blank"
        rel="noopener noreferrer">ich.unesco.org</a>. Penjelasan motif diringkas untuk
        pengenalan visual; nama dan tafsir motif dapat bervariasi.</p>
        """,
        unsafe_allow_html=True,
    )


MOTIF_PHOTOS = {
    "parang": {
        "file": "parang.jpg",
        "title": "Batik pedalaman - parang klithik",
        "url": "https://upload.wikimedia.org/wikipedia/commons/f/f5/Batik_pedalaman_-_parang_klithik.JPG",
        "credit": "Alteaven · CC BY-SA 3.0",
        "page": "https://commons.wikimedia.org/wiki/File:Batik_pedalaman_-_parang_klithik.JPG",
    },
    "tambal": {
        "file": "tambal.jpg",
        "title": "Wikkelrok met tambal patroon",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/15/Collectie_NMvWereldculturen%2C_TM-828-1%2C_Wikkelrok%2C_%27Wikkelrok_met_tambal_patroon%27%2C_Raden_Ajoe_Soediro_Winotoderdjo%2C_voor_1933.jpg",
        "credit": "Nationaal Museum van Wereldculturen · CC BY 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Collectie_NMvWereldculturen,_TM-828-1,_Wikkelrok,_%27Wikkelrok_met_tambal_patroon%27,_Raden_Ajoe_Soediro_Winotoderdjo,_voor_1933.jpg",
    },
    "ceplok": {
        "file": "ceplok.jpg",
        "title": "Ceplok Kembang Kates",
        "credit": "Bantul Regency Government · Public domain",
        "page": "https://commons.wikimedia.org/wiki/File:Ceplok_Kembang_Kates.jpg",
    },
    "megamendung": {
        "file": "megamendung.jpg",
        "title": "Batik Mega Mendung",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/83/Batik_Mega_Mendung.jpg",
        "credit": "Gunarta · CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Batik_Mega_Mendung.jpg",
    },
    "kawung": {
        "file": "kawung.jpg",
        "title": "Batik pattern - kawung",
        "url": "https://upload.wikimedia.org/wikipedia/commons/f/fa/Batik_pattern_-_kawung.jpg",
        "credit": "Alteaven · CC BY-SA 3.0",
        "page": "https://commons.wikimedia.org/wiki/File:Batik_pattern_-_kawung.jpg",
    },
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


def catat_feedback(hash_foto, hasil, label, keyakinan):
    baris = pd.DataFrame([{
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "hash_foto": hash_foto,
        "hasil": hasil,
        "label": label,
        "keyakinan": round(float(keyakinan), 4),
        "versi_model": versi,
    }])
    baris.to_csv(FEEDBACK_PATH, mode="a", header=not FEEDBACK_PATH.is_file(), index=False)


def deteksi_mungkin_non_kain(im: Image.Image) -> bool:
    """Deteksi kasar untuk memperingatkan foto berlatarkan putih/produk, bukan keputusan final."""
    rgb = np.asarray(im.convert("RGB").resize((224, 224)), dtype=np.float32)
    maksimum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    fraksi_putih = ((rgb.min(axis=2) > 235) &
                    ((maksimum - minimum) < 18)).mean()
    saturasi = (maksimum - minimum) / np.maximum(maksimum, 1)
    fraksi_rendah_saturasi = (saturasi < 0.12).mean()
    return bool(fraksi_putih > 0.45 or
                (fraksi_putih > 0.30 and fraksi_rendah_saturasi > 0.45))


st.set_page_config(page_title="BatikLens", page_icon="🧵", layout="wide")

st.markdown("""
<style>
:root {
    --pink: #f7dbe8;
    --pink-deep: #d98dac;
    --blue: #dbeaf8;
    --blue-deep: #7ba8ca;
    --ink: #4a4151;
    --lavender: #eee8f4;
    --cream: #fffafd;
}

.stApp {
    background:
        radial-gradient(circle at 8% 12%, rgba(247, 219, 232, 0.92) 0 8%, transparent 28%),
        radial-gradient(circle at 92% 18%, rgba(219, 234, 248, 0.95) 0 9%, transparent 30%),
        linear-gradient(135deg, #fffafd 0%, #fff8fc 48%, #f6fbff 100%);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    opacity: 0.12;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.25rem;
    padding-bottom: 3rem;
}

.batik-hero {
    position: relative;
    overflow: hidden;
    margin: 0 0 1.15rem 0;
    padding: 2rem 2.5rem 1.75rem;
    border: 1px solid rgba(217, 141, 172, 0.25);
    border-radius: 28px;
    background:
        linear-gradient(120deg, rgba(247, 219, 232, 0.94), rgba(255, 250, 253, 0.88) 55%, rgba(219, 234, 248, 0.94));
    box-shadow: 0 16px 45px rgba(121, 100, 139, 0.12);
    text-align: center;
}

.batik-hero:before,
.batik-hero:after {
    content: "";
    position: absolute;
    width: 210px;
    height: 210px;
    border: 18px double rgba(123, 168, 202, 0.18);
    border-radius: 50%;
}

.batik-hero:before {
    left: -95px;
    top: -120px;
}

.batik-hero:after {
    right: -105px;
    bottom: -130px;
    border-color: rgba(217, 141, 172, 0.17);
}

.hero-badge {
    display: inline-block;
    margin-bottom: 0.65rem;
    padding: 0.38rem 0.9rem;
    border: 1px solid rgba(217, 141, 172, 0.24);
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.68);
    color: #8d6680;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.batik-hero h1 {
    margin: 0;
    color: #4d4458;
    font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(2.8rem, 6vw, 5rem);
    line-height: 0.95;
    letter-spacing: -0.04em;
}

.batik-hero p {
    max-width: 730px;
    margin: 0.9rem auto 0;
    color: #74687b;
    font-size: 1.05rem;
}

.motif-ribbon {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 1.15rem;
}

.motif-ribbon span {
    padding: 0.42rem 0.75rem;
    border: 1px solid rgba(123, 168, 202, 0.22);
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.72);
    color: #66768a;
    font-size: 0.85rem;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(217, 141, 172, 0.16);
    background: linear-gradient(180deg, rgba(255, 250, 253, 0.98), rgba(235, 246, 252, 0.96));
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #665b6c;
}

[role="tablist"] {
    gap: 0.75rem;
    border: 0;
    background: transparent;
    padding: 0;
}

[data-testid="stTab"] {
    position: relative;
    height: 52px;
    border: 0 !important;
    border-radius: 0 !important;
    background: transparent !important;
    color: #7d7184;
    font-weight: 700;
    box-shadow: none !important;
    transition: color 160ms ease;
}

[data-testid="stTab"][aria-selected="false"] {
    color: #554b60;
}

[data-testid="stTab"][aria-selected="false"]:hover {
    color: #9a6d88;
}

[data-testid="stTab"][aria-selected="true"] {
    color: #55485f;
}

[data-testid="stTab"][aria-selected="true"]::after {
    position: absolute;
    right: 12%;
    bottom: 0;
    left: 12%;
    height: 3px;
    border-radius: 999px;
    background: linear-gradient(90deg, #d98dac, #91b5d2);
    content: "";
}

[data-testid="stRadio"] > div {
    gap: 0.65rem;
}

[data-testid="stRadio"] label[data-testid="stWidgetLabel"] {
    display: none;
}

[data-testid="stRadio"] [role="radiogroup"] label {
    min-height: 46px;
    padding: 0.62rem 1.15rem;
    border: 1px solid rgba(112, 120, 147, 0.22);
    border-radius: 14px;
    background: linear-gradient(135deg, #eadce5, #dce8f1);
    color: #554b60;
    font-weight: 700;
}

[data-testid="stRadio"] label[data-testid="stRadioOption"] input[type="radio"] {
    position: absolute;
    width: 1px;
    height: 1px;
    opacity: 0;
}

[data-testid="stRadioOption"] > div > div:first-child {
    display: none;
}

[data-testid="stRadioOption"] > div {
    justify-content: center;
}

[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    border-color: rgba(217, 141, 172, 0.5);
    background: linear-gradient(135deg, #f4d5e4, #cfe3f1);
    color: #43384d;
    box-shadow: 0 5px 16px rgba(107, 96, 130, 0.12);
}

[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {
    border: 1px dashed rgba(123, 168, 202, 0.48);
    border-radius: 22px;
    background: rgba(255, 255, 255, 0.72);
    padding: 0.8rem;
}

[data-testid="stImage"],
[data-testid="stImage"] img {
    border-radius: 22px;
}

[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #d98dac, #91b5d2) !important;
}

.stButton > button {
    width: 100%;
    min-height: 48px;
    border: 1px solid rgba(217, 141, 172, 0.28);
    border-radius: 14px;
    background: linear-gradient(135deg, #fff7fb, #edf6fc);
    color: #62566b;
    font-weight: 700;
    box-shadow: 0 7px 18px rgba(131, 111, 142, 0.09);
}

.stButton > button:hover {
    border-color: #d98dac;
    background: linear-gradient(135deg, #f8dfe9, #dfedf8);
    color: #4c4057;
}

[data-testid="stAlert"] {
    border-radius: 16px;
}

.display-card {
    border: 1px solid rgba(217, 141, 172, 0.18);
    border-radius: 22px;
    background: rgba(255, 255, 255, 0.82);
    box-shadow: 0 12px 35px rgba(118, 99, 130, 0.09);
    padding: 1.15rem 1.25rem;
}

.fairy-note {
    color: #806f89;
    font-size: 0.88rem;
}

.info-intro {
    margin: 0.75rem 0 1.2rem;
    padding: 1.55rem 1.8rem;
    border: 1px solid rgba(123, 168, 202, 0.22);
    border-radius: 24px;
    background: linear-gradient(120deg, rgba(247, 219, 232, 0.72), rgba(255,255,255,.82) 52%, rgba(219, 234, 248, 0.85));
    box-shadow: 0 12px 32px rgba(118, 99, 130, 0.08);
}

.info-intro h2 {
    margin: 0.25rem 0 0.55rem;
    color: #4d4458;
    font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(2rem, 4vw, 3rem);
}

.info-intro p {
    max-width: 900px;
    margin: 0;
    color: #6d6275;
    font-size: 1.03rem;
    line-height: 1.7;
}

.info-eyebrow,
.motif-card-kicker {
    color: #9a6d88;
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.fact-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.6rem;
}

.fact-card {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    min-height: 105px;
    padding: 1rem 1.1rem;
    border: 1px solid rgba(123, 168, 202, 0.2);
    border-radius: 18px;
    background: rgba(255, 255, 255, 0.76);
    color: #71677a;
    line-height: 1.5;
}

.fact-card strong {
    color: #5a5065;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.45rem;
}

.motif-card {
    height: 100%;
    overflow: hidden;
    margin-bottom: 1.2rem;
    border: 1px solid rgba(217, 141, 172, 0.2);
    border-radius: 20px;
    background: rgba(255, 255, 255, 0.9);
    box-shadow: 0 10px 28px rgba(118, 99, 130, 0.09);
}

.motif-card img {
    display: block;
    width: 100%;
    aspect-ratio: 1.6;
    object-fit: cover;
    background: #f5e9e9;
}

.motif-card-body {
    padding: 1rem 1.1rem 1.15rem;
    color: #6c6272;
    font-size: 0.9rem;
    line-height: 1.55;
}

.motif-card-body h3 {
    margin: 0.2rem 0 0.55rem;
    color: #4d4458;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.55rem;
}

.motif-card-body p {
    margin: 0.55rem 0;
}

.motif-card-body .motif-summary {
    color: #51475b;
    font-weight: 650;
}

.image-source {
    display: inline-block;
    margin-top: 0.2rem;
    padding: 0.28rem 0.6rem;
    border-radius: 999px;
    background: #f4eaf1;
    color: #806f89;
    font-size: 0.72rem;
    font-weight: 700;
}

.source-note {
    margin: 0.4rem 0 1rem;
    color: #756a7d;
    font-size: 0.83rem;
}

.source-note a {
    color: #557f9d;
}

@media (max-width: 760px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .batik-hero {
        padding: 1.5rem 1rem;
        border-radius: 22px;
    }
    .batik-hero h1 {
        font-size: 3rem;
    }
    .fact-row {
        grid-template-columns: 1fr;
    }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<header class="batik-hero">
    <div class="hero-badge">Eksplorasi Motif Nusantara</div>
    <h1>🦋 BatikLens</h1>
    <p>Kenali karakter motif batik dari satu foto kain dan temukan cerita di balik setiap polanya.</p>
    <div class="motif-ribbon">
        <span>✦ Parang</span><span>✦ Tambal</span><span>✦ Ceplok</span>
        <span>✦ Megamendung</span><span>✦ Sidomukti</span><span>✦ Kawung</span>
    </div>
</header>
""", unsafe_allow_html=True)

menu = st.radio(
    "Menu utama",
    ["🪡 Kenali Motif", "📚 Tentang Batik"],
    horizontal=True,
    label_visibility="collapsed",
)

if menu == "📚 Tentang Batik":
    render_info_batik()
    st.stop()

bundle = load_model()
versi = bundle.get("version", "v2")
AMBANG = float(bundle.get("threshold", AMBANG))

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
             "coverage; keputusan benar/salah pengguna dicatat terpisah.")

tab_kamera, tab_unggah = st.tabs(["Kamera", "Unggah foto"])
st.caption(
    "**Tips foto:** letakkan kain rata, penuhi sebagian besar bingkai, "
    "hindari bayangan, blur, dan flash berlebihan."
)

sumber = None
with tab_kamera:
    st.caption("Ambil satu motif utama yang utuh; jangan terlalu jauh dari kain.")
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
    mungkin_non_kain = deteksi_mungkin_non_kain(im)
    selisih_dua_teratas = top3[0][1] - top3[1][1]

    if keyakinan < AMBANG:
        st.warning("Tidak yakin")
        st.write(
            f"Keyakinan tertinggi hanya {keyakinan:.0%}, di bawah ambang {AMBANG:.0%}. "
            "Coba foto lebih dekat dan pastikan kain mengisi sebagian besar bingkai."
        )
        label_keluar = "tidak yakin"
    else:
        st.success(f"Kemungkinan motif: {label.capitalize()} — {keyakinan:.0%}")
        st.write(INFO.get(label, ""))
        label_keluar = label

    if mungkin_non_kain:
        st.error(
            "Foto tampaknya banyak berlatarkan putih atau bertekstur polos. "
            "Pastikan ini foto kain batik, bukan sketsa, pakaian, kemasan, atau kain polos."
        )

    if selisih_dua_teratas < 0.15 and keyakinan >= AMBANG:
        st.info(
            f"Hasilnya masih dekat dengan pilihan kedua ({top3[1][0].capitalize()}). "
            "Bandingkan bentuk motif secara visual sebelum menyimpulkan."
        )

    st.write("**Tiga kemungkinan teratas**")
    st.caption("Urutan ini adalah estimasi model, bukan kepastian identifikasi motif.")
    for nama, p in top3:
        st.progress(min(p, 1.0), text=f"{nama.capitalize()} — {p:.0%}")

catat_log(hash_foto, label_keluar, keyakinan, top3, versi, durasi)

st.caption(f"Diproses dalam {durasi_catatan} · model {versi} · hash {hash_foto}")
st.caption(
    f"Akurasi uji tertulis model ini: 82% pada 39 foto uji. "
    "Angka tersebut belum menjamin hasil untuk setiap foto lapangan."
)

feedback_key = f"feedback_{hash_foto}"
if feedback_key not in st.session_state:
    st.write("**Apakah prediksi ini membantu?**")
    tombol_benar, tombol_salah = st.columns(2)
    with tombol_benar:
        if st.button("Prediksi benar", key=f"benar_{hash_foto}"):
            catat_feedback(hash_foto, "benar", label_keluar, keyakinan)
            st.session_state[feedback_key] = "benar"
            st.rerun()
    with tombol_salah:
        if st.button("Prediksi salah", key=f"salah_{hash_foto}"):
            catat_feedback(hash_foto, "salah", label_keluar, keyakinan)
            st.session_state[feedback_key] = "salah"
            st.rerun()
else:
    st.success(f"Terima kasih, umpan balik dicatat: {st.session_state[feedback_key]}.")

with st.expander("Lihat log prediksi"):
    if LOG_PATH.is_file():
        st.dataframe(pd.read_csv(LOG_PATH).tail(20), use_container_width=True)
    else:
        st.write("Belum ada prediksi.")

with st.expander("Lihat umpan balik pengguna"):
    if FEEDBACK_PATH.is_file():
        st.dataframe(pd.read_csv(FEEDBACK_PATH).tail(20), use_container_width=True)
    else:
        st.write("Belum ada umpan balik.")
