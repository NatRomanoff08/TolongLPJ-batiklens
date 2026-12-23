"""BatikLens — aplikasi Streamlit untuk demo pameran.

Jalankan:  streamlit run app/streamlit_app.py
Butuh:     models/batiklens_v2.joblib  dan  models/mobilenet_v2_imagenet.pth
Tidak butuh internet setelah kedua berkas itu ada.
"""

import hashlib
import base64
from html import escape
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

from app.konten import pilih_contoh, ringkas_pemakaian
from app.kontrak import (AMBANG_KEMIRIPAN, catat_log, kemiripan_maksimum,
                         mungkin_bukan_kain, putuskan, validasi)

MODEL_PATH = ROOT / "models" / "batiklens_v2.joblib"
WEIGHTS_PATH = ROOT / "models" / "mobilenet_v2_imagenet.pth"
CARD_PATH = ROOT / "models" / "model_card_v2.json"
LOG_PATH = ROOT / "prediction_log.csv"
FEEDBACK_PATH = ROOT / "prediction_feedback.csv"
RAW_IMAGES_PATH = ROOT / "data" / "raw" / "indonesian-batik-motifs"
PROCESSED_PATH = ROOT / "data" / "processed"
MOTIF_ILLUSTRATIONS_PATH = ROOT / "app" / "assets" / "motifs"
MOTIF_PHOTOS_PATH = ROOT / "app" / "assets" / "motif_photos"
FONT_PATH = ROOT / "app" / "assets" / "fonts"
ERROR_MONTAGE_PATH = ROOT / "reports" / "kesalahan_validasi.png"

MAX_MB = 5
MIN_SIDE = 224
AMBANG = 0.60
MENU_DASHBOARD = "Dashboard"
MENU_KENALI = "Kenali Motif"
MENU_ENSIKLOPEDIA = "Ensiklopedia Batik"
MOTIF_URUT = ["parang", "tambal", "ceplok", "megamendung", "sidomukti", "kawung"]


def angka_id(nilai: float, digit: int = 3) -> str:
    return f"{nilai:.{digit}f}".replace(".", ",")


def catat_feedback(hash_foto, hasil, label, keyakinan, versi):
    baris = pd.DataFrame([{
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "hash_foto": hash_foto,
        "hasil": hasil,
        "label": label,
        "keyakinan": round(float(keyakinan), 4),
        "versi_model": versi,
    }])
    baris.to_csv(FEEDBACK_PATH, mode="a", header=not FEEDBACK_PATH.is_file(), index=False)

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


def _buka_detail(motif: str) -> None:
    st.session_state["motif_detail"] = motif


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
        "Pilih salah satu motif untuk melihat ciri, konteks, galeri dataset, dan recall ujinya. "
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
                            <span class="image-source">{credit}</span>
                        </div>
                    </article>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Lihat detail {motif.capitalize()} →",
                    key=f"detail_{motif}",
                    on_click=_buka_detail,
                    args=(motif,),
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


def catat_feedback(hash_foto, hasil, label, keyakinan, versi):
    baris = pd.DataFrame([{
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "hash_foto": hash_foto,
        "hasil": hasil,
        "label": label,
        "keyakinan": round(float(keyakinan), 4),
        "versi_model": versi,
    }])
    baris.to_csv(FEEDBACK_PATH, mode="a", header=not FEEDBACK_PATH.is_file(), index=False)


st.set_page_config(
    page_title="BatikLens",
    page_icon="🧵",
    layout="wide",
    menu_items={"About": "BatikLens — pengenalan 6 motif batik dari foto kain."},
)

def font_face(keluarga: str, berkas: str, bobot: str) -> str:
    data = base64.b64encode((FONT_PATH / berkas).read_bytes()).decode("ascii")
    return (
        f"@font-face {{ font-family: '{keluarga}'; font-weight: {bobot}; font-style: normal; "
        f"font-display: swap; src: url(data:font/ttf;base64,{data}) format('truetype'); }}"
    )


st.markdown(
    "<style>"
    + font_face("Inter", "Inter.ttf", "100 900")
    + font_face("Bodoni Moda", "BodoniModa.ttf", "400 900")
    + """
:root {
    --pink: #f7dbe8;
    --pink-deep: #d98dac;
    --blue: #dbeaf8;
    --blue-deep: #7ba8ca;
    --ink: #4a4151;
    --lavender: #eee8f4;
    --cream: #fffafd;
}

html,
body,
.stApp,
.stApp button,
.stApp input,
.stApp textarea,
.stApp select,
[data-testid="stMarkdownContainer"] {
    font-family: "Inter", "Source Sans", sans-serif;
}

[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2 {
    color: light-dark(#4d4458, #f5eef7);
    font-family: "Bodoni Moda", Georgia, "Times New Roman", serif;
    font-weight: 500;
    letter-spacing: -0.015em;
}

[data-testid="stMarkdownContainer"] h3,
[data-testid="stSidebar"] h3 {
    color: light-dark(#4d4458, #f5eef7);
    font-family: "Inter", "Source Sans", sans-serif;
    font-weight: 700;
    letter-spacing: -0.02em;
}

.stApp {
    background:
        radial-gradient(circle at 8% 12%, light-dark(rgba(247, 219, 232, 0.92), rgba(226, 165, 196, 0.10)) 0 8%, transparent 28%),
        radial-gradient(circle at 92% 18%, light-dark(rgba(219, 234, 248, 0.95), rgba(156, 196, 228, 0.10)) 0 9%, transparent 30%),
        linear-gradient(135deg,
            light-dark(#fffafd, #17141f) 0%,
            light-dark(#fff8fc, #191621) 48%,
            light-dark(#f6fbff, #141a22) 100%);
    color: light-dark(var(--ink), #d9cfe0);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    opacity: 0.55;
    transition: opacity 160ms ease;
}

[data-testid="stToolbar"]:hover,
[data-testid="stToolbar"]:focus-within {
    opacity: 1;
}

.block-container {
    max-width: 1180px;
    padding-top: 4.5rem;
    padding-bottom: 3rem;
}

.batik-hero {
    position: relative;
    overflow: hidden;
    margin: 0 0 1.15rem 0;
    padding: 2rem 2.5rem 1.75rem;
    border: 1px solid light-dark(rgba(217, 141, 172, 0.25), rgba(226, 165, 196, 0.22));
    border-radius: 28px;
    background:
        linear-gradient(120deg,
            light-dark(rgba(247, 219, 232, 0.94), rgba(62, 43, 72, 0.92)),
            light-dark(rgba(255, 250, 253, 0.88), rgba(30, 25, 42, 0.92)) 55%,
            light-dark(rgba(219, 234, 248, 0.94), rgba(35, 52, 72, 0.92)));
    box-shadow: 0 16px 45px light-dark(rgba(121, 100, 139, 0.12), rgba(0, 0, 0, 0.35));
    text-align: center;
}

.batik-hero:before,
.batik-hero:after {
    content: "";
    position: absolute;
    width: 210px;
    height: 210px;
    border: 18px double light-dark(rgba(123, 168, 202, 0.18), rgba(156, 196, 228, 0.16));
    border-radius: 50%;
}

.batik-hero:before {
    left: -95px;
    top: -120px;
}

.batik-hero:after {
    right: -105px;
    bottom: -130px;
    border-color: light-dark(rgba(217, 141, 172, 0.17), rgba(226, 165, 196, 0.15));
}

.hero-badge {
    display: inline-block;
    margin-bottom: 0.65rem;
    padding: 0.38rem 0.9rem;
    border: 1px solid light-dark(rgba(217, 141, 172, 0.24), rgba(226, 165, 196, 0.28));
    border-radius: 999px;
    background: light-dark(rgba(255, 255, 255, 0.68), rgba(255, 255, 255, 0.08));
    color: light-dark(#8d6680, #e2b7cf);
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.batik-hero h1 {
    margin: 0;
    color: light-dark(#4d4458, #f7eef9);
    font-family: "Bodoni Moda", Georgia, "Times New Roman", serif;
    font-size: clamp(3rem, 6.5vw, 5.4rem);
    font-weight: 500;
    line-height: 0.95;
    letter-spacing: -0.02em;
}

.batik-hero p {
    max-width: 730px;
    margin: 0.9rem auto 0;
    color: light-dark(#74687b, #cdbfd6);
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
    border: 1px solid light-dark(rgba(123, 168, 202, 0.22), rgba(156, 196, 228, 0.25));
    border-radius: 999px;
    background: light-dark(rgba(255, 255, 255, 0.72), rgba(255, 255, 255, 0.07));
    color: light-dark(#66768a, #b9cbe0);
    font-size: 0.85rem;
}

[data-testid="stSidebar"] {
    border-right: 1px solid light-dark(rgba(217, 141, 172, 0.16), rgba(226, 165, 196, 0.16));
    background: linear-gradient(180deg,
        light-dark(rgba(255, 250, 253, 0.98), rgba(28, 23, 38, 0.98)),
        light-dark(rgba(235, 246, 252, 0.96), rgba(22, 30, 40, 0.97)));
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: light-dark(#665b6c, #cfc2d8);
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
    color: light-dark(#7d7184, #b3a5bd);
    font-weight: 700;
    box-shadow: none !important;
    transition: color 160ms ease;
}

[data-testid="stTab"][aria-selected="false"] {
    color: light-dark(#554b60, #cfc2d8);
}

[data-testid="stTab"][aria-selected="false"]:hover {
    color: light-dark(#9a6d88, #f0bcd8);
}

[data-testid="stTab"][aria-selected="true"] {
    color: light-dark(#55485f, #f5eef7);
}

[data-testid="stTab"][aria-selected="true"]::after {
    position: absolute;
    right: 12%;
    bottom: 0;
    left: 12%;
    height: 3px;
    border-radius: 999px;
    background: linear-gradient(90deg, light-dark(#d98dac, #e2a5c4), light-dark(#91b5d2, #9cc4e4));
    content: "";
}

[data-testid="stRadio"] {
    margin-bottom: 0.9rem;
    border-bottom: 1px solid light-dark(rgba(123, 168, 202, 0.2), rgba(156, 196, 228, 0.16));
}

[data-testid="stRadio"] > div {
    gap: 0.25rem;
}

[data-testid="stRadio"] label[data-testid="stWidgetLabel"] {
    display: none;
}

[data-testid="stRadio"] [role="radiogroup"] {
    gap: 1.65rem;
}

[data-testid="stRadio"] [role="radiogroup"] label {
    position: relative;
    min-height: 0;
    padding: 0.3rem 0 0.7rem;
    border: 0;
    border-radius: 0;
    background: transparent;
    color: light-dark(#7d7184, #b3a5bd);
    font-weight: 600;
}

[data-testid="stRadio"] [role="radiogroup"] label:hover {
    color: light-dark(#4d4458, #f7eef9);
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
    justify-content: flex-start;
}

[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    color: light-dark(#4d4458, #f7eef9);
    font-weight: 700;
}

[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked)::after {
    position: absolute;
    right: 0;
    bottom: 0;
    left: 0;
    height: 2px;
    border-radius: 999px;
    background: light-dark(#b16a8e, #e2a5c4);
    content: "";
}

[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {
    border: 1px dashed light-dark(rgba(123, 168, 202, 0.48), rgba(156, 196, 228, 0.45));
    border-radius: 22px;
    background: light-dark(rgba(255, 255, 255, 0.72), rgba(34, 28, 46, 0.72));
    padding: 0.8rem;
}

[data-testid="stImage"],
[data-testid="stImage"] img {
    border-radius: 22px;
}

[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, light-dark(#d98dac, #e2a5c4), light-dark(#91b5d2, #9cc4e4)) !important;
}

.stButton > button {
    width: 100%;
    min-height: 48px;
    border: 1px solid light-dark(rgba(217, 141, 172, 0.28), rgba(226, 165, 196, 0.3));
    border-radius: 14px;
    background: linear-gradient(135deg, light-dark(#fff7fb, #2b2439), light-dark(#edf6fc, #23303f));
    color: light-dark(#62566b, #eadff0);
    font-weight: 700;
    box-shadow: 0 7px 18px light-dark(rgba(131, 111, 142, 0.09), rgba(0, 0, 0, 0.25));
}

.stButton > button:hover {
    border-color: light-dark(#d98dac, #e2a5c4);
    background: linear-gradient(135deg, light-dark(#f8dfe9, #4a3348), light-dark(#dfedf8, #2c4358));
    color: light-dark(#4c4057, #fff5fb);
}

[data-testid="stAlert"] {
    border-radius: 16px;
}

.display-card {
    border: 1px solid light-dark(rgba(217, 141, 172, 0.18), rgba(226, 165, 196, 0.2));
    border-radius: 22px;
    background: light-dark(rgba(255, 255, 255, 0.82), rgba(34, 28, 46, 0.82));
    box-shadow: 0 12px 35px light-dark(rgba(118, 99, 130, 0.09), rgba(0, 0, 0, 0.35));
    padding: 1.15rem 1.25rem;
}

.fairy-note {
    color: light-dark(#806f89, #b3a5bd);
    font-size: 0.88rem;
}

.info-intro {
    margin: 0.75rem 0 1.2rem;
    padding: 1.55rem 1.8rem;
    border: 1px solid light-dark(rgba(123, 168, 202, 0.22), rgba(156, 196, 228, 0.22));
    border-radius: 24px;
    background: linear-gradient(120deg,
        light-dark(rgba(247, 219, 232, 0.72), rgba(62, 43, 72, 0.72)),
        light-dark(rgba(255, 255, 255, 0.82), rgba(30, 25, 42, 0.82)) 52%,
        light-dark(rgba(219, 234, 248, 0.85), rgba(35, 52, 72, 0.82)));
    box-shadow: 0 12px 32px light-dark(rgba(118, 99, 130, 0.08), rgba(0, 0, 0, 0.3));
}

.info-intro h2 {
    margin: 0.25rem 0 0.55rem;
    color: light-dark(#4d4458, #f5eef7);
    font-family: "Bodoni Moda", Georgia, "Times New Roman", serif;
    font-size: clamp(2.2rem, 4vw, 3.2rem);
    font-weight: 500;
    line-height: 1.05;
}

.info-intro p {
    max-width: 900px;
    margin: 0;
    color: light-dark(#6d6275, #c9bbd2);
    font-size: 1.03rem;
    line-height: 1.7;
}

.info-eyebrow,
.motif-card-kicker {
    color: light-dark(#9a6d88, #e2a5c4);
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
    border: 1px solid light-dark(rgba(123, 168, 202, 0.2), rgba(156, 196, 228, 0.2));
    border-radius: 18px;
    background: light-dark(rgba(255, 255, 255, 0.76), rgba(34, 28, 46, 0.78));
    color: light-dark(#71677a, #c3b5cc);
    line-height: 1.5;
}

.fact-card strong {
    color: light-dark(#5a5065, #f5eef7);
    font-family: "Bodoni Moda", Georgia, "Times New Roman", serif;
    font-size: 1.6rem;
    font-weight: 500;
}

.motif-card {
    height: 100%;
    overflow: hidden;
    margin-bottom: 1.2rem;
    border: 1px solid light-dark(rgba(217, 141, 172, 0.2), rgba(226, 165, 196, 0.2));
    border-radius: 20px;
    background: light-dark(rgba(255, 255, 255, 0.9), rgba(34, 28, 46, 0.9));
    box-shadow: 0 10px 28px light-dark(rgba(118, 99, 130, 0.09), rgba(0, 0, 0, 0.35));
}

.motif-card img {
    display: block;
    width: 100%;
    aspect-ratio: 1.6;
    object-fit: cover;
    background: light-dark(#f5e9e9, #2a2236);
}

.motif-card-body {
    padding: 1rem 1.1rem 1.15rem;
    color: light-dark(#6c6272, #c9bbd2);
    font-size: 0.9rem;
    line-height: 1.55;
}

.motif-card-body h3 {
    margin: 0.2rem 0 0.55rem;
    color: light-dark(#4d4458, #f5eef7);
    font-family: "Bodoni Moda", Georgia, "Times New Roman", serif;
    font-size: 1.7rem;
    font-weight: 500;
}

.motif-card-body p {
    margin: 0.55rem 0;
}

.motif-card-body .motif-summary {
    color: light-dark(#51475b, #e4d8ec);
    font-weight: 650;
}

.image-source {
    display: inline-block;
    margin-top: 0.2rem;
    padding: 0.28rem 0.6rem;
    border-radius: 999px;
    background: light-dark(#f4eaf1, rgba(226, 165, 196, 0.14));
    color: light-dark(#806f89, #d7bfe0);
    font-size: 0.72rem;
    font-weight: 700;
}

.source-note {
    margin: 0.4rem 0 1rem;
    color: light-dark(#756a7d, #b3a5bd);
    font-size: 0.83rem;
}

.source-note a {
    color: light-dark(#557f9d, #9cc4e4);
}

/* Dashboard */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 0.75rem;
    margin: 0.4rem 0 1.4rem;
}

.metric-card {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    padding: 1rem 1.1rem;
    border: 1px solid light-dark(rgba(217, 141, 172, 0.2), rgba(226, 165, 196, 0.2));
    border-radius: 18px;
    background: light-dark(rgba(255, 255, 255, 0.82), rgba(34, 28, 46, 0.82));
    box-shadow: 0 8px 22px light-dark(rgba(118, 99, 130, 0.07), rgba(0, 0, 0, 0.25));
}

.metric-label {
    color: light-dark(#7d7184, #b3a5bd);
    font-size: 0.78rem;
    font-weight: 700;
}

.metric-value {
    color: light-dark(#4d4458, #f5eef7);
    font-family: "Bodoni Moda", Georgia, "Times New Roman", serif;
    font-size: 1.9rem;
    font-weight: 500;
    line-height: 1.05;
    letter-spacing: -0.015em;
    font-variant-numeric: lining-nums tabular-nums;
    white-space: nowrap;
}

.metric-note {
    color: light-dark(#756a7d, #b3a5bd);
    font-size: 0.8rem;
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
}

.data-table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.35rem 0 1.1rem;
    font-size: 0.9rem;
    font-variant-numeric: tabular-nums;
}

.data-table th {
    padding: 0.5rem 0.65rem;
    border-bottom: 1px solid light-dark(rgba(123, 168, 202, 0.3), rgba(156, 196, 228, 0.25));
    color: light-dark(#7d7184, #b3a5bd);
    font-size: 0.78rem;
    font-weight: 700;
    text-align: left;
}

.data-table td {
    padding: 0.5rem 0.65rem;
    border-bottom: 1px solid light-dark(rgba(123, 168, 202, 0.16), rgba(156, 196, 228, 0.12));
    color: light-dark(#5d5368, #d9cfe0);
}

.data-table th.num,
.data-table td.num {
    text-align: right;
}

.data-table tr.row-highlight td {
    background: light-dark(rgba(247, 219, 232, 0.5), rgba(226, 165, 196, 0.1));
    color: light-dark(#43384d, #f5eef7);
    font-weight: 650;
}

.data-table td.cell-diag {
    color: light-dark(#8d4f70, #f0bcd8);
    font-weight: 700;
}

.data-table td.cell-zero {
    color: light-dark(#b6acbd, #6f6380);
}

.bar-row {
    display: grid;
    grid-template-columns: 120px 1fr 128px;
    align-items: center;
    gap: 0.65rem;
    margin: 0.42rem 0;
    font-size: 0.9rem;
}

.bar-label {
    color: light-dark(#5d5368, #e4d8ec);
    font-weight: 650;
}

.bar-track {
    height: 10px;
    overflow: hidden;
    border-radius: 999px;
    background: light-dark(rgba(217, 141, 172, 0.14), rgba(255, 255, 255, 0.08));
}

.bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, light-dark(#d98dac, #e2a5c4), light-dark(#91b5d2, #9cc4e4));
}

.bar-value {
    color: light-dark(#756a7d, #b3a5bd);
    font-size: 0.82rem;
    text-align: right;
    font-variant-numeric: tabular-nums;
}

.empty-state {
    margin: 0.4rem 0 1.1rem;
    padding: 1.2rem 1.3rem;
    border: 1px dashed light-dark(rgba(123, 168, 202, 0.4), rgba(156, 196, 228, 0.35));
    border-radius: 18px;
    background: light-dark(rgba(255, 255, 255, 0.55), rgba(34, 28, 46, 0.55));
    color: light-dark(#756a7d, #b3a5bd);
    font-size: 0.92rem;
    line-height: 1.55;
}

.empty-state strong {
    color: light-dark(#4d4458, #f5eef7);
}

/* Hasil Kenali Motif */
.hasil-kartu {
    margin: 0.2rem 0 0.9rem;
    padding: 1.1rem 1.25rem;
    border: 1px solid light-dark(rgba(217, 141, 172, 0.28), rgba(226, 165, 196, 0.28));
    border-radius: 22px;
    background: linear-gradient(135deg,
        light-dark(rgba(247, 219, 232, 0.62), rgba(62, 43, 72, 0.7)),
        light-dark(rgba(219, 234, 248, 0.72), rgba(35, 52, 72, 0.7)));
}

.hasil-kicker {
    color: light-dark(#8d6680, #e2b7cf);
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.hasil-angka {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.65rem;
    margin-top: 0.2rem;
    font-variant-numeric: tabular-nums;
}

.hasil-persen {
    color: light-dark(#4d4458, #f7eef9);
    font-family: "Bodoni Moda", Georgia, "Times New Roman", serif;
    font-size: clamp(3.2rem, 5.5vw, 4.4rem);
    font-weight: 500;
    line-height: 1;
    letter-spacing: -0.015em;
    font-variant-numeric: lining-nums tabular-nums;
}

.hasil-motif {
    color: light-dark(#6a4a61, #f0bcd8);
    font-family: "Bodoni Moda", Georgia, "Times New Roman", serif;
    font-size: clamp(1.8rem, 3.2vw, 2.5rem);
    font-weight: 500;
    line-height: 1.05;
}

.galeri-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.6rem;
    margin: 0.5rem 0 1rem;
}

.galeri-grid figure {
    margin: 0;
}

.galeri-grid img {
    display: block;
    width: 100%;
    aspect-ratio: 4 / 3;
    object-fit: cover;
    border: 1px solid light-dark(rgba(217, 141, 172, 0.2), rgba(226, 165, 196, 0.2));
    border-radius: 14px;
    background: light-dark(#f5e9e9, #2a2236);
}

.galeri-grid figcaption {
    margin-top: 0.25rem;
    color: light-dark(#806f89, #b3a5bd);
    font-size: 0.74rem;
    text-align: center;
}

.motif-foto-besar {
    display: block;
    width: 100%;
    aspect-ratio: 1.6;
    object-fit: cover;
    border: 1px solid light-dark(rgba(217, 141, 172, 0.2), rgba(226, 165, 196, 0.2));
    border-radius: 22px;
    background: light-dark(#f5e9e9, #2a2236);
}

.detail-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.55rem 0 0.9rem;
}

.detail-meta span {
    padding: 0.32rem 0.7rem;
    border: 1px solid light-dark(rgba(123, 168, 202, 0.24), rgba(156, 196, 228, 0.24));
    border-radius: 999px;
    background: light-dark(rgba(255, 255, 255, 0.7), rgba(255, 255, 255, 0.06));
    color: light-dark(#66768a, #b9cbe0);
    font-size: 0.82rem;
    font-variant-numeric: tabular-nums;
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
        font-size: 3.4rem;
    }
    .fact-row {
        grid-template-columns: 1fr;
    }
    .galeri-grid {
        grid-template-columns: repeat(2, 1fr);
    }
    .bar-row {
        grid-template-columns: 92px 1fr 104px;
    }
}
</style>
""", unsafe_allow_html=True)

def render_hero() -> None:
    st.markdown("""
    <header class="batik-hero">
        <div class="hero-badge">Eksplorasi Motif Nusantara</div>
        <h1>🦋 BatikLens</h1>
        <p>Kenali karakter motif batik dari satu foto kain dan temukan cerita di balik setiap polanya.</p>
        <div class="motif-ribbon">
            <span>Parang</span><span>Tambal</span><span>Ceplok</span>
            <span>Megamendung</span><span>Sidomukti</span><span>Kawung</span>
        </div>
    </header>
    """, unsafe_allow_html=True)


def baca_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def baca_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def kartu_metrik(label: str, nilai: str, catatan: str) -> str:
    return (
        f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value">{escape(nilai)}</div>'
        f'<div class="metric-note">{escape(catatan)}</div></div>'
    )


def baris_bar(label: str, nilai: float, teks: str, maksimum: float = 1.0) -> str:
    lebar = max(0.0, min(100.0, 100.0 * nilai / maksimum)) if maksimum else 0.0
    return (
        f'<div class="bar-row"><div class="bar-label">{escape(label)}</div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{lebar:.1f}%"></div></div>'
        f'<div class="bar-value">{escape(teks)}</div></div>'
    )


def render_dashboard() -> None:
    kartu = baca_json(CARD_PATH)
    tabel = baca_csv(PROCESSED_PATH / "model_table_v2.csv")
    split = baca_csv(PROCESSED_PATH / "split.csv")
    uji = kartu.get("metrik_uji", {})
    cv = kartu.get("metrik_cv", {}).get(kartu.get("model_terpilih", ""), {})
    f1_ci = uji.get("macro_f1_ci95", [])
    acc_ci = uji.get("akurasi_ci95", [])

    st.markdown("## Dashboard")
    st.caption(
        "Ringkasan data, pemilihan model, evaluasi uji, dan pemakaian nyata prototipe. "
        "Semua angka diambil langsung dari berkas hasil notebook dan log prediksi."
    )

    if uji:
        kartu_html = "".join([
            kartu_metrik(
                "Macro F1 uji",
                angka_id(uji.get("macro_f1", 0)),
                f"95% CI {angka_id(f1_ci[0])}–{angka_id(f1_ci[1])}" if len(f1_ci) == 2 else "39 foto uji",
            ),
            kartu_metrik(
                "Akurasi uji",
                angka_id(uji.get("akurasi", 0)),
                f"95% CI {angka_id(acc_ci[0])}–{angka_id(acc_ci[1])}" if len(acc_ci) == 2 else "39 foto uji",
            ),
            kartu_metrik(
                "CV 5-fold macro F1",
                angka_id(cv.get("macro_f1", 0)),
                f"± {angka_id(cv.get('std', 0))} · 192 foto latih, split per kain",
            ),
            kartu_metrik(
                "Coverage",
                angka_id(uji.get("coverage", 0)),
                f"Akurasi saat dijawab {angka_id(uji.get('akurasi_pada_yang_dijawab', 0))}",
            ),
            kartu_metrik(
                "Ambang",
                f"{angka_id(kartu.get('ambang_tidak_yakin', AMBANG), 2)} / {angka_id(kartu.get('ambang_kemiripan_min', AMBANG_KEMIRIPAN), 2)}",
                "Keyakinan / gerbang kain",
            ),
        ])
        st.markdown(f'<div class="metric-grid">{kartu_html}</div>', unsafe_allow_html=True)
        st.caption(
            "Data uji hanya 39 foto, jadi skor titik selalu dibaca bersama rentang 95% CI dan CV 5-fold. "
            "Macro F1 mengukur rata-rata F1 enam motif; coverage adalah porsi foto yang dijawab model."
        )

    st.markdown("### Data dan pembagian split")
    if not split.empty:
        jumlah = kartu.get("jumlah_foto", {})
        total = int(sum(jumlah.values())) if jumlah else len(split)
        grup = split["group_id"].nunique() if "group_id" in split else 0
        st.markdown(
            f'<div class="detail-meta"><span>{total} foto bersih</span>'
            f'<span>{split["motif"].nunique()} motif</span>'
            f'<span>{grup} grup kain</span>'
            f'<span>train {jumlah.get("train", 0)} · val {jumlah.get("val", 0)} · test {jumlah.get("test", 0)}</span></div>',
            unsafe_allow_html=True,
        )
        per_motif = split.groupby(["motif", "split"]).size().unstack(fill_value=0)
        for m in MOTIF_URUT:
            if m not in per_motif.index:
                continue
            baris = per_motif.loc[m]
            st.markdown(
                baris_bar(
                    m.capitalize(),
                    float(baris.get("test", 0)),
                    f"{int(baris.get('train', 0))} / {int(baris.get('val', 0))} / {int(baris.get('test', 0))}",
                    maksimum=float(per_motif["test"].max()) if "test" in per_motif else 1.0,
                ),
                unsafe_allow_html=True,
            )
        st.caption(
            "Batang menunjukkan jumlah foto uji per motif; angka kanan adalah train / val / test. "
            "Split dilakukan per grup kain (dHash) supaya kain yang sama tidak muncul di dua split."
        )

    st.markdown("### Pemilihan model")
    if not tabel.empty:
        baris_html = []
        for _, r in tabel.iterrows():
            terpilih = str(r.get("terpilih", "")).strip().lower() == "ya"
            kelas = ' class="row-highlight"' if terpilih else ""
            uji_sel = "—" if pd.isna(r.get("uji_macro_f1")) else angka_id(float(r["uji_macro_f1"]))
            nama = str(r["kandidat"])
            if terpilih:
                nama = f"{nama} (terpilih)"
            baris_html.append(
                f"<tr{kelas}><td>{escape(nama)}</td>"
                f'<td class="num">{angka_id(r["cv_macro_f1"])} ± {angka_id(r["cv_f1_std"])}</td>'
                f'<td class="num">{angka_id(r["cv_akurasi"])} ± {angka_id(r["cv_acc_std"])}</td>'
                f'<td class="num">{uji_sel}</td></tr>'
            )
        st.markdown(
            '<table class="data-table"><thead><tr><th>Kandidat</th>'
            '<th class="num">CV macro F1</th><th class="num">CV akurasi</th>'
            '<th class="num">Uji macro F1</th></tr></thead><tbody>'
            + "".join(baris_html)
            + "</tbody></table>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Model dipilih hanya dari 5-fold StratifiedGroupKFold di data latih. "
            "Data uji dibuka sekali untuk model terpilih (K4), setelah dilatih ulang pada latih + validasi."
        )

    st.markdown("### Evaluasi pada 39 foto uji")
    conf = baca_csv(PROCESSED_PATH / "confusion_uji.csv")
    recall = kartu.get("recall_uji_per_motif", {})
    if not conf.empty:
        kolom = list(conf.columns[1:])
        conf = conf.set_index(conf.columns[0])
        benar = int(sum(int(conf.loc[m, m]) for m in kolom if m in conf.index))
        total_uji = int(conf.to_numpy().sum())
        dijawab = int(round(total_uji * float(uji.get("coverage", 0)))) if uji else 0
        benar_dijawab = int(round(dijawab * float(uji.get("akurasi_pada_yang_dijawab", 0)))) if uji else 0
        st.markdown(
            f'<div class="detail-meta"><span>{benar} dari {total_uji} foto benar</span>'
            f'<span>{dijawab} dijawab · {benar_dijawab} benar</span>'
            f'<span>recall terendah {angka_id(uji.get("recall_terendah", 0))}</span></div>',
            unsafe_allow_html=True,
        )
        kepala = "".join(f'<th class="num">{escape(k.capitalize())}</th>' for k in kolom)
        isi = []
        for m in kolom:
            sel = []
            for k in kolom:
                nilai = int(conf.loc[m, k])
                kelas = "num cell-diag" if m == k else ("num cell-zero" if nilai == 0 else "num")
                sel.append(f'<td class="{kelas}">{nilai}</td>')
            isi.append(f"<tr><td>{escape(m.capitalize())}</td>{''.join(sel)}</tr>")
        st.markdown(
            '<table class="data-table"><thead><tr><th>Sebenarnya \\ Prediksi</th>'
            + kepala
            + "</tr></thead><tbody>"
            + "".join(isi)
            + "</tbody></table>",
            unsafe_allow_html=True,
        )

        if recall:
            st.markdown("**Recall per motif pada data uji**")
            for m in MOTIF_URUT:
                if m in recall:
                    tp = int(conf.loc[m, m])
                    total_m = int(conf.loc[m].sum())
                    st.markdown(
                        baris_bar(
                            m.capitalize(),
                            float(recall[m]),
                            f"{angka_id(float(recall[m]))} ({tp}/{total_m})",
                        ),
                        unsafe_allow_html=True,
                    )
            st.caption(
                "Ceplok punya recall terendah (0,667): motif geometris umum yang bertabrakan dengan "
                "Parang, Tambal, dan Kawung. Megamendung dan Kawung 100% benar di data uji."
            )

    st.markdown("### Analisis kesalahan validasi")
    if ERROR_MONTAGE_PATH.is_file():
        st.image(
            str(ERROR_MONTAGE_PATH),
            caption="Sepuluh kesalahan terbesar pada data validasi (model dilatih hanya pada 192 foto latih)",
            width="stretch",
        )
    kesalahan = baca_csv(PROCESSED_PATH / "kesalahan_validasi.csv")
    if not kesalahan.empty:
        yakin = int((kesalahan["keyakinan"] >= AMBANG).sum())
        st.caption(
            f"{len(kesalahan)} kesalahan teratas; {yakin} di antaranya tetap berkeyakinan ≥ {angka_id(AMBANG, 2)}. "
            "Sebagian di antaranya bukan foto kain dibentangkan (sketsa, karya digital, kemeja di gantungan)."
        )

    st.markdown("### Pemakaian nyata")
    log = baca_csv(LOG_PATH)
    ringkas = ringkas_pemakaian(log)
    if ringkas["total"] == 0:
        st.markdown(
            '<div class="empty-state"><strong>Belum ada prediksi tercatat.</strong><br>'
            "Buka halaman Kenali Motif dan unggah foto kain; setiap prediksi akan muncul di sini "
            "sebagai ringkasan pemakaian (hanya hash foto, bukan fotonya).</div>",
            unsafe_allow_html=True,
        )
    else:
        kartu_log = "".join([
            kartu_metrik("Total prediksi", str(ringkas["total"]), "Baris di prediction_log.csv"),
            kartu_metrik("Dijawab", str(ringkas["dijawab"]), "Termasuk label motif"),
            kartu_metrik("Tidak yakin", str(ringkas["tidak_yakin"]), "Termasuk tidak dikenali"),
            kartu_metrik("Median durasi", f"{ringkas['median_ms']:.0f} ms", f"Rata-rata {ringkas['rata_ms']:.0f} ms"),
        ])
        st.markdown(f'<div class="metric-grid">{kartu_log}</div>', unsafe_allow_html=True)
        st.markdown("**Distribusi label yang tercatat**")
        distribusi = ringkas["distribusi"]
        maks = max(distribusi.values()) if distribusi else 1
        urut = sorted(distribusi.items(), key=lambda kv: (-kv[1], kv[0]))
        for label, jumlah in urut:
            st.markdown(
                baris_bar(label.capitalize(), float(jumlah), f"{jumlah} ({jumlah / ringkas['total']:.0%})", maksimum=float(maks)),
                unsafe_allow_html=True,
            )
        st.caption(
            "Log berisi prediksi dari sesi demo dan pengujian. Foto pengunjung tidak disimpan; "
            "hanya hash, label, keyakinan, tiga tebakan teratas, versi model, dan durasi."
        )

    feedback = baca_csv(FEEDBACK_PATH)
    st.markdown("**Umpan balik pengguna**")
    if feedback.empty:
        st.markdown(
            '<div class="empty-state"><strong>Belum ada umpan balik.</strong><br>'
            "Tombol “Prediksi benar” dan “Prediksi salah” di halaman Kenali Motif akan mengisi "
            "prediction_feedback.csv, lalu ringkasannya muncul di sini.</div>",
            unsafe_allow_html=True,
        )
    else:
        benar = int((feedback["hasil"].astype(str).str.lower() == "benar").sum())
        salah = int(len(feedback) - benar)
        st.markdown(
            f'<div class="detail-meta"><span>{len(feedback)} umpan balik</span>'
            f"<span>{benar} benar</span><span>{salah} salah</span></div>",
            unsafe_allow_html=True,
        )
        with st.expander("Lihat 20 umpan balik terakhir"):
            st.dataframe(feedback.tail(20), width="stretch", hide_index=True)

    st.caption(
        "Batasan yang tercatat di model card: hanya mengenali 6 motif; dilatih dari 269 foto hasil scrape; "
        "belum diuji pada foto lapangan (kamera HP, kain kusut)."
    )


def galeri_motif(motif: str, jumlah: int = 6) -> list[tuple[str, str]]:
    """Kembalikan daftar (data URI, keterangan) foto dataset untuk satu motif."""
    folder = RAW_IMAGES_PATH / f"batik-{motif}"
    hasil: list[tuple[str, str]] = []
    if folder.is_dir():
        berkas = [p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        for path in pilih_contoh(berkas, jumlah):
            try:
                with Image.open(path) as sample:
                    sample = sample.convert("RGB")
                    sample.thumbnail((520, 390), Image.Resampling.LANCZOS)
                    buffer = BytesIO()
                    sample.save(buffer, format="JPEG", quality=80, optimize=True)
                uri = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
                hasil.append((uri, path.name))
            except Exception:
                continue
    if not hasil:
        uri, sumber, _ = motif_image_data(motif)
        hasil.append((uri, sumber))
    return hasil


def render_galeri(motif: str, jumlah: int = 6) -> None:
    foto = galeri_motif(motif, jumlah)
    if not foto:
        return
    figure = "".join(
        f'<figure><img src="{uri}" alt="Contoh foto dataset motif {escape(motif.capitalize())}" />'
        f"<figcaption>{escape(nama)}</figcaption></figure>"
        for uri, nama in foto
    )
    st.markdown(f'<div class="galeri-grid">{figure}</div>', unsafe_allow_html=True)


def render_kenali() -> None:
    bundle = load_model()
    versi = bundle.get("version", "v2")
    ambang = float(bundle.get("threshold", AMBANG))
    ood_ambang = float(bundle.get("ood_threshold", AMBANG_KEMIRIPAN))
    kartu = baca_json(CARD_PATH)

    with st.sidebar:
        st.subheader("Tentang")
        st.write(
            "Aplikasi ini hanya mengenal 6 motif. Foto yang tidak mirip kain, termasuk wajah "
            "dan tangkapan layar, ditolak tanpa diberi label motif."
        )
        st.write(f"Jika keyakinan di bawah {ambang:.0%}, program tidak memaksa menjawab.")
        st.divider()
        st.write(f"Versi model: `{versi}`")
        m = kartu.get("metrik_uji", {})
        f1_ci = m.get("macro_f1_ci95", [])
        if m:
            ci_teks = f" (95% CI {angka_id(f1_ci[0])}–{angka_id(f1_ci[1])})" if len(f1_ci) == 2 else ""
            st.write(f"Macro F1 uji: {angka_id(m.get('macro_f1', 0))}{ci_teks}")
            st.write(f"Coverage: {angka_id(m.get('coverage', 0))}")
        cv = kartu.get("metrik_cv", {}).get(kartu.get("model_terpilih", ""), {})
        if cv:
            st.write(
                f"CV 5-fold macro F1: {angka_id(cv.get('macro_f1', 0))} "
                f"± {angka_id(cv.get('std', 0))}"
            )
        st.write(f"Ambang keyakinan: {angka_id(ambang, 2)} · gerbang kain: {angka_id(ood_ambang, 2)}")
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
        return

    data = sumber.getvalue()
    try:
        im = Image.open(sumber)
        im.load()
    except Exception:
        st.error("Berkas ini tidak bisa dibaca sebagai gambar. Coba JPG atau PNG lain.")
        return

    abu = np.asarray(im.convert("L"), dtype=np.float32)
    alasan = validasi(min(im.size), len(data), float(abu.mean()), float(abu.std()))
    if alasan:
        for a in alasan:
            st.error(a)
        return

    bukan_kain = mungkin_bukan_kain(im)
    load_backbone()
    t0 = time.perf_counter()
    fitur = mobilenet_features(im)
    proba = bundle["pipeline"].predict_proba(fitur)[0]
    kelas = list(bundle["pipeline"].classes_)
    durasi = time.perf_counter() - t0
    durasi_catatan = f"{durasi * 1000:.0f} ms"

    urut = np.argsort(-proba)
    top3 = [(kelas[i], float(proba[i])) for i in urut[:3]]
    label, keyakinan = top3[0]

    centroids = bundle.get("centroids")
    if centroids is not None:
        kemiripan = kemiripan_maksimum(
            np.asarray(fitur, dtype=float).reshape(-1).tolist(),
            np.asarray(centroids, dtype=float).tolist(),
        )
    else:
        kemiripan = 1.0
    status, label_keluar = putuskan(
        label, keyakinan, kemiripan,
        ambang_yakin=ambang, ambang_kemiripan=ood_ambang,
    )

    hash_foto = hashlib.sha256(data).hexdigest()[:16]

    kol_kiri, kol_kanan = st.columns([1, 1])
    with kol_kiri:
        st.image(im, caption="Foto yang dianalisis", width="stretch")

    with kol_kanan:
        selisih_dua_teratas = top3[0][1] - top3[1][1]

        if bukan_kain:
            st.warning(
                "Sepertinya ini bukan foto kain (banyak latar putih). "
                "Coba foto kainnya saja dari dekat."
            )

        if status == "tidak_dikenali":
            st.error("Tidak dikenali — di luar enam motif")
            st.write(
                "Gambar ini tidak cukup mirip dengan enam motif batik yang dikenal. "
                "Kemungkinan ini bukan foto kain batik, kain polos, foto wajah, atau tangkapan layar. "
                "Model tidak memberi label motif."
            )
            st.caption(
                f"Kemiripan kain {angka_id(kemiripan)} · ambang {angka_id(ood_ambang, 2)}. "
                "Pastikan yang difoto kain batik dan isi bingkai dengan kain."
            )
        elif status == "tidak_yakin":
            st.warning("Tidak yakin")
            st.markdown(
                f'<div class="hasil-kartu"><div class="hasil-kicker">Keyakinan tertinggi · di bawah ambang {ambang:.0%}</div>'
                f'<div class="hasil-angka"><span class="hasil-persen">{keyakinan:.0%}</span>'
                f'<span class="hasil-motif">{escape(label.capitalize())}</span></div></div>',
                unsafe_allow_html=True,
            )
            st.write(
                "Model belum cukup yakin untuk memberi klaim motif. "
                "Coba foto lebih dekat dan pastikan kain mengisi sebagian besar bingkai."
            )
        else:
            st.success("Kemungkinan motif")
            st.markdown(
                f'<div class="hasil-kartu"><div class="hasil-kicker">Kemungkinan motif</div>'
                f'<div class="hasil-angka"><span class="hasil-persen">{keyakinan:.0%}</span>'
                f'<span class="hasil-motif">{escape(label.capitalize())}</span></div></div>',
                unsafe_allow_html=True,
            )
            st.write(INFO.get(label, ""))

    if status != "tidak_dikenali":
        if selisih_dua_teratas < 0.15 and status == "yakin":
            st.info(
                f"Hasilnya masih dekat dengan pilihan kedua ({top3[1][0].capitalize()}). "
                "Bandingkan bentuk motif secara visual sebelum menyimpulkan."
            )

        st.write("**Tiga kemungkinan teratas**")
        st.caption("Urutan ini adalah estimasi model, bukan kepastian identifikasi motif.")
        for nama, p in top3:
            st.progress(min(p, 1.0), text=f"{nama.capitalize()} — {p:.0%}")

    if status == "yakin":
        st.markdown(f"### Gambar lainnya di Batik {label.capitalize()}")
        st.caption(
            "Contoh foto motif yang sama dari dataset latih (Kaggle CC0). "
            "Bandingkan bentuk, arah, dan pengulangannya dengan foto Anda."
        )
        render_galeri(label, 6)
        st.button(
            f"Buka {label.capitalize()} di Ensiklopedia",
            key=f"ke_ensik_{label}",
            on_click=_buka_ensiklopedia,
            args=(label,),
        )

    catat_log(LOG_PATH, hash_foto, label_keluar, keyakinan, top3, versi, durasi, bukan_kain)

    st.caption(f"Diproses dalam {durasi_catatan} · model {versi} · hash {hash_foto}")
    uji = kartu.get("metrik_uji", {})
    f1_ci = uji.get("macro_f1_ci95", [])
    acc_ci = uji.get("akurasi_ci95", [])
    cv = kartu.get("metrik_cv", {}).get(kartu.get("model_terpilih", ""), {})
    if uji and len(f1_ci) == 2 and len(acc_ci) == 2 and cv:
        st.caption(
            f"Evaluasi model: macro F1 uji {angka_id(uji.get('macro_f1', 0))} "
            f"(95% CI {angka_id(f1_ci[0])}–{angka_id(f1_ci[1])}) dan akurasi "
            f"{angka_id(uji.get('akurasi', 0))} (95% CI {angka_id(acc_ci[0])}–{angka_id(acc_ci[1])}) "
            f"pada 39 foto uji; CV 5-fold {angka_id(cv.get('macro_f1', 0))} ± "
            f"{angka_id(cv.get('std', 0))}. Angka ini belum menjamin hasil untuk setiap foto lapangan."
        )
    else:
        st.caption(
            "Akurasi uji tertulis model ini: 82% pada 39 foto uji. "
            "Angka tersebut belum menjamin hasil untuk setiap foto lapangan."
        )

    feedback_key = f"feedback_{hash_foto}"
    if feedback_key not in st.session_state:
        st.write("**Apakah prediksi ini membantu?**")
        tombol_benar, tombol_salah = st.columns(2)
        with tombol_benar:
            if st.button("Prediksi benar", key=f"benar_{hash_foto}"):
                catat_feedback(hash_foto, "benar", label_keluar, keyakinan, versi)
                st.session_state[feedback_key] = "benar"
                st.rerun()
        with tombol_salah:
            if st.button("Prediksi salah", key=f"salah_{hash_foto}"):
                catat_feedback(hash_foto, "salah", label_keluar, keyakinan, versi)
                st.session_state[feedback_key] = "salah"
                st.rerun()
    else:
        st.success(f"Terima kasih, umpan balik dicatat: {st.session_state[feedback_key]}.")

    with st.expander("Lihat log prediksi"):
        if LOG_PATH.is_file():
            st.dataframe(pd.read_csv(LOG_PATH).tail(20), width="stretch", hide_index=True)
        else:
            st.write("Belum ada prediksi.")

    with st.expander("Lihat umpan balik pengguna"):
        if FEEDBACK_PATH.is_file():
            st.dataframe(pd.read_csv(FEEDBACK_PATH).tail(20), width="stretch", hide_index=True)
        else:
            st.write("Belum ada umpan balik.")


def render_detail_motif(motif: str) -> None:
    detail = MOTIF_DETAILS[motif]
    kartu = baca_json(CARD_PATH)
    split = baca_csv(PROCESSED_PATH / "split.csv")
    conf = baca_csv(PROCESSED_PATH / "confusion_uji.csv")
    recall = kartu.get("recall_uji_per_motif", {}).get(motif)
    image_uri, image_source, image_page = motif_image_data(motif)

    st.button("← Kembali ke Ensiklopedia", key="kembali_ensik", on_click=_kembali_ensiklopedia)

    st.markdown(
        f"""
        <section class="info-intro">
            <div class="info-eyebrow">Motif Nusantara</div>
            <h2>{escape(motif.capitalize())}</h2>
            <p>{escape(detail['ringkas'])}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    kol_foto, kol_teks = st.columns([1.05, 1])
    with kol_foto:
        kredit = (
            f'<a href="{image_page}" target="_blank" rel="noopener noreferrer">{image_source}</a>'
            if image_page else image_source
        )
        st.markdown(
            f'<img class="motif-foto-besar" src="{image_uri}" alt="{escape(detail["image_alt"])}" />'
            f'<p class="source-note">{kredit}</p>',
            unsafe_allow_html=True,
        )
    with kol_teks:
        st.markdown(f"**Ciri visual**  \n{detail['ciri']}")
        st.markdown(f"**Asal dan makna**  \n{detail['asal_makna']}")

        if not split.empty:
            hitung = split[split["motif"] == motif]["split"].value_counts()
            st.markdown(
                f'<div class="detail-meta"><span>train {int(hitung.get("train", 0))}</span>'
                f'<span>val {int(hitung.get("val", 0))}</span>'
                f'<span>test {int(hitung.get("test", 0))}</span></div>',
                unsafe_allow_html=True,
            )
        if recall is not None and not conf.empty:
            kolom = list(conf.columns[1:])
            conf = conf.set_index(conf.columns[0])
            tp = int(conf.loc[motif, motif]) if motif in conf.index else 0
            total_m = int(conf.loc[motif].sum()) if motif in conf.index else 0
            st.markdown(
                baris_bar(
                    "Recall uji",
                    float(recall),
                    f"{angka_id(float(recall))} ({tp}/{total_m} benar)",
                ),
                unsafe_allow_html=True,
            )
            if motif == "ceplok":
                st.caption(
                    "Ceplok adalah kelas paling rapuh di data uji (0,667): bentuk geometrisnya "
                    "bertabrakan dengan Parang, Tambal, dan Kawung. Model dilatih dari 269 foto hasil scrape, "
                    "belum diuji pada foto lapangan."
                )
            else:
                st.caption(
                    f"Recall uji {angka_id(float(recall))} berarti {tp} dari {total_m} foto uji motif ini "
                    "dikenali benar. Angka berasal dari 39 foto uji, jadi tetap ada ketidakpastian."
                )

    st.markdown(f"### Galeri dataset Batik {motif.capitalize()}")
    st.caption("Contoh foto dari dataset Kaggle (CC0). Foto asli tidak disimpan di repo; "
               "galeri ini muncul bila dataset tersedia secara lokal.")
    render_galeri(motif, 6)


def render_ensiklopedia() -> None:
    motif_terpilih = st.session_state.get("motif_detail")
    if motif_terpilih in MOTIF_DETAILS:
        render_detail_motif(motif_terpilih)
        return

    render_info_batik()


def _buka_ensiklopedia(motif: str) -> None:
    st.session_state["motif_detail"] = motif
    st.session_state["menu_radio"] = MENU_ENSIKLOPEDIA


def _kembali_ensiklopedia() -> None:
    st.session_state.pop("motif_detail", None)


def main() -> None:
    opsi = [MENU_DASHBOARD, MENU_KENALI, MENU_ENSIKLOPEDIA]
    menu = st.radio(
        "Menu utama",
        opsi,
        horizontal=True,
        label_visibility="collapsed",
        key="menu_radio",
    )
    render_hero()
    if menu == MENU_DASHBOARD:
        render_dashboard()
    elif menu == MENU_KENALI:
        render_kenali()
    else:
        render_ensiklopedia()


if __name__ == "__main__":
    main()
