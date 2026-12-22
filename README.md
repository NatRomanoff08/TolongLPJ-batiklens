# BatikLens

Klasifikasi 6 motif batik (Parang, Tambal, Ceplok, Megamendung, Sidomukti, Kawung) dari satu
foto kain. Proyek akhir mata kuliah Pembelajaran Mesin, Program Studi Informatika, Universitas
Bhinneka Nusantara.

Repositori ini memuat **Checkpoint 1** (data bersih, split, baseline) dan **Checkpoint 2**
(empat kandidat model, analisis kesalahan, prototipe Streamlit).

## Anggota

| Nama | NIM | Bagian |
|---|---|---|
| Maria Dealova Indah Natara | 241111004 | Data: metadata, split, augmentasi, foto uji lapangan, laporan |
| Nanda Rizky Ramadhani Wijaya | 241111007 | Model: baseline, MobileNetV2, 5-fold CV, evaluasi, model card |
| Aulia Gilang Rahmawan | 241111018 | Aplikasi: Streamlit, kontrak data, log prediksi, skenario demo |

## Sumber data

**Indonesian Batik Motifs** — <https://www.kaggle.com/datasets/dionisiusdh/indonesian-batik-motifs>
(Kaggle, lisensi CC0). 983 foto JPG dalam 20 folder kelas; satu folder = satu label.

Dari 20 kelas hanya 6 yang dipakai, yaitu kelas yang berupa nama motif dengan bentuk khas.
Kelas berupa nama daerah (Bali, Lasem, Pekalongan) atau teknik/warna (Celup, Sogan) dibuang
karena satu kain bisa benar pada dua label sekaligus.

Dataset tidak disimpan di repo (262 MB). Unduh dengan salah satu cara:

```bash
# cara 1: Kaggle CLI (butuh ~/.kaggle/kaggle.json dari Kaggle > Settings > API)
kaggle datasets download -d dionisiusdh/indonesian-batik-motifs
unzip archive.zip -d data/raw/indonesian-batik-motifs

# cara 2: unduh ZIP lewat browser, ekstrak ke folder yang sama
```

Struktur yang diharapkan: `data/raw/indonesian-batik-motifs/batik-parang/1.jpg`, dst.

## Cara menjalankan

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

Notebook dijalankan berurutan, karena yang kedua memakai split dari yang pertama:

1. `notebooks/01_data_clean_baseline.ipynb` — data bersih, split, baseline (sekitar 1 menit).
2. `notebooks/02_model_error_prototype.ipynb` — empat kandidat model, analisis kesalahan,
   simpan model (sekitar 1 menit bila cache fitur ada, 2 menit bila belum).

Keduanya berjalan di CPU, tanpa GPU dan tanpa internet (kecuali unduh bobot MobileNetV2
sekali di awal; setelah itu `models/mobilenet_v2_imagenet.pth` dipakai ulang).

## Struktur repo

```
notebooks/01_data_clean_baseline.ipynb   data bersih + split + baseline
notebooks/02_model_error_prototype.ipynb empat kandidat + CV + uji + analisis kesalahan
app/streamlit_app.py                     prototipe demo
.streamlit/config.toml                   mode toolbar minimal
models/batiklens_v2.joblib               pipeline terpilih (MobileNetV2 + LogReg)
models/mobilenet_v2_imagenet.pth         bobot backbone, untuk offline
models/model_card_v2.json                model card: kelas, seed, metrik, batasan
data/processed/metadata_clean.csv        tabel metadata final
data/processed/cleaning_log.csv          tiap langkah pembersihan + alasan + shape
data/processed/group_map.csv             foto -> grup kain (untuk split per entitas)
data/processed/split.csv                 pembagian train/val/test final
data/processed/baseline_table.csv        angka baseline Checkpoint 1
data/processed/model_table_v2.csv        angka tabel model Checkpoint 2
data/processed/kesalahan_validasi.csv    sepuluh kesalahan terbesar di validasi
data/processed/confusion_validasi.csv    confusion matrix validasi
reports/catatan_checkpoint1.pdf          catatan 1 halaman Checkpoint 1
reports/catatan_checkpoint2.pdf          catatan 1 halaman Checkpoint 2
reports/analisis_baseline.md             analisis baseline
reports/kesalahan_validasi.png           montase 10 kesalahan
reports/prototipe.png                    tangkapan layar: kasus yakin
reports/prototipe_tidak_yakin.png        tangkapan layar: kasus di bawah ambang
reports/panduan_uji_orang_awam.md        lembar kerja uji orang awam
reports/uji_orang_awam.csv               tabel hasil uji orang awam
```

## Data bersih

`df.shape` awal `(983, 3)` — seluruh dataset, sebelum disaring.

| # | Langkah | Alasan | Baris |
|---|---|---|---|
| 1 | Saring 6 kelas motif | label asli bercampur motif/daerah/teknik, target ambigu | 983 → 286 |
| 2 | Pemeriksaan integritas | buka tiap file: rusak, mode warna, ukuran, hash | 286 → 286 |
| 3 | Buang file rusak | 1 JPG tidak bisa didekode | 286 → 285 |
| 4 | Buang duplikat byte identik | 8 pasang byte sama dengan **label berbeda** | 285 → 269 |
| 5 | Buang nilai kosong | baris tanpa path/label/ukuran tidak bisa dipakai | 269 → 269 |
| 6 | Cek path ada di disk | agar notebook bisa dijalankan ulang | 269 → 269 |
| 7 | Tandai resolusi rendah / non-RGB | 12 foto < 224 px di-upscale, 10 foto bukan RGB dikonversi | 269 → 269 |

`df.shape` akhir `(269, 15)` — 269 foto, 6 kelas, 12 kolom tambahan hasil pemeriksaan.

Langkah 2.8 notebook 01 (PCA + Isolation Forest + aturan latar putih): 23 foto berlatar putih >45% ditandai sebagai kandidat non-kain (foto model/kemeja, sketsa) di `data/processed/kandidat_non_kain.csv`. Tidak ada baris dihapus agar split CP2 tetap sama. Di validasi CP2, 4 dari 10 kesalahan adalah gambar non-kain.

Temuan penting: 8 pasang file identik berlabel `ceplok` vs `kawung`/`parang`. Label mana yang
benar tidak bisa dipastikan, jadi keduanya dibuang. Ini bukti bahwa split per baris akan bocor.

## Pembagian data jujur

1. Data uji disisihkan lebih dulu, sebelum fitur dipilih dan sebelum model dilatih.
2. Tidak ada komponen waktu pada dataset ini, sehingga aturan "split berdasarkan waktu" tidak
   berlaku. Dinyatakan eksplisit, bukan dilewati diam-diam.
3. Split dilakukan **per entitas**, bukan per baris. Entitas = kain sumber. Foto-foto dari kain
   yang sama dideteksi dengan dHash 64-bit (jarak Hamming ≤ 10) lalu dikelompokkan: 269 foto
   menjadi 226 grup. Seluruh grup masuk ke satu split saja.

Hasil: train 192 / validasi 38 / uji 39 foto, semua 6 kelas hadir di tiap split, dan tidak ada
grup yang muncul di dua split (diperiksa dengan `assert` di notebook).

## Tabel baseline (Checkpoint 1)

Metrik utama macro F1. CV = 5-fold `StratifiedGroupKFold` pada data latih saja (192 foto).
Data uji (39 foto) dinilai sekali setelah semua pilihan selesai.

| model | CV macro F1 | CV akurasi | test macro F1 | test akurasi |
|---|---|---|---|---|
| Dummy (`most_frequent`) | 0,053 ± 0,003 | 0,188 ± 0,012 | 0,051 | 0,179 |
| Histogram warna 48-dim + Logistic Regression | 0,255 ± 0,044 | 0,272 ± 0,072 | 0,393 | 0,462 |

Kedua model berada di dalam `Pipeline`. Baseline ini sengaja lemah: histogram warna tidak
menangkap bentuk motif. Tambal dan Kawung tidak pernah dikenali (recall 0) — pola geometrisnya
mirip Ceplok. Model utama harus jelas mengalahkan angka ini.

## Tabel model (Checkpoint 2)

Empat kandidat baru dibandingkan baseline di atas. Semua pemilihan memakai 5-fold
`StratifiedGroupKFold` pada 192 foto latih; data uji dibuka satu kali untuk model terpilih.

| kandidat | CV macro F1 | CV akurasi | uji macro F1 |
|---|---|---|---|
| **K4: MobileNetV2 + LogReg** (terpilih) | **0,680 ± 0,073** | 0,693 ± 0,082 | **0,824** |
| K3: MobileNetV2 + SVM RBF | 0,615 ± 0,141 | 0,614 ± 0,134 | — |
| K1: HOG + warna + SVM RBF | 0,523 ± 0,051 | 0,552 ± 0,059 | — |
| K2: HOG + warna + HistGradientBoosting | 0,436 ± 0,042 | 0,464 ± 0,046 | — |
| Baseline C1: warna 48-dim + LogReg | 0,255 ± 0,044 | 0,272 ± 0,072 | 0,393 |

Model terpilih: MobileNetV2 (backbone ImageNet dibekukan) + Logistic Regression. Pada 39 foto
uji: macro F1 0,824, akurasi 0,821, recall terendah 0,667 (Ceplok), coverage 0,846 pada ambang
0,60, akurasi 0,848 untuk foto yang dijawab. Naik 0,43 poin macro F1 dibanding baseline.

## Menjalankan prototipe

Butuh dua berkas yang sudah ada di repo: `models/batiklens_v2.joblib` dan
`models/mobilenet_v2_imagenet.pth` (8,7 MB). Tidak butuh internet setelah keduanya ada.

```bash
streamlit run app/streamlit_app.py
```

Jika `streamlit` tidak dikenali sebagai perintah terminal, jalankan melalui Python:

```bash
py -3 -m pip install -r requirements.txt
py -3 -m streamlit run app/streamlit_app.py
```

Alternatif untuk environment yang menggunakan npm:

```bash
npm start
```

Buka `http://localhost:8501`. Dua cara input: tab **Kamera** atau tab **Unggah foto**.

| Kasus | Tangkapan layar |
|---|---|
| Foto Parang, keyakinan tinggi | `reports/prototipe.png` |
| Foto Tambal yang ambigu, di bawah ambang 0,60 | `reports/prototipe_tidak_yakin.png` |

Untuk penggunaan nyata, aplikasi menampilkan panduan foto, memperingatkan kemungkinan latar putih atau
kain polos, membandingkan margin dua tebakan teratas, dan mencatat umpan balik pengguna sebagai
`benar` atau `salah` dalam `prediction_feedback.csv`. Foto asli tidak disimpan.

Menu **Tentang Batik** memuat pengenalan batik dan enam motif. Foto contoh dari dataset Kaggle
digunakan bila dataset tersedia secara lokal; jika tidak, lima foto lokal dari Wikimedia Commons
ditampilkan bersama kredit dan lisensinya. Untuk Sidomukti, gunakan ilustrasi lokal karena belum
ada foto dengan lisensi yang dapat diverifikasi. Ilustrasi SVG tersedia di `app/assets/motifs/`.

Kredit foto Wikimedia Commons:

| Motif | Kredit dan lisensi | Sumber |
|---|---|---|
| Parang | Alteaven, CC BY-SA 3.0 | <https://commons.wikimedia.org/wiki/File:Batik_pedalaman_-_parang_klithik.JPG> |
| Tambal | Nationaal Museum van Wereldculturen, CC BY 4.0 | <https://commons.wikimedia.org/wiki/File:Collectie_NMvWereldculturen,_TM-828-1,_Wikkelrok,_%27Wikkelrok_met_tambal_patroon%27,_Raden_Ajoe_Soediro_Winotoderdjo,_voor_1933.jpg> |
| Ceplok | Bantul Regency Government, public domain | <https://commons.wikimedia.org/wiki/File:Ceplok_Kembang_Kates.jpg> |
| Megamendung | Gunarta, CC BY-SA 4.0 | <https://commons.wikimedia.org/wiki/File:Batik_Mega_Mendung.jpg> |
| Kawung | Alteaven, CC BY-SA 3.0 | <https://commons.wikimedia.org/wiki/File:Batik_pattern_-_kawung.jpg> |

Kontrak input: JPG/PNG, sisi terpendek ≥ 224 px, ≤ 5 MB. Input di luar ketentuan ditolak dengan
pesan yang jelas. Kontrak output: `{label, confidence, top3, versi_model}`; label salah satu dari
6 motif atau "tidak yakin". Jika latar putih foto melebihi 45% (aturan yang sama dengan
notebook 01 langkah 2.8, lihat `app/kontrak.py`), aplikasi menampilkan peringatan bahwa foto
mungkin bukan kain. Prediksi tetap ditampilkan; ini hanya peringatan. Setiap prediksi dicatat ke
`prediction_log.csv` (waktu, hash foto, label, keyakinan, top-3, versi model, durasi,
`peringatan_non_kain`). Foto pengunjung tidak disimpan, hanya hash-nya.

## Pembagian commit

Setiap anggota wajib punya commit sendiri di repo ini.

- **Maria** — notebook 01 bagian data dan split, catatan PDF, prototipe Streamlit.
- **Nanda** — notebook 02 bagian model dan evaluasi, `model_card_v2.json`, analisis kesalahan.
- **Aulia** — `app/streamlit_app.py`, kontrak data, log prediksi, `README.md`.

Cara: clone repo, ubah bagian sendiri, commit dengan pesan jelas, lalu push ke branch
masing-masing dan buka pull request.
