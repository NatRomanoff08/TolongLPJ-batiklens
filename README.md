# BatikLens

Klasifikasi 6 motif batik (Parang, Tambal, Ceplok, Megamendung, Sidomukti, Kawung) dari satu
foto kain. Proyek akhir mata kuliah Pembelajaran Mesin, Program Studi Informatika, Universitas
Bhinneka Nusantara.

Repositori ini berisi tahap **Checkpoint 1**: data bersih, pembagian data jujur, dan tabel
baseline. Model utama (MobileNetV2) dan aplikasi Streamlit dikerjakan pada tahap berikutnya.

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

Buka `notebooks/01_data_clean_baseline.ipynb` dan jalankan semua sel dari atas ke bawah
(sekitar 1 menit, tanpa GPU). Hasil tersimpan di `data/processed/`.

## Struktur repo

```
notebooks/01_data_clean_baseline.ipynb   data bersih + split + baseline (sumber semua angka)
data/processed/metadata_clean.csv        tabel metadata final
data/processed/cleaning_log.csv          tiap langkah pembersihan + alasan + shape
data/processed/group_map.csv             foto -> grup kain (untuk split per entitas)
data/processed/split.csv                 pembagian train/val/test final
data/processed/baseline_table.csv        angka tabel baseline
reports/analisis_baseline.md             analisis hasil baseline (confusion matrix, penyebab gagal)
reports/catatan_checkpoint1.pdf          catatan 1 halaman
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

## Tabel baseline

Metrik utama macro F1. CV = 5-fold `StratifiedGroupKFold` pada data latih saja (192 foto).
Data uji (39 foto) dinilai sekali setelah semua pilihan selesai.

| model | CV macro F1 | CV akurasi | test macro F1 | test akurasi |
|---|---|---|---|---|
| Dummy (`most_frequent`) | 0,053 ± 0,003 | 0,188 ± 0,012 | 0,051 | 0,179 |
| Histogram warna 48-dim + Logistic Regression | 0,255 ± 0,044 | 0,272 ± 0,072 | 0,393 | 0,462 |

Kedua model berada di dalam `Pipeline`. Baseline ini sengaja lemah: histogram warna tidak
menangkap bentuk motif. Tambal dan Kawung tidak pernah dikenali (recall 0) — pola geometrisnya
mirip Ceplok. Model utama harus jelas mengalahkan angka ini.

## Pembagian commit

Setiap anggota wajib punya commit sendiri di repo ini.

- **Maria** — `notebooks/01_data_clean_baseline.ipynb` bagian 1–3 (sumber data, pembersihan,
  split) dan `reports/catatan_checkpoint1.md`.
- **Nanda** — `notebooks/01_data_clean_baseline.ipynb` bagian 4 (baseline, CV, evaluasi) dan
  `data/processed/baseline_table.csv`.
- **Aulia** — `README.md`, `requirements.txt`, dan bagian "cara menjalankan".

Cara: clone repo, ubah bagian sendiri, commit dengan pesan jelas, lalu push ke branch
masing-masing dan buka pull request.