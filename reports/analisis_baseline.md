# Analisis baseline

Semua angka di sini keluar dari `notebooks/01_data_clean_baseline.ipynb`, bagian 4.
Data uji tidak dipakai untuk memilih model apa pun; angkanya dinilai satu kali di akhir.

## Hasil

| model | CV macro F1 | CV akurasi | test macro F1 | test akurasi |
|---|---|---|---|---|
| Dummy (`most_frequent`) | 0,053 ± 0,003 | 0,188 ± 0,012 | 0,051 | 0,179 |
| Histogram warna 48-dim + Logistic Regression | 0,255 ± 0,044 | 0,272 ± 0,072 | 0,393 | 0,462 |

- Dummy bekerja sesuai definisinya: satu kelas selalu dipilih, sehingga lima kelas lain
  mendapat F1 0. Akurasinya 0,18 karena kelas terbesar (Tambal, 50 foto) hanya 18% dari data.
- Histogram warna naik 0,20 poin macro F1 di CV dan 0,34 poin di data uji. Arahnya benar,
  besarnya belum cukup untuk target 0,85.

## Di mana model sederhana gagal

Recall per kelas pada data uji (39 foto):

| motif | precision | recall | F1 | support |
|---|---|---|---|---|
| parang | 0,444 | 0,571 | 0,500 | 7 |
| tambal | 0,000 | 0,000 | 0,000 | 7 |
| ceplok | 0,444 | 0,667 | 0,533 | 6 |
| megamendung | 0,700 | 1,000 | 0,824 | 7 |
| sidomukti | 0,500 | 0,500 | 0,500 | 6 |
| kawung | 0,000 | 0,000 | 0,000 | 6 |

Kesalahan yang berulang:

- Kawung 3 kali ditebak Parang, 2 kali Megamendung.
- Tambal 3 kali ditebak Ceplok, 2 kali Kawung.
- Megamendung tidak pernah salah: warnanya paling khas (biru bergradasi), dan histogram warna
  memang menangkap warna, bukan bentuk.

Kawung, Ceplok, dan Tambal sama-sama pola geometris berulang dengan warna dominan gelap.
Histogram 48 dimensi membuang seluruh informasi susunan piksel, sehingga ketiganya tidak bisa
dibedakan. Ini bukan bug, ini batas dari fitur yang dipakai.

## Konsekuensi untuk model utama

- Fitur warna saja tidak cukup. MobileNetV2 harus menangkap bentuk dan tekstur motif.
- Selisih terhadap baseline diukur dari 0,393 (macro F1 uji), bukan dari nol. Target proposal
  ≥ 0,85 berarti harus menaikkan sekitar 0,46 poin.
- Batas atas akurasi tidak 1,0: ada 13 grup duplikat yang memuat lebih dari satu kelas, jadi
  sebagian foto memang ambigu secara label (lihat bagian kendala pada catatan Checkpoint 1).
- Angka uji hanya dari 39 foto, sehingga satu kesalahan menggeser macro F1 sekitar 0,02.
  Karena itu CV berkelompok (192 foto) dilaporkan bersama simpangan bakunya.

Nanda Rizky Ramadhani Wijaya — 241111007
