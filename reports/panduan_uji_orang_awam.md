# Lembar uji orang awam — Checkpoint 2

Dipakai apa adanya saat menguji. Cukup 3 orang di luar kelas ini (bukan mahasiswa
Pembelajaran Mesin). Sekitar 3 menit per orang.

## Persiapan

1. Jalankan aplikasi:
   ```bash
   streamlit run app/streamlit_app.py
   ```
2. Siapkan 3 foto batik: satu yang jelas (mis. Parang), satu yang mirip dua motif (mis. Tambal),
   satu kain polos atau motif di luar 6 kelas.
3. Buka `reports/uji_orang_awam.csv` di Excel.

## Tugas yang diberikan (bacakan persis)

> "Coba pakai aplikasi ini. Tugasnya tiga: (1) unggah foto batik ini dan sebutkan motif yang
> ditebak aplikasi, (2) coba foto kedua ini, (3) coba foto yang terakhir. Setelah selesai,
> bilang bagian mana yang membingungkan."

Jangan menjelaskan cara pakai kecuali penguji bertanya. Yang diamati justru bagian yang membuat
mereka bertanya.

## Yang dicatat per penguji

| Kolom | Isi |
|---|---|
| `penguji` | Nama panggilan + usia, mis. "Bu Rina (48)" |
| `hubungan` | Hubungan dengan anggota, mis. "ibu", "tetangga", "mahasiswa akuntansi" |
| `tugas` | Apa yang dikerjakan, mis. "unggah 3 foto" |
| `berhasil` | `ya` / `sebagian` / `tidak` |
| `bagian_membingungkan` | Kalimat pendek, mis. "tidak tahu harus foto dari dekat atau jauh" |
| `kutipan` | Satu kalimat asli penguji, apa adanya |
| `yang_diubah` | Perubahan yang dilakukan setelah masukan itu |

## Setelah selesai

Kirim isi tabel ke anggota yang memegang laporan. Tabel ini masuk ke catatan PDF Checkpoint 2
sebagai bukti bagian (d), dan angkanya tidak boleh dikarang.
