# Project Individu STKI — Perbandingan TF, TF-IDF, Okapi BM25, & Pengaruh Preprocessing

Eksperimen implementasi nyata **Sistem Temu Kembali Informasi (STKI)** menggunakan Python pada dataset **20 Newsgroups** (6 kategori topik) dengan 13 konfigurasi (`E0–E12`).

## Struktur Project

```text
.
├── run_experiments.py          # Script utama untuk menjalankan E0-E12 & generate tabel/grafik
├── LAPORAN_ANALISIS.md         # Laporan analisis lengkap + panduan presentasi Q&A
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Download/load 20 Newsgroups & split konsisten (seed=42)
│   ├── preprocessing.py        # Case folding, cleaning, tokenisasi, stopwords, Porter Stemmer
│   ├── models.py               # Inverted Index, TF + Cosine, TF-IDF + Cosine, Okapi BM25
│   └── metrics.py              # Precision@K, MAP@K, MRR, nDCG@K
├── data/
│   └── 20news-bydate.tar.gz    # Arsip resmi 20 Newsgroups (diunduh otomatis)
└── outputs/
    ├── tabel_perbandingan_validasi.csv
    ├── tabel_evaluasi_test.csv
    ├── grafik_1_pengaruh_preprocessing.png
    ├── grafik_2_hyperparameter_bm25.png
    ├── grafik_3_perbandingan_akhir_test.png
    ├── contoh_hasil_pencarian.txt
    └── results_summary.json
```

## Cara Menjalankan

Pastikan Python 3.10+ dengan pustaka `numpy`, `scipy`, `pandas`, dan `matplotlib` tersedia, lalu jalankan:

```powershell
python run_experiments.py
```

Seluruh tabel `.csv`, grafik `.png`, dan contoh hasil pencarian akan otomatis diperbarui di folder `outputs/`.
