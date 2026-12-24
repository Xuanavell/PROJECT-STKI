# Laporan Eksperimen & Analisis Performa Sistem Temu Kembali Informasi (STKI)

**Judul Project:** Perbandingan Metode Pembobotan Term (TF, TF-IDF, dan Okapi BM25) serta Pengaruh Preprocessing terhadap Performa Pencarian Dokumen  
**Kategori:** Pilihan 1 – Eksperimen dan Analisis Performa Model AI  
**Bahasa Pemrograman:** Python 3.11 (NumPy, SciPy, Pandas, Matplotlib)

---

## 1. Dataset dan Rancangan Pembagian Data

- **Dataset:** **20 Newsgroups** (arsip resmi `20news-bydate.tar.gz`, sumber: `https://ndownloader.figshare.com/files/5975967`, setara dengan `sklearn.datasets.fetch_20newsgroups`).
- **Kategori yang Dipilih (6 topik berbeda):**
  1. `comp.graphics` (grafika komputer)
  2. `rec.autos` (otomotif)
  3. `rec.sport.baseball` (olahraga bisbol)
  4. `sci.med` (medis/kesehatan)
  5. `sci.space` (antariksa)
  6. `talk.politics.guns` (kebijakan senjata)
- **Pembersihan Korpus:** Header email, footer/signature, dan kutipan balasan (*quoted text*) dibuang dari seluruh dokumen korpus, serta dokumen yang terlalu pendek (< 20 kata setelah pembersihan) disaring agar evaluasi murni menguji isi dokumen.
- **Pembagian Data Konsisten (`random_state = 42`, stratified per kategori):**
  - **Korpus Dokumen (Index) – 80%:** **4.194 dokumen** (rata-rata 191,07 kata/dokumen; rincian: `comp.graphics` 695, `rec.autos` 700, `rec.sport.baseball` 671, `sci.med` 737, `sci.space` 729, `talk.politics.guns` 662).
  - **Validation Queries – 10%:** **524 kueri** (digunakan untuk membandingkan seluruh konfigurasi `E0–E12` dan memilih hyperparameter terbaik).
  - **Test Queries – 10%:** **524 kueri** (belum pernah dilihat saat tuning, digunakan khusus untuk evaluasi akhir secara adil).
- **Definisi Relevansi (Ground Truth):** Dokumen hasil pencarian dianggap **relevan (1)** apabila berasal dari kategori topik yang sama dengan kueri, dan **tidak relevan (0)** jika berbeda. Dokumen sumber kueri tidak pernah masuk ke dalam korpus indeks sehingga tidak terjadi kebocoran data (*data leakage*).

---

## 2. Metode dan Algoritma yang Diimplementasikan

Seluruh algoritma inti STKI diimplementasikan secara transparan di folder `src/`:

1. **Preprocessing (`src/preprocessing.py`):**
   - *Case folding* (huruf kecil) & pembersihan URL, email, tanda baca, dan angka.
   - Tokenisasi (kata alfabet minimal 2 huruf).
   - *Stopword removal* (daftar stopword bahasa Inggris).
   - *Stemming* menggunakan algoritma **Porter Stemmer (Porter, 1980)** dalam Python murni.
   - Pembentukan n-gram `(1, 1)` atau `(1, 2)`.
2. **Inverted Index & Model Pencarian (`src/models.py`):**
   - **Inverted Index:** memetakan setiap term ke daftar `(doc_id, tf)` beserta panjang dokumen dan `df(t)`.
   - **Baseline — TF + Cosine Similarity (`TFRetrieval`):** bobot frekuensi term mentah dengan kemiripan kosinus (normalisasi L2).
   - **TF-IDF + Cosine Similarity (`TFIDFRetrieval`):** Smooth IDF $\text{idf}(t) = \ln\left(\frac{N+1}{df(t)+1}\right) + 1$, dengan variasi `sublinear_tf` ($1 + \ln(\text{tf})$) dan n-gram.
   - **Okapi BM25 (`BM25Retrieval`):**
     $$\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
     dengan variasi hyperparameter `k1` (saturasi frekuensi term) dan `b` (normalisasi panjang dokumen).
3. **Metrik Evaluasi (`src/metrics.py`):**
   - `Precision@5 (P@5)`, `Precision@10 (P@10)`, `MAP@10` (Mean Average Precision), `MRR` (Mean Reciprocal Rank), `nDCG@10` (Normalized Discounted Cumulative Gain), serta waktu pencarian rata-rata per kueri (`AvgQueryMs`).

---

## 3. Hasil Eksperimen

### A. Tabel Perbandingan Seluruh Konfigurasi pada Validation Set (524 Kueri)

| ID | Tahap | Metode | Konfigurasi | Vocab | Query (ms) | P@5 | P@10 | MAP@10 | MRR | nDCG@10 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E0** | Baseline | TF | TF + Cosine (Minimal: lowercase + tokenisasi) | 35.893 | 2,267 | 0,3939 | 0,3553 | 0,5283 | 0,6089 | 0,6579 |
| **E1** | Preprocessing | TF-IDF | TF-IDF Minimal (tanpa stopword & stemming) | 35.893 | 2,517 | 0,7695 | 0,7111 | 0,8341 | 0,9097 | 0,9058 |
| **E2** | Preprocessing | TF-IDF | TF-IDF + Stopword Removal | 35.723 | 1,596 | 0,7656 | 0,7088 | 0,8351 | 0,9026 | 0,9046 |
| **E3** | Preprocessing | TF-IDF | TF-IDF + Stopword + Porter Stemming | 25.151 | 1,543 | 0,7767 | 0,7319 | 0,8374 | 0,9028 | 0,9051 |
| **E4** | TF-IDF Tuning | TF-IDF | TF-IDF Full + `sublinear_tf=True` `(1,1)` | 12.726 | 1,552 | 0,7653 | 0,7158 | 0,8332 | 0,9047 | 0,9041 |
| **E5** | TF-IDF Tuning | TF-IDF | TF-IDF Full + `sublinear_tf` + Bigram `(1,2)` | 55.217 | 1,887 | 0,7443 | 0,6985 | 0,8144 | 0,8826 | 0,8901 |
| **E6** | BM25 (`k1`) | BM25 | BM25 (`k1=0.5`, `b=0.75`) | 12.726 | 0,314 | 0,7939 | 0,7448 | 0,8578 | 0,9217 | 0,9191 |
| **E7** | BM25 (`k1`) | BM25 | BM25 (`k1=1.2`, `b=0.75`) | 12.726 | 0,305 | 0,7939 | 0,7412 | 0,8543 | 0,9217 | 0,9168 |
| **E8** | BM25 (`k1`) | BM25 | BM25 (`k1=1.5`, `b=0.75`) | 12.726 | 0,314 | 0,7920 | 0,7380 | 0,8514 | 0,9216 | 0,9146 |
| **E9** | BM25 (`k1`) | BM25 | BM25 (`k1=2.0`, `b=0.75`) | 12.726 | 0,286 | 0,7878 | 0,7382 | 0,8489 | 0,9195 | 0,9132 |
| **E10** | BM25 (`b`) | BM25 | BM25 (`k1=1.5`, `b=0.0`) | 12.726 | 0,299 | 0,6336 | 0,5779 | 0,7304 | 0,8239 | 0,8285 |
| **E11** | **BM25 (`b`)** | **BM25** | **BM25 (`k1=1.5`, `b=0.5`) — Terbaik** | **12.726** | **0,290** | **0,8023** | **0,7521** | **0,8618** | **0,9284** | **0,9217** |
| **E12** | BM25 (`b`) | BM25 | BM25 (`k1=1.5`, `b=1.0`) | 12.726 | 0,310 | 0,7733 | 0,7225 | 0,8369 | 0,9095 | 0,9045 |

### B. Evaluasi Akhir pada Test Set (524 Kueri Belum Pernah Dilihat)

Berdasarkan skor terbaik per metode pada Validation Set (`E0`, `E3`, dan `E11`), dilakukan pengujian akhir pada Test Set:

| ID | Metode | Konfigurasi | Vocab | Query (ms) | P@5 | P@10 | MAP@10 | MRR | nDCG@10 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E0** | Baseline TF | TF + Cosine (Minimal) | 35.893 | 2,181 | 0,3912 | 0,3489 | 0,5372 | 0,6118 | 0,6614 |
| **E3** | TF-IDF Terbaik | TF-IDF + Stopword + Porter Stemming | 25.151 | 1,499 | 0,7546 | 0,7040 | 0,8240 | 0,9009 | 0,8971 |
| **E11** | **BM25 Terbaik** | **BM25 (`k1=1.5`, `b=0.5`)** | **12.726** | **0,300** | **0,7847** | **0,7395** | **0,8425** | **0,9059** | **0,9051** |

### C. Visualisasi Grafik

Semua grafik tersimpan resolusi tinggi (300 DPI) di folder `outputs/`:
1. `outputs/grafik_1_pengaruh_preprocessing.png` — Pengaruh pembobotan, preprocessing, dan variasi TF-IDF (`E0–E5`).
2. `outputs/grafik_2_hyperparameter_bm25.png` — Sensitivitas hyperparameter `k1` dan `b` pada Okapi BM25 (`E6–E12`).
3. `outputs/grafik_3_perbandingan_akhir_test.png` — Perbandingan akhir Baseline TF vs TF-IDF Terbaik vs BM25 Terbaik pada Test Set.

---

## 4. Analisis Hasil Eksperimen

1. **Dampak Pembobotan IDF (`E0` → `E1`):**
   - Pada Baseline `E0` (TF murni), `P@10` hanya **0,3553** dan `MAP@10` **0,5283**. Penyebabnya adalah kata umum berfrekuensi tinggi (*the, and, to, of, in*) mendominasi perhitungan dot product sehingga dokumen yang panjang atau banyak mengandung kata umum mendapat skor kemiripan tinggi walaupun beda topik.
   - Begitu faktor **IDF** diterapkan pada `E1`, `P@10` melonjak drastis menjadi **0,7111** (+0,3558) dan `MAP@10` naik ke **0,8341** (+0,3058), karena IDF otomatis menekan bobot kata yang muncul di hampir seluruh dokumen dan menonjolkan kata kunci pembeda topik.

2. **Pengaruh Preprocessing: Stopword Removal & Porter Stemming (`E1` → `E2` → `E3`):**
   - **Stopword Removal (`E2`):** `MAP@10` sedikit meningkat (`0,8341 → 0,8351`), sementara waktu pencarian turun signifikan dari **2,52 ms → 1,60 ms** (36% lebih cepat) karena token tidak bermakna tidak lagi ikut dihitung. Perbedaan akurasi yang kecil wajar terjadi karena IDF pada `E1` sebenarnya sudah memberi bobot rendah pada stopword.
   - **Porter Stemming (`E3`):** Memberikan peningkatan nyata pada `P@5` (`0,7656 → 0,7767`), `P@10` (`0,7088 → 0,7319`, +2,31 poin), dan `MAP@10` (`0,8351 → 0,8374`), sekaligus **memangkas ukuran kosakata sebesar 29,6%** (`35.723 → 25.151` term). Stemming menyatukan variasi morfologi kata (mis. *render, rendered, rendering* → *render*) sehingga pencocokan kueri-dokumen meningkat.

3. **Pengaruh `sublinear_tf` dan Bigram pada TF-IDF (`E4` & `E5`):**
   - Penambahan **Bigram `(1,2)` (`E5`)** justru menurunkan `MAP@10` (`0,8374 → 0,8144`) dan menggandakan ukuran kosakata menjadi **55.217 term**. Pada dokumen diskusi/email yang gaya bahasanya beragam, frasa 2 kata persis jarang berulang identik antara kueri dan dokumen relevan, sehingga bigram yang jarang (*sparse*) justru mengencerkan normalisasi L2 Cosine Similarity.

4. **Pengaruh Hyperparameter Okapi BM25 (`k1` dan `b`) (`E6`–`E12`):**
   - **Hyperparameter `k1` (saturasi TF):** Pada `b = 0,75`, nilai `k1` yang lebih kecil (`0,5` dan `1,2`) menghasilkan `MAP@10` sedikit lebih tinggi (`0,8578` dan `0,8543`) dibandingkan `k1 = 2,0` (`0,8489`). Artinya, pada korpus artikel diskusi yang kadang mengulang satu kata berkali-kali, saturasi TF yang lebih cepat mencegah dominasi satu term saja.
   - **Hyperparameter `b` (normalisasi panjang dokumen):** Menghasilkan **pola kurva puncak (inverted-U)** yang sangat jelas:
     - Saat **`b = 0,0` (`E10`, tanpa normalisasi panjang)**, performa jatuh drastis (`P@10 = 0,5779`, `MAP@10 = 0,7304`) karena dokumen yang sangat panjang otomatis punya peluang jauh lebih besar mencocokkan kata kueri.
     - Saat **`b = 0,5` (`E11`, normalisasi moderat)**, performa mencapai **puncak tertinggi di seluruh eksperimen** (`P@5 = 0,8023`, `P@10 = 0,7521`, `MAP@10 = 0,8618`, `MRR = 0,9284`, `nDCG@10 = 0,9217`).
     - Saat **`b = 1,0` (`E12`, penalti panjang penuh)**, performa kembali turun (`MAP@10 = 0,8369`) karena dokumen panjang yang memang informatif terkena penalti terlalu berat.

5. **Keunggulan Model Terbaik (`E11` — BM25 `k1=1.5, b=0.5`) pada Test Set:**
   - Pada Test Set, **BM25 (`E11`)** unggul di **seluruh metrik** dibandingkan TF-IDF Terbaik (`E3`) dan Baseline TF (`E0`):
     - `P@5`: **0,7847** (vs TF-IDF `0,7546`, Baseline TF `0,3912`)
     - `P@10`: **0,7395** (vs TF-IDF `0,7040`, Baseline TF `0,3489`)
     - `MAP@10`: **0,8425** (vs TF-IDF `0,8240`, Baseline TF `0,5372`)
     - `MRR`: **0,9059** (vs TF-IDF `0,9009`, Baseline TF `0,6118`)
     - `nDCG@10`: **0,9051** (vs TF-IDF `0,8971`, Baseline TF `0,6614`)
   - **Efisiensi Komputasi:** BM25 (`E11`) memproses pencarian hanya dalam **0,30 ms/kueri** — **5× lebih cepat** dari TF-IDF (`1,50 ms`) dan **7× lebih cepat** dari Baseline TF (`2,18 ms`), dengan ukuran indeks 64,5% lebih kecil (`12.726` vs `35.893` term).
   - **Uji Kueri Manual (`outputs/contoh_hasil_pencarian.txt`):** Pada 6 kueri kata kunci manual (1 per topik), BM25 (`E11`) mencapai **Precision@5 = 1,00 (5/5 relevan)** pada seluruh 6 kategori.

---

## 5. Kesimpulan

1. Implementasi algoritma pembobotan STKI sangat menentukan kualitas pencarian: beralih dari **TF mentah (`E0`)** ke **TF-IDF (`E3`)** menaikkan `MAP@10` di Test Set sebesar **+0,2868**, dan beralih ke **Okapi BM25 (`E11`)** kembali meningkatkannya menjadi **0,8425** (+0,3053 di atas baseline).
2. Kombinasi preprocessing **Stopword Removal + Porter Stemming** terbukti meningkatkan presisi sekaligus memperkecil kosakata dan mempercepat pencarian.
3. Hyperparameter **`b`** (normalisasi panjang dokumen) pada Okapi BM25 merupakan parameter paling sensitif pada korpus 20 Newsgroups; nilai moderat **`b = 0,5`** dengan **`k1 = 1,5`** memberikan keseimbangan terbaik antara kualitas ranking dan kecepatan pencarian.

---

## 6. Panduan Cepat Presentasi & Antisipasi Pertanyaan Dosen

Jika dosen bertanya saat presentasi, ini poin jawaban singkat yang mudah diingat:

- **Q: Kenapa tidak pakai library instan atau API AI pihak ketiga?**  
  **A:** Semua algoritma inti STKI — mulai dari *Porter Stemmer*, *Inverted Index*, pembobotan *TF*, *TF-IDF*, *Okapi BM25*, hingga metrik evaluasi (`P@K`, `MAP@K`, `MRR`, `nDCG@K`) — saya implementasikan langsung dari rumusnya di folder `src/` menggunakan Python dan NumPy/SciPy agar transparan dan bisa dijelaskan langkah demi langkah.
- **Q: Bagaimana cara menjamin eksperimennya adil?**  
  **A:** Semua 13 konfigurasi (`E0–E12`) diuji pada korpus (80%) dan kueri validasi (10%) yang persis sama dengan `random_state=42`. Tuning hanya dilakukan di Validation Set, lalu model terbaik dari tiap metode baru diuji sekali di Test Set (10%) yang belum pernah dilihat saat tuning.
- **Q: Kenapa `E0` (TF saja) skornya jelek banget (`P@10 = 0,35`)?**  
  **A:** Karena tanpa IDF, kata umum seperti *the, and, to* muncul sangat sering di semua dokumen sehingga mendominasi skor kemiripan kosinus.
- **Q: Kenapa BM25 mengalahkan TF-IDF?**  
  **A:** Ada dua alasan utama yang juga terbukti di Grafik 2: (1) **saturasi TF (`k1`)** mencegah satu kata yang diulang-ulang mendominasi skor, dan (2) **normalisasi panjang dokumen (`b`)** menyesuaikan skor dengan rasio panjang dokumen terhadap rata-rata korpus (`avgdl`). Di eksperimen saya, saat `b = 0` skornya langsung anjlok, dan optimal di `b = 0,5`.
- **Q: Kenapa Bigram `(1,2)` di `E5` malah turun skornya?**  
  **A:** Karena kombinasi 2 kata sangat spesifik dan jarang muncul identik di antara kueri dan dokumen forum, sehingga kosakata membengkak (55 ribu term) dan mengencerkan normalisasi vektor Cosine Similarity.
