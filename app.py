"""
Dashboard Web Interaktif — Project STKI (Sistem Temu Kembali Informasi)
Perbandingan Metode Pembobotan Term (TF, TF-IDF, Okapi BM25) & Pengaruh Preprocessing.

Jalankan lokal:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st

from src.data_loader import MANUAL_SAMPLE_QUERIES, DatasetSplit, load_20newsgroups_split
from src.models import BM25Retrieval, BaseRetrievalModel, TFIDFRetrieval, TFRetrieval
from src.preprocessing import TextPreprocessor

OUTPUT_DIR = "outputs"
DATA_DIR = "data"
RANDOM_SEED = 42

CATEGORY_LABELS: Dict[str, str] = {
    "comp.graphics": "Grafika Komputer",
    "rec.autos": "Otomotif",
    "rec.sport.baseball": "Olahraga Bisbol",
    "sci.med": "Medis & Kesehatan",
    "sci.space": "Antariksa",
    "talk.politics.guns": "Politik & Senjata",
}

CATEGORY_COLORS: Dict[str, str] = {
    "comp.graphics": "#2563EB",
    "rec.autos": "#D97706",
    "rec.sport.baseball": "#059669",
    "sci.med": "#DC2626",
    "sci.space": "#7C3AED",
    "talk.politics.guns": "#475569",
}


st.set_page_config(
    page_title="STKI — Perbandingan TF, TF-IDF, & Okapi BM25",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat dataset 20 Newsgroups (4.194 dokumen korpus)...")
def get_dataset() -> DatasetSplit:
    return load_20newsgroups_split(data_dir=DATA_DIR, random_state=RANDOM_SEED)


@st.cache_resource(show_spinner="Menjalankan preprocessing korpus...")
def get_tokenized_corpus(
    use_stopwords: bool,
    use_stemming: bool,
) -> Tuple[TextPreprocessor, List[List[str]]]:
    split = get_dataset()
    preproc = TextPreprocessor(
        use_stopwords=use_stopwords,
        use_stemming=use_stemming,
        ngram_range=(1, 1),
    )
    tokenized = [preproc.process(doc) for doc in split.corpus_docs]
    return preproc, tokenized


@st.cache_resource(show_spinner="Membangun Inverted Index & bobot model...")
def get_fitted_model(
    method: str,
    use_stopwords: bool,
    use_stemming: bool,
    sublinear_tf: bool,
    k1: float,
    b: float,
) -> BaseRetrievalModel:
    preproc, tokenized = get_tokenized_corpus(use_stopwords, use_stemming)
    if method == "TF":
        model: BaseRetrievalModel = TFRetrieval(preprocessor=preproc, min_df=1)
    elif method == "TF-IDF":
        model = TFIDFRetrieval(
            preprocessor=preproc,
            sublinear_tf=sublinear_tf,
            min_df=2 if sublinear_tf else 1,
        )
    else:
        model = BM25Retrieval(preprocessor=preproc, k1=k1, b=b, min_df=2)
    model.fit_tokenized(tokenized)
    return model


@st.cache_data
def load_experiment_outputs() -> Dict[str, object]:
    data: Dict[str, object] = {}
    val_csv = os.path.join(OUTPUT_DIR, "tabel_perbandingan_validasi.csv")
    test_csv = os.path.join(OUTPUT_DIR, "tabel_evaluasi_test.csv")
    summary_json = os.path.join(OUTPUT_DIR, "results_summary.json")
    sample_txt = os.path.join(OUTPUT_DIR, "contoh_hasil_pencarian.txt")

    if os.path.exists(val_csv):
        data["val_df"] = pd.read_csv(val_csv)
    if os.path.exists(test_csv):
        data["test_df"] = pd.read_csv(test_csv)
    if os.path.exists(summary_json):
        with open(summary_json, "r", encoding="utf-8") as f:
            data["summary"] = json.load(f)
    if os.path.exists(sample_txt):
        with open(sample_txt, "r", encoding="utf-8") as f:
            data["sample_txt"] = f.read()
    return data


def make_snippet(text: str, raw_query: str, max_chars: int = 280) -> str:
    """Membuat cuplikan teks singkat dan menebalkan kata yang cocok dengan kueri."""
    clean = " ".join(text.split())
    snippet = clean[:max_chars] + ("..." if len(clean) > max_chars else "")
    snippet = snippet.replace("\\", "\\\\").replace("$", "\\$").replace("*", "\\*")
    query_words = sorted(
        {w.lower() for w in re.findall(r"[A-Za-z]{3,}", raw_query)},
        key=len,
        reverse=True,
    )
    for word in query_words[:10]:
        snippet = re.sub(
            rf"(?i)\b({re.escape(word)}\w*)",
            r"**\1**",
            snippet,
        )
    return snippet


def _styled_or_raw(
    df: pd.DataFrame,
    highlight_cols: List[str],
    fmt: Dict[str, str],
    na_rep: str | None = None,
):
    """Mewarnai nilai maksimum tiap kolom metrik; fallback aman jika jinja2 tidak tersedia."""
    try:
        styler = df.style.highlight_max(subset=highlight_cols, color="#D1FAE5")
        return styler.format(fmt, na_rep=na_rep) if na_rep is not None else styler.format(fmt)
    except Exception:
        return df


def render_category_badge(cat_name: str) -> str:
    color = CATEGORY_COLORS.get(cat_name, "#334155")
    label = CATEGORY_LABELS.get(cat_name, cat_name)
    return (
        f'<span style="background-color:{color}; color:white; padding:2px 9px; '
        f'border-radius:12px; font-size:0.82rem; font-weight:600;">'
        f"{cat_name} ({label})</span>"
    )


def render_header(outputs: Dict[str, object]) -> None:
    st.title("🔎 Sistem Temu Kembali Informasi (STKI)")
    st.caption(
        "Eksperimen & Demo Interaktif Perbandingan Metode Pembobotan Term "
        "(TF, TF-IDF, dan Okapi BM25) serta Pengaruh Preprocessing pada Dataset 20 Newsgroups"
    )

    summary = outputs.get("summary")
    c1, c2, c3, c4 = st.columns(4)
    if isinstance(summary, dict):
        test_rows = summary.get("test_results", [])
        bm25_row = next((r for r in test_rows if r["Metode"] == "BM25"), None)
        tf_row = next((r for r in test_rows if r["Metode"] == "TF"), None)
        c1.metric("Korpus Indeks (80%)", f"{summary['corpus_size']:,} dok")
        c2.metric("Kueri Val / Test", f"{summary['val_query_size']} / {summary['test_query_size']}")
        c3.metric("Model Terbaik", summary.get("best_overall_config", "BM25 (k1=1.5, b=0.5)"))
        if bm25_row and tf_row:
            delta_map = bm25_row["MAP@10"] - tf_row["MAP@10"]
            c4.metric(
                "MAP@10 (Test Set)",
                f"{bm25_row['MAP@10']:.4f}",
                f"+{delta_map:.4f} vs Baseline TF",
            )
    else:
        c1.metric("Korpus Indeks", "4.194 dok")
        c2.metric("Kategori Topik", "6 kategori")
        c3.metric("Metode", "TF, TF-IDF, BM25")
        c4.metric("Random Seed", str(RANDOM_SEED))

    st.divider()


def render_tab_search() -> None:
    split = get_dataset()

    st.subheader("Demo Pencarian Dokumen Secara Langsung")
    st.write(
        "Masukkan kata kunci bahasa Inggris (atau pilih salah satu contoh kueri di bawah), "
        "lalu atur metode pembobotan, preprocessing, atau hyperparameter `k1` dan `b` untuk "
        "melihat perubahan peringkat dokumen secara langsung."
    )

    if "query_input" not in st.session_state:
        st.session_state["query_input"] = MANUAL_SAMPLE_QUERIES[4][1]

    st.markdown("**Contoh kueri cepat (klik untuk mengisi otomatis):**")
    preset_cols = st.columns(3)
    for idx, (cat, qtext) in enumerate(MANUAL_SAMPLE_QUERIES):
        with preset_cols[idx % 3]:
            if st.button(
                f"{CATEGORY_LABELS[cat]}: \"{qtext[:26]}...\"",
                key=f"preset_{idx}",
                use_container_width=True,
            ):
                st.session_state["query_input"] = qtext

    col_ctrl, col_main = st.columns([1.05, 2.25], gap="large")

    with col_ctrl:
        st.markdown("#### Pengaturan Model")
        method_label = st.radio(
            "Metode Pembobotan & Ranking",
            options=["Okapi BM25", "TF-IDF + Cosine", "Baseline TF + Cosine"],
            index=0,
        )
        method_key = (
            "BM25"
            if method_label == "Okapi BM25"
            else ("TF-IDF" if method_label == "TF-IDF + Cosine" else "TF")
        )

        use_stopwords = st.checkbox("Aktifkan Stopword Removal", value=(method_key != "TF"))
        use_stemming = st.checkbox("Aktifkan Porter Stemming", value=(method_key != "TF"))

        sublinear_tf = False
        k1 = 1.5
        b = 0.5

        if method_key == "TF-IDF":
            sublinear_tf = st.checkbox("Gunakan Sublinear TF (1 + ln(tf))", value=False)
        elif method_key == "BM25":
            k1 = st.slider(
                "Hyperparameter k1 (saturasi TF)",
                min_value=0.1,
                max_value=3.0,
                value=1.5,
                step=0.1,
            )
            b = st.slider(
                "Hyperparameter b (normalisasi panjang)",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
            )

        top_k = st.slider("Jumlah Hasil (Top-K)", min_value=3, max_value=15, value=5)
        show_compare = st.checkbox(
            "Tampilkan perbandingan Top-5 (TF vs TF-IDF vs BM25)",
            value=False,
        )

    with col_main:
        query_text = st.text_input(
            "Kata Kunci Pencarian (Kueri)",
            key="query_input",
            placeholder="Contoh: nasa space shuttle orbit launch satellite",
        )

        if not query_text.strip():
            st.info("Ketik kata kunci pencarian di atas untuk mulai mencari dokumen.")
            return

        model = get_fitted_model(
            method=method_key,
            use_stopwords=use_stopwords,
            use_stemming=use_stemming,
            sublinear_tf=sublinear_tf,
            k1=k1,
            b=b,
        )

        q_tokens = model.preprocessor.process(query_text)
        matched_in_vocab = [t for t in dict.fromkeys(q_tokens) if t in model.vocab]

        with st.container(border=True):
            st.markdown("**Tahap Pemrosesan Kueri (Preprocessing Inspector):**")
            st.write(f"- **Token hasil preprocessing:** `{q_tokens if q_tokens else ['(kosong)']}`")
            st.write(
                f"- **Term ditemukan di Inverted Index:** `{len(matched_in_vocab)}/{len(set(q_tokens))}` "
                f"→ `{matched_in_vocab}` | **Total kosakata indeks:** `{len(model.vocab):,}` term"
            )

        t0 = time.perf_counter()
        results = model.search_tokens(q_tokens, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        positive_results = [(doc_id, score) for doc_id, score in results if score > 0]
        if not positive_results:
            st.warning(
                "Tidak ada dokumen yang cocok dengan kata kunci tersebut. "
                "Coba gunakan kata kunci bahasa Inggris sesuai 6 kategori topik."
            )
            return

        st.markdown(
            f"**Menampilkan Top-{len(positive_results)} hasil untuk `{method_label}`** "
            f"(waktu pencarian: **{elapsed_ms:.2f} ms**)"
        )

        for rank, (doc_id, score) in enumerate(positive_results, start=1):
            cat_name = split.categories[split.corpus_labels[doc_id]]
            subject = split.corpus_subjects[doc_id] or "(Tanpa Subject)"
            body = split.corpus_docs[doc_id]

            with st.container(border=True):
                h_left, h_right = st.columns([3.5, 1.0])
                with h_left:
                    st.markdown(f"**#{rank}. {subject}**")
                    st.markdown(render_category_badge(cat_name), unsafe_allow_html=True)
                with h_right:
                    st.markdown(
                        f"<div style='text-align:right; font-size:0.9rem; color:#475569;'>"
                        f"Skor Relevansi<br><span style='font-size:1.25rem; font-weight:700; color:#0F172A;'>"
                        f"{score:.4f}</span></div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(make_snippet(body, query_text))
                with st.expander("Lihat isi dokumen lengkap"):
                    st.text(body)

        if show_compare:
            st.markdown("---")
            st.markdown(
                "#### Perbandingan Cepat Top-5: Baseline TF (E0) vs TF-IDF Terbaik (E3) vs BM25 Terbaik (E11)"
            )
            m_tf = get_fitted_model("TF", False, False, False, 1.5, 0.5)
            m_tfidf = get_fitted_model("TF-IDF", True, True, False, 1.5, 0.5)
            m_bm25 = get_fitted_model("BM25", True, True, False, 1.5, 0.5)

            r_tf = m_tf.search(query_text, top_k=5)
            r_tfidf = m_tfidf.search(query_text, top_k=5)
            r_bm25 = m_bm25.search(query_text, top_k=5)

            comp_rows = []
            for i in range(5):
                def _fmt(res_list: List[Tuple[int, float]], idx: int) -> str:
                    if idx >= len(res_list) or res_list[idx][1] <= 0:
                        return "-"
                    did, sc = res_list[idx]
                    c = split.categories[split.corpus_labels[did]]
                    s = (split.corpus_subjects[did] or "Tanpa Subject")[:36]
                    return f"[{c}] {s} ({sc:.3f})"

                comp_rows.append(
                    {
                        "Rank": f"#{i + 1}",
                        "E0: Baseline TF": _fmt(r_tf, i),
                        "E3: TF-IDF Terbaik": _fmt(r_tfidf, i),
                        "E11: BM25 Terbaik": _fmt(r_bm25, i),
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)


def render_tab_experiments(outputs: Dict[str, object]) -> None:
    st.subheader("Hasil Eksperimen E0 – E12 & Visualisasi Performa")

    test_df = outputs.get("test_df")
    val_df = outputs.get("val_df")

    if isinstance(test_df, pd.DataFrame):
        st.markdown("#### 1. Evaluasi Akhir pada Test Set (524 Kueri Belum Pernah Dilihat)")
        display_test = test_df[
            ["ID", "Metode", "Konfigurasi", "VocabSize", "AvgQueryMs", "P@5", "P@10", "MAP@10", "MRR", "nDCG@10"]
        ]
        st.dataframe(
            _styled_or_raw(
                display_test,
                ["P@5", "P@10", "MAP@10", "MRR", "nDCG@10"],
                {
                    "VocabSize": "{:,}",
                    "AvgQueryMs": "{:.3f}",
                    "P@5": "{:.4f}",
                    "P@10": "{:.4f}",
                    "MAP@10": "{:.4f}",
                    "MRR": "{:.4f}",
                    "nDCG@10": "{:.4f}",
                },
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Unduh Tabel Evaluasi Test (.csv)",
            data=test_df.to_csv(index=False).encode("utf-8"),
            file_name="tabel_evaluasi_test.csv",
            mime="text/csv",
        )

    st.markdown("#### 2. Grafik Perbandingan Performa")
    charts = [
        (
            "grafik_1_pengaruh_preprocessing.png",
            "Grafik 1 — Pengaruh Pembobotan & Preprocessing (E0–E5)",
            "Menambahkan IDF (E0 → E1) melompatkan MAP@10 dari 0,5283 ke 0,8341. "
            "Stopword removal + Porter Stemming (E3) meningkatkan P@10 ke 0,7319 sambil "
            "memangkas kosakata ~30%. Bigram (E5) justru menurunkan performa karena terlalu sparse.",
        ),
        (
            "grafik_2_hyperparameter_bm25.png",
            "Grafik 2 — Analisis Sensitivitas Hyperparameter Okapi BM25 (k1 & b)",
            "Hyperparameter b (normalisasi panjang dokumen) membentuk kurva puncak (inverted-U): "
            "anjlok saat b = 0,0 (MAP@10 = 0,7304), mencapai puncak tertinggi di b = 0,5 (MAP@10 = 0,8618), "
            "dan kembali turun di b = 1,0 (0,8369).",
        ),
        (
            "grafik_3_perbandingan_akhir_test.png",
            "Grafik 3 — Perbandingan Akhir pada Test Set (E0 vs E3 vs E11)",
            "Okapi BM25 (k1=1.5, b=0.5) unggul konsisten di seluruh 5 metrik evaluasi (P@5, P@10, MAP@10, "
            "MRR, nDCG@10) dan 5x lebih cepat per kueri dibandingkan TF-IDF.",
        ),
    ]
    for filename, title, caption in charts:
        path = os.path.join(OUTPUT_DIR, filename)
        if os.path.exists(path):
            st.markdown(f"**{title}**")
            st.image(path, use_container_width=True)
            st.info(caption)

    if isinstance(val_df, pd.DataFrame):
        st.markdown("#### 3. Tabel Lengkap Seluruh Konfigurasi pada Validation Set (E0 – E12)")
        st.dataframe(
            _styled_or_raw(
                val_df,
                ["P@5", "P@10", "MAP@10", "MRR", "nDCG@10"],
                {
                    "VocabSize": "{:,}",
                    "IndexTimeS": "{:.3f}",
                    "AvgQueryMs": "{:.3f}",
                    "P@5": "{:.4f}",
                    "P@10": "{:.4f}",
                    "MAP@10": "{:.4f}",
                    "MRR": "{:.4f}",
                    "nDCG@10": "{:.4f}",
                },
                na_rep="-",
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Unduh Tabel Validasi E0-E12 (.csv)",
            data=val_df.to_csv(index=False).encode("utf-8"),
            file_name="tabel_perbandingan_validasi.csv",
            mime="text/csv",
        )


def render_tab_methodology(outputs: Dict[str, object]) -> None:
    st.subheader("Alur Algoritma STKI, Rumus, & Kesimpulan")

    st.markdown(
        """
        ### Alur Sistem Temu Kembali Informasi
        1. **Dataset & Split Konsisten (`random_state = 42`):** 20 Newsgroups (6 kategori topik, header/footer/quote dibersihkan) dibagi secara stratified menjadi **80% Korpus Indeks (4.194 dok)**, **10% Validation Queries (524 kueri)**, dan **10% Test Queries (524 kueri)**.
        2. **Preprocessing (`src/preprocessing.py`):** Case folding → pembersihan URL/email/tanda baca → tokenisasi → *Stopword Removal* → *Porter Stemmer (1980)* dalam Python murni.
        3. **Pengindeksan (`src/models.py`):** Membangun **Inverted Index** (`term -> [(doc_id, tf)]`) beserta matriks sparse untuk perhitungan bobot yang cepat.
        4. **Pembobotan & Pemeringkatan:**
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**TF-IDF + Cosine Similarity:**")
        st.latex(r"\text{IDF}(t) = \ln\left(\frac{N + 1}{df(t) + 1}\right) + 1")
        st.latex(r"\text{sim}(q, d) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\| \cdot \|\vec{d}\|}")
    with c2:
        st.markdown("**Okapi BM25:**")
        st.latex(r"\text{IDF}(t) = \ln\left(\frac{N - df(t) + 0.5}{df(t) + 0.5} + 1\right)")
        st.latex(
            r"\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot "
            r"\frac{f(t, D)(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}"
        )

    st.markdown(
        """
        ### Kesimpulan Utama
        - **Faktor IDF sangat krusial:** Tanpa IDF (`E0`), kata umum mendominasi skor kemiripan sehingga `MAP@10` Test Set hanya `0,5372`. Dengan TF-IDF + preprocessing penuh (`E3`), `MAP@10` melonjak ke `0,8240`.
        - **Preprocessing meningkatkan kualitas & efisiensi:** Stopword removal + Porter Stemming memperbaiki `P@10` dan memangkas ukuran kosakata ~30%.
        - **Okapi BM25 (`k1=1.5, b=0.5`) menjadi model terbaik:** Mencapai `P@5 = 0,7847`, `P@10 = 0,7395`, `MAP@10 = 0,8425`, `MRR = 0,9059`, dan `nDCG@10 = 0,9051` pada Test Set dengan kecepatan hanya `0,30 ms/kueri`.
        """
    )

    sample_txt = outputs.get("sample_txt")
    if isinstance(sample_txt, str):
        with st.expander("Lihat Log Contoh Hasil Pencarian Top-5 (6 Kueri Manual — 100% Precision@5)"):
            st.code(sample_txt, language="text")


def main() -> None:
    outputs = load_experiment_outputs()
    render_header(outputs)

    tab1, tab2, tab3 = st.tabs(
        [
            "🔎 Demo Pencarian Live",
            "📊 Hasil Eksperimen & Grafik (E0–E12)",
            "📘 Alur Algoritma & Kesimpulan",
        ]
    )

    with tab1:
        render_tab_search()
    with tab2:
        render_tab_experiments(outputs)
    with tab3:
        render_tab_methodology(outputs)


if __name__ == "__main__":
    main()
