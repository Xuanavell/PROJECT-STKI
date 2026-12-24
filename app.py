"""
Aplikasi Streamlit sederhana untuk Project STKI:
Perbandingan Metode Pembobotan Term (TF, TF-IDF, Okapi BM25) dan Pengaruh Preprocessing.
"""

from __future__ import annotations

import os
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

st.set_page_config(
    page_title="Project STKI - TF, TF-IDF, dan BM25",
    layout="centered",
)


@st.cache_resource(show_spinner="Memuat dataset 20 Newsgroups...")
def get_dataset() -> DatasetSplit:
    return load_20newsgroups_split(data_dir=DATA_DIR, random_state=RANDOM_SEED)


@st.cache_resource(show_spinner="Memproses teks korpus...")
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


@st.cache_resource(show_spinner="Membangun indeks pencarian...")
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
    if os.path.exists(val_csv):
        data["val_df"] = pd.read_csv(val_csv)
    if os.path.exists(test_csv):
        data["test_df"] = pd.read_csv(test_csv)
    return data


def render_sidebar() -> Dict[str, object]:
    st.sidebar.header("Pengaturan Pencarian")
    method_label = st.sidebar.selectbox(
        "Metode Pembobotan",
        ["Okapi BM25", "TF-IDF + Cosine", "TF + Cosine (Baseline)"],
        index=0,
    )
    method_key = (
        "BM25"
        if method_label == "Okapi BM25"
        else ("TF-IDF" if method_label == "TF-IDF + Cosine" else "TF")
    )

    use_stopwords = st.sidebar.checkbox("Stopword Removal", value=(method_key != "TF"))
    use_stemming = st.sidebar.checkbox("Porter Stemming", value=(method_key != "TF"))

    sublinear_tf = False
    k1 = 1.5
    b = 0.5

    if method_key == "TF-IDF":
        sublinear_tf = st.sidebar.checkbox("Sublinear TF (1 + ln(tf))", value=False)
    elif method_key == "BM25":
        k1 = st.sidebar.slider("Parameter k1", 0.1, 3.0, 1.5, 0.1)
        b = st.sidebar.slider("Parameter b", 0.0, 1.0, 0.5, 0.05)

    top_k = st.sidebar.slider("Jumlah hasil (Top-K)", 3, 15, 5)
    compare_all = st.sidebar.checkbox("Bandingkan Top-5 (TF vs TF-IDF vs BM25)", value=False)

    return {
        "method_label": method_label,
        "method_key": method_key,
        "use_stopwords": use_stopwords,
        "use_stemming": use_stemming,
        "sublinear_tf": sublinear_tf,
        "k1": k1,
        "b": b,
        "top_k": top_k,
        "compare_all": compare_all,
    }


def render_tab_search(cfg: Dict[str, object]) -> None:
    split = get_dataset()

    sample_options = ["(Ketik kueri sendiri)"] + [q for _, q in MANUAL_SAMPLE_QUERIES]
    selected_sample = st.selectbox("Pilih contoh kueri (opsional)", sample_options, index=5)

    default_query = "" if selected_sample == "(Ketik kueri sendiri)" else selected_sample
    query_text = st.text_input(
        "Masukkan kata kunci (bahasa Inggris)",
        value=default_query,
        placeholder="contoh: nasa space shuttle orbit launch",
    )

    if not query_text.strip():
        st.write("Silakan masukkan kata kunci untuk melihat hasil pencarian.")
        return

    model = get_fitted_model(
        method=str(cfg["method_key"]),
        use_stopwords=bool(cfg["use_stopwords"]),
        use_stemming=bool(cfg["use_stemming"]),
        sublinear_tf=bool(cfg["sublinear_tf"]),
        k1=float(cfg["k1"]),
        b=float(cfg["b"]),
    )

    q_tokens = model.preprocessor.process(query_text)
    t0 = time.perf_counter()
    results = model.search_tokens(q_tokens, top_k=int(cfg["top_k"]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    st.caption(
        f"Token kueri setelah preprocessing: {', '.join(q_tokens) if q_tokens else '-'} | "
        f"Kosakata: {len(model.vocab):,} term | Waktu pencarian: {elapsed_ms:.2f} ms"
    )

    positive_results = [(doc_id, score) for doc_id, score in results if score > 0]
    if not positive_results:
        st.write("Tidak ada dokumen yang cocok dengan kata kunci tersebut.")
        return

    st.subheader(f"Hasil Top-{len(positive_results)} ({cfg['method_label']})")
    for rank, (doc_id, score) in enumerate(positive_results, start=1):
        cat_name = split.categories[split.corpus_labels[doc_id]]
        subject = split.corpus_subjects[doc_id] or "(Tanpa Subject)"
        body = split.corpus_docs[doc_id]
        snippet = " ".join(body.split())[:220]
        if len(body) > 220:
            snippet += "..."

        st.markdown(f"**{rank}. {subject}** (`{cat_name}`) — Skor: `{score:.4f}`")
        st.write(snippet)
        with st.expander("Lihat isi lengkap"):
            st.text(body)
        st.divider()

    if cfg["compare_all"]:
        st.subheader("Perbandingan Top-5: TF (E0) vs TF-IDF (E3) vs BM25 (E11)")
        m_tf = get_fitted_model("TF", False, False, False, 1.5, 0.5)
        m_tfidf = get_fitted_model("TF-IDF", True, True, False, 1.5, 0.5)
        m_bm25 = get_fitted_model("BM25", True, True, False, 1.5, 0.5)

        r_tf = m_tf.search(query_text, top_k=5)
        r_tfidf = m_tfidf.search(query_text, top_k=5)
        r_bm25 = m_bm25.search(query_text, top_k=5)

        rows = []
        for i in range(5):
            def _fmt(res_list: List[Tuple[int, float]], idx: int) -> str:
                if idx >= len(res_list) or res_list[idx][1] <= 0:
                    return "-"
                did, sc = res_list[idx]
                c = split.categories[split.corpus_labels[did]]
                s = (split.corpus_subjects[did] or "Tanpa Subject")[:32]
                return f"[{c}] {s} ({sc:.3f})"

            rows.append(
                {
                    "Rank": i + 1,
                    "TF (E0)": _fmt(r_tf, i),
                    "TF-IDF (E3)": _fmt(r_tfidf, i),
                    "BM25 (E11)": _fmt(r_bm25, i),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_tab_experiments(outputs: Dict[str, object]) -> None:
    test_df = outputs.get("test_df")
    val_df = outputs.get("val_df")

    st.subheader("Evaluasi Akhir pada Test Set (524 Kueri)")
    if isinstance(test_df, pd.DataFrame):
        cols = ["ID", "Metode", "Konfigurasi", "VocabSize", "AvgQueryMs", "P@5", "P@10", "MAP@10", "MRR", "nDCG@10"]
        st.dataframe(test_df[cols], use_container_width=True, hide_index=True)

    st.subheader("Grafik Perbandingan")
    chart_files = [
        ("grafik_1_pengaruh_preprocessing.png", "Grafik 1. Pengaruh metode pembobotan, preprocessing, dan variasi TF-IDF (Validation Set)."),
        ("grafik_2_hyperparameter_bm25.png", "Grafik 2. Pengaruh hyperparameter k1 dan b pada Okapi BM25 (Validation Set)."),
        ("grafik_3_perbandingan_akhir_test.png", "Grafik 3. Perbandingan akhir Baseline TF, TF-IDF terbaik, dan BM25 terbaik (Test Set)."),
    ]
    for fname, cap in chart_files:
        path = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(path):
            st.image(path, caption=cap, use_container_width=True)

    st.subheader("Hasil Seluruh Konfigurasi pada Validation Set (E0 - E12)")
    if isinstance(val_df, pd.DataFrame):
        st.dataframe(val_df, use_container_width=True, hide_index=True)


def render_tab_about() -> None:
    st.subheader("Ringkasan Project")
    st.markdown(
        """
        Project ini membandingkan metode pembobotan dan pemeringkatan dokumen pada
        **Sistem Temu Kembali Informasi (STKI)** menggunakan dataset **20 Newsgroups**
        (6 kategori topik: `comp.graphics`, `rec.autos`, `rec.sport.baseball`,
        `sci.med`, `sci.space`, dan `talk.politics.guns`).

        - **Pembagian Data (`random_state = 42`):** 4.194 dokumen korpus (80%), 524 kueri validasi (10%), dan 524 kueri uji (10%).
        - **Preprocessing:** case folding, pembersihan karakter, tokenisasi, stopword removal, dan Porter Stemmer.
        - **Algoritma:** Inverted Index, TF + Cosine Similarity (baseline), TF-IDF + Cosine Similarity, dan Okapi BM25.
        - **Metrik Evaluasi:** `P@5`, `P@10`, `MAP@10`, `MRR`, dan `nDCG@10`.
        """
    )

    st.subheader("Rumus Utama")
    st.markdown("TF-IDF + Cosine Similarity:")
    st.latex(r"\text{IDF}(t) = \ln\left(\frac{N + 1}{df(t) + 1}\right) + 1")
    st.latex(r"\text{sim}(q, d) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\| \cdot \|\vec{d}\|}")

    st.markdown("Okapi BM25:")
    st.latex(
        r"\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot "
        r"\frac{f(t, D)(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}"
    )

    st.subheader("Kesimpulan")
    st.markdown(
        """
        1. Penambahan IDF meningkatkan `MAP@10` secara drastis dibanding TF murni (`0,5372` menjadi `0,8240` pada Test Set).
        2. Stopword removal dan Porter Stemming meningkatkan presisi sekaligus mengurangi ukuran kosakata sekitar 30%.
        3. **Okapi BM25 (`k1 = 1,5`, `b = 0,5`)** memberikan hasil terbaik di seluruh metrik pada Test Set (`MAP@10 = 0,8425`, `nDCG@10 = 0,9051`) dengan waktu pencarian sekitar `0,30 ms/kueri`.
        """
    )


def main() -> None:
    st.title("Sistem Temu Kembali Informasi (STKI)")
    st.write("Perbandingan Metode Pembobotan TF, TF-IDF, dan Okapi BM25 pada Dataset 20 Newsgroups")

    cfg = render_sidebar()
    outputs = load_experiment_outputs()

    tab1, tab2, tab3 = st.tabs(["Pencarian Dokumen", "Hasil Eksperimen", "Tentang Metode"])

    with tab1:
        render_tab_search(cfg)
    with tab2:
        render_tab_experiments(outputs)
    with tab3:
        render_tab_about()


if __name__ == "__main__":
    main()
