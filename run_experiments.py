"""
Script utama eksperimen Sistem Temu Kembali Informasi (STKI).

Menjalankan seluruh konfigurasi eksperimen (E0 - E12):
- Baseline: TF + Cosine Similarity (preprocessing minimal)
- Variasi Preprocessing pada TF-IDF (E1 - E3)
- Variasi Hyperparameter TF-IDF: sublinear_tf & n-gram (E4 - E5)
- Variasi Hyperparameter Okapi BM25: k1 dan b (E6 - E12)

Hasil disimpan otomatis ke folder `outputs/`:
1. tabel_perbandingan_validasi.csv
2. tabel_evaluasi_test.csv
3. grafik_1_pengaruh_preprocessing.png
4. grafik_2_hyperparameter_bm25.png
5. grafik_3_perbandingan_akhir_test.png
6. contoh_hasil_pencarian.txt
7. results_summary.json
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import MANUAL_SAMPLE_QUERIES, load_20newsgroups_split
from src.metrics import evaluate_retrieval_model
from src.models import BM25Retrieval, BaseRetrievalModel, TFIDFRetrieval, TFRetrieval
from src.preprocessing import TextPreprocessor

RANDOM_SEED = 42
OUTPUT_DIR = "outputs"
DATA_DIR = "data"


@dataclass
class ExperimentConfig:
    exp_id: str
    group: str
    method: str
    description: str
    use_stopwords: bool
    use_stemming: bool
    ngram_range: Tuple[int, int] = (1, 1)
    min_df: int = 1
    sublinear_tf: bool = False
    k1: float | None = None
    b: float | None = None


def build_experiment_configs() -> List[ExperimentConfig]:
    """Merancang 13 konfigurasi eksperimen secara sistematis dan adil."""
    return [
        # Baseline (TF murni, preprocessing minimal)
        ExperimentConfig(
            exp_id="E0",
            group="Baseline",
            method="TF",
            description="TF + Cosine (Minimal: lowercase + tokenisasi)",
            use_stopwords=False,
            use_stemming=False,
        ),
        # Pengaruh Preprocessing pada TF-IDF
        ExperimentConfig(
            exp_id="E1",
            group="Preprocessing",
            method="TF-IDF",
            description="TF-IDF Minimal (tanpa stopword & stemming)",
            use_stopwords=False,
            use_stemming=False,
        ),
        ExperimentConfig(
            exp_id="E2",
            group="Preprocessing",
            method="TF-IDF",
            description="TF-IDF + Stopword Removal",
            use_stopwords=True,
            use_stemming=False,
        ),
        ExperimentConfig(
            exp_id="E3",
            group="Preprocessing",
            method="TF-IDF",
            description="TF-IDF + Stopword + Porter Stemming",
            use_stopwords=True,
            use_stemming=True,
        ),
        # Tuning Hyperparameter TF-IDF
        ExperimentConfig(
            exp_id="E4",
            group="TF-IDF Tuning",
            method="TF-IDF",
            description="TF-IDF Full Preproc + sublinear_tf=True (1,1)",
            use_stopwords=True,
            use_stemming=True,
            sublinear_tf=True,
            min_df=2,
        ),
        ExperimentConfig(
            exp_id="E5",
            group="TF-IDF Tuning",
            method="TF-IDF",
            description="TF-IDF Full Preproc + sublinear_tf + Bigram (1,2)",
            use_stopwords=True,
            use_stemming=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
        ),
        # Tuning Hyperparameter BM25 - Variasi k1 (b = 0.75 tetap)
        ExperimentConfig(
            exp_id="E6",
            group="BM25 Tuning (k1)",
            method="BM25",
            description="BM25 (k1=0.5, b=0.75)",
            use_stopwords=True,
            use_stemming=True,
            min_df=2,
            k1=0.5,
            b=0.75,
        ),
        ExperimentConfig(
            exp_id="E7",
            group="BM25 Tuning (k1)",
            method="BM25",
            description="BM25 (k1=1.2, b=0.75)",
            use_stopwords=True,
            use_stemming=True,
            min_df=2,
            k1=1.2,
            b=0.75,
        ),
        ExperimentConfig(
            exp_id="E8",
            group="BM25 Tuning (k1)",
            method="BM25",
            description="BM25 (k1=1.5, b=0.75)",
            use_stopwords=True,
            use_stemming=True,
            min_df=2,
            k1=1.5,
            b=0.75,
        ),
        ExperimentConfig(
            exp_id="E9",
            group="BM25 Tuning (k1)",
            method="BM25",
            description="BM25 (k1=2.0, b=0.75)",
            use_stopwords=True,
            use_stemming=True,
            min_df=2,
            k1=2.0,
            b=0.75,
        ),
        # Tuning Hyperparameter BM25 - Variasi b (k1 = 1.5 tetap)
        ExperimentConfig(
            exp_id="E10",
            group="BM25 Tuning (b)",
            method="BM25",
            description="BM25 (k1=1.5, b=0.0)",
            use_stopwords=True,
            use_stemming=True,
            min_df=2,
            k1=1.5,
            b=0.0,
        ),
        ExperimentConfig(
            exp_id="E11",
            group="BM25 Tuning (b)",
            method="BM25",
            description="BM25 (k1=1.5, b=0.5)",
            use_stopwords=True,
            use_stemming=True,
            min_df=2,
            k1=1.5,
            b=0.5,
        ),
        ExperimentConfig(
            exp_id="E12",
            group="BM25 Tuning (b)",
            method="BM25",
            description="BM25 (k1=1.5, b=1.0)",
            use_stopwords=True,
            use_stemming=True,
            min_df=2,
            k1=1.5,
            b=1.0,
        ),
    ]


def create_model(cfg: ExperimentConfig, preprocessor: TextPreprocessor) -> BaseRetrievalModel:
    if cfg.method == "TF":
        return TFRetrieval(preprocessor=preprocessor, min_df=cfg.min_df)
    if cfg.method == "TF-IDF":
        return TFIDFRetrieval(
            preprocessor=preprocessor,
            sublinear_tf=cfg.sublinear_tf,
            min_df=cfg.min_df,
        )
    if cfg.method == "BM25":
        return BM25Retrieval(
            preprocessor=preprocessor,
            k1=cfg.k1 if cfg.k1 is not None else 1.5,
            b=cfg.b if cfg.b is not None else 0.75,
            min_df=cfg.min_df,
        )
    raise ValueError(f"Metode tidak dikenal: {cfg.method}")


def plot_preprocessing_and_tfidf(df_val: pd.DataFrame, out_path: str) -> None:
    """Grafik 1: Dampak pembobotan & preprocessing (E0 - E5)."""
    subset = df_val[df_val["ID"].isin(["E0", "E1", "E2", "E3", "E4", "E5"])].copy()
    labels = [
        "E0\nTF\nMinimal",
        "E1\nTF-IDF\nMinimal",
        "E2\n+Stopword",
        "E3\n+Stemming",
        "E4\n+Sublinear\nTF",
        "E5\n+Bigram\n(1,2)",
    ]
    metrics = ["P@10", "MAP@10", "MRR", "nDCG@10"]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 5.6))
    for i, (m, col) in enumerate(zip(metrics, colors)):
        vals = subset[m].values
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=m, color=col, edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    ax.set_title(
        "Grafik 1: Pengaruh Metode Pembobotan, Preprocessing, & Hyperparameter TF-IDF (Validation Set)",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Skor Metrik Evaluasi", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, min(1.08, float(subset[metrics].values.max()) + 0.16))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_bm25_hyperparameters(df_val: pd.DataFrame, out_path: str) -> None:
    """Grafik 2: Pengaruh hyperparameter k1 dan b pada Okapi BM25."""
    df_k1 = df_val[df_val["ID"].isin(["E6", "E7", "E8", "E9"])].sort_values("k1")
    df_b = df_val[df_val["ID"].isin(["E10", "E11", "E8", "E12"])].sort_values("b")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Subplot 1: Variasi k1 (b = 0.75)
    ax = axes[0]
    for metric, marker, color in [
        ("P@10", "o", "#4C72B0"),
        ("MAP@10", "s", "#55A868"),
        ("nDCG@10", "^", "#C44E52"),
    ]:
        ax.plot(df_k1["k1"], df_k1[metric], marker=marker, linewidth=2.2, markersize=7, label=metric, color=color)
        for xv, yv in zip(df_k1["k1"], df_k1[metric]):
            ax.annotate(f"{yv:.3f}", (xv, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_title("Pengaruh k1 pada BM25 (b = 0.75)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Nilai Hyperparameter k1 (Saturasi TF)", fontsize=10)
    ax.set_ylabel("Skor Metrik (Validation Set)", fontsize=10)
    ax.set_xticks(df_k1["k1"].values)
    y_min = min(df_k1[["P@10", "MAP@10", "nDCG@10"]].values.min(), df_b[["P@10", "MAP@10", "nDCG@10"]].values.min()) - 0.04
    y_max = max(df_k1[["P@10", "MAP@10", "nDCG@10"]].values.max(), df_b[["P@10", "MAP@10", "nDCG@10"]].values.max()) + 0.05
    ax.set_ylim(max(0.0, y_min), min(1.0, y_max))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    # Subplot 2: Variasi b (k1 = 1.5)
    ax = axes[1]
    for metric, marker, color in [
        ("P@10", "o", "#4C72B0"),
        ("MAP@10", "s", "#55A868"),
        ("nDCG@10", "^", "#C44E52"),
    ]:
        ax.plot(df_b["b"], df_b[metric], marker=marker, linewidth=2.2, markersize=7, label=metric, color=color)
        for xv, yv in zip(df_b["b"], df_b[metric]):
            ax.annotate(f"{yv:.3f}", (xv, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_title("Pengaruh b pada BM25 (k1 = 1.5)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Nilai Hyperparameter b (Normalisasi Panjang Dokumen)", fontsize=10)
    ax.set_ylabel("Skor Metrik (Validation Set)", fontsize=10)
    ax.set_xticks(df_b["b"].values)
    ax.set_ylim(max(0.0, y_min), min(1.0, y_max))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    fig.suptitle(
        "Grafik 2: Analisis Sensitivitas Hyperparameter Okapi BM25 (Validation Set)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_final_test_comparison(df_test: pd.DataFrame, out_path: str) -> None:
    """Grafik 3: Perbandingan akhir model terbaik tiap metode pada Test Set."""
    metrics = ["P@5", "P@10", "MAP@10", "MRR", "nDCG@10"]
    x = np.arange(len(metrics))
    width = 0.24
    colors = ["#7F8C8D", "#2E86C1", "#27AE60"]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for i, (_, row) in enumerate(df_test.iterrows()):
        vals = [row[m] for m in metrics]
        label = f"{row['ID']} - {row['LabelGrafik']}"
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=colors[i % len(colors)], edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_title(
        "Grafik 3: Perbandingan Akhir Baseline TF vs TF-IDF Terbaik vs BM25 Terbaik (Test Set)",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Skor Metrik Evaluasi", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.5)
    ax.set_ylim(0, min(1.08, float(df_test[metrics].values.max()) + 0.14))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 72)
    print("PROJECT STKI: PERBANDINGAN TF, TF-IDF, OKAPI BM25 & PREPROCESSING")
    print("=" * 72)

    # 1. Muat & bagi dataset secara konsisten
    split = load_20newsgroups_split(data_dir=DATA_DIR, random_state=RANDOM_SEED)
    cat_counts = {
        cat: int(np.sum(split.corpus_labels == i)) for i, cat in enumerate(split.categories)
    }
    print(f"Dataset        : 20 Newsgroups ({len(split.categories)} kategori)")
    print(f"Random Seed    : {RANDOM_SEED}")
    print(f"Korpus (Index) : {len(split.corpus_docs)} dokumen")
    print(f"Val Queries    : {len(split.val_queries)} kueri")
    print(f"Test Queries   : {len(split.test_queries)} kueri")
    print("Distribusi dokumen korpus per kategori:")
    for cat, cnt in cat_counts.items():
        print(f"  - {cat:<20s}: {cnt} dokumen")

    # 2. Cache hasil tokenisasi per kombinasi preprocessing agar efisien dan konsisten
    configs = build_experiment_configs()
    preproc_cache: Dict[Tuple[bool, bool, Tuple[int, int]], Dict[str, Any]] = {}
    fitted_models: Dict[str, BaseRetrievalModel] = {}

    val_rows: List[Dict[str, Any]] = []
    print("\nMenjalankan eksperimen E0 - E12 pada Validation Set...")
    for cfg in configs:
        key = (cfg.use_stopwords, cfg.use_stemming, cfg.ngram_range)
        if key not in preproc_cache:
            preproc = TextPreprocessor(
                use_stopwords=cfg.use_stopwords,
                use_stemming=cfg.use_stemming,
                ngram_range=cfg.ngram_range,
            )
            t0 = time.perf_counter()
            corpus_toks = [preproc.process(d) for d in split.corpus_docs]
            val_toks = [preproc.process(q) for q in split.val_queries]
            test_toks = [preproc.process(q) for q in split.test_queries]
            preproc_time = time.perf_counter() - t0
            preproc_cache[key] = {
                "preprocessor": preproc,
                "corpus_toks": corpus_toks,
                "val_toks": val_toks,
                "test_toks": test_toks,
                "preproc_time": preproc_time,
            }

        cached = preproc_cache[key]
        model = create_model(cfg, cached["preprocessor"])

        t_fit = time.perf_counter()
        model.fit_tokenized(cached["corpus_toks"])
        index_time_s = time.perf_counter() - t_fit

        metrics = evaluate_retrieval_model(
            model=model,
            tokenized_queries=cached["val_toks"],
            query_labels=split.val_labels,
            corpus_labels=split.corpus_labels,
            top_k=10,
        )
        fitted_models[cfg.exp_id] = model

        row = {
            "ID": cfg.exp_id,
            "Tahap": cfg.group,
            "Metode": cfg.method,
            "Konfigurasi": cfg.description,
            "Stopwords": cfg.use_stopwords,
            "Stemming": cfg.use_stemming,
            "N-gram": str(cfg.ngram_range),
            "SublinearTF": cfg.sublinear_tf,
            "k1": cfg.k1,
            "b": cfg.b,
            "VocabSize": len(model.vocab),
            "IndexTimeS": round(index_time_s, 3),
            "AvgQueryMs": round(metrics["AvgQueryMs"], 3),
            "P@5": round(metrics["P@5"], 4),
            "P@10": round(metrics["P@10"], 4),
            "MAP@10": round(metrics["MAP@10"], 4),
            "MRR": round(metrics["MRR"], 4),
            "nDCG@10": round(metrics["nDCG@10"], 4),
        }
        val_rows.append(row)
        print(
            f"  [{cfg.exp_id:>3s}] {cfg.description:<50s} | "
            f"P@5={row['P@5']:.4f}  P@10={row['P@10']:.4f}  "
            f"MAP@10={row['MAP@10']:.4f}  MRR={row['MRR']:.4f}  nDCG@10={row['nDCG@10']:.4f}"
        )

    df_val = pd.DataFrame(val_rows)
    val_csv_path = os.path.join(OUTPUT_DIR, "tabel_perbandingan_validasi.csv")
    df_val.to_csv(val_csv_path, index=False)

    # 3. Pilih konfigurasi terbaik tiap metode berdasarkan MAP@10 (tie-breaker nDCG@10)
    best_tf_row = df_val[df_val["Metode"] == "TF"].sort_values(["MAP@10", "nDCG@10"], ascending=False).iloc[0]
    best_tfidf_row = df_val[df_val["Metode"] == "TF-IDF"].sort_values(["MAP@10", "nDCG@10"], ascending=False).iloc[0]
    best_bm25_row = df_val[df_val["Metode"] == "BM25"].sort_values(["MAP@10", "nDCG@10"], ascending=False).iloc[0]

    selected_final = [
        (best_tf_row["ID"], "Baseline TF"),
        (best_tfidf_row["ID"], f"TF-IDF Terbaik ({best_tfidf_row['ID']})"),
        (best_bm25_row["ID"], f"BM25 Terbaik ({best_bm25_row['ID']})"),
    ]

    print("\nEvaluasi Akhir pada Test Set (data kueri yang belum pernah dilihat saat tuning):")
    cfg_by_id = {c.exp_id: c for c in configs}
    test_rows: List[Dict[str, Any]] = []
    for exp_id, chart_label in selected_final:
        cfg = cfg_by_id[exp_id]
        key = (cfg.use_stopwords, cfg.use_stemming, cfg.ngram_range)
        model = fitted_models[exp_id]
        metrics = evaluate_retrieval_model(
            model=model,
            tokenized_queries=preproc_cache[key]["test_toks"],
            query_labels=split.test_labels,
            corpus_labels=split.corpus_labels,
            top_k=10,
        )
        trow = {
            "ID": exp_id,
            "Metode": cfg.method,
            "LabelGrafik": chart_label,
            "Konfigurasi": cfg.description,
            "VocabSize": len(model.vocab),
            "AvgQueryMs": round(metrics["AvgQueryMs"], 3),
            "P@5": round(metrics["P@5"], 4),
            "P@10": round(metrics["P@10"], 4),
            "MAP@10": round(metrics["MAP@10"], 4),
            "MRR": round(metrics["MRR"], 4),
            "nDCG@10": round(metrics["nDCG@10"], 4),
        }
        test_rows.append(trow)
        print(
            f"  [{exp_id:>3s}] {cfg.description:<50s} | "
            f"P@5={trow['P@5']:.4f}  P@10={trow['P@10']:.4f}  "
            f"MAP@10={trow['MAP@10']:.4f}  MRR={trow['MRR']:.4f}  nDCG@10={trow['nDCG@10']:.4f}"
        )

    df_test = pd.DataFrame(test_rows)
    test_csv_path = os.path.join(OUTPUT_DIR, "tabel_evaluasi_test.csv")
    df_test.to_csv(test_csv_path, index=False)

    # 4. Buat 3 grafik perbandingan performa
    g1 = os.path.join(OUTPUT_DIR, "grafik_1_pengaruh_preprocessing.png")
    g2 = os.path.join(OUTPUT_DIR, "grafik_2_hyperparameter_bm25.png")
    g3 = os.path.join(OUTPUT_DIR, "grafik_3_perbandingan_akhir_test.png")
    plot_preprocessing_and_tfidf(df_val, g1)
    plot_bm25_hyperparameters(df_val, g2)
    plot_final_test_comparison(df_test, g3)

    # 5. Simpan contoh hasil pencarian Top-5 untuk 6 kueri manual menggunakan model terbaik
    best_overall_row = df_test.sort_values(["MAP@10", "nDCG@10"], ascending=False).iloc[0]
    best_overall_id = str(best_overall_row["ID"])
    best_model = fitted_models[best_overall_id]

    sample_lines: List[str] = [
        f"CONTOH HASIL PENCARIAN TOP-5 (Model Terbaik: {best_overall_id} - {best_overall_row['Konfigurasi']})",
        "=" * 86,
        "",
    ]
    for target_cat, query_text in MANUAL_SAMPLE_QUERIES:
        results = best_model.search(query_text, top_k=5)
        sample_lines.append(f"Kueri          : \"{query_text}\"")
        sample_lines.append(f"Kategori Target: {target_cat}")
        sample_lines.append("Hasil Top-5    :")
        hits = 0
        for rank, (doc_id, score) in enumerate(results, start=1):
            doc_cat = split.categories[split.corpus_labels[doc_id]]
            is_rel = doc_cat == target_cat
            if is_rel:
                hits += 1
            subj = split.corpus_subjects[doc_id] or "(Tanpa Subject)"
            snippet = " ".join(split.corpus_docs[doc_id].split()[:16])
            status = "RELEVAN" if is_rel else "TIDAK RELEVAN"
            sample_lines.append(
                f"  #{rank} [Skor: {score:6.3f}] [{status:13s}] ({doc_cat}) | Subject: {subj}"
            )
            sample_lines.append(f"      Cuplikan: {snippet}...")
        sample_lines.append(f"  -> Precision@5 kueri ini: {hits}/5 ({hits/5:.2f})")
        sample_lines.append("-" * 86)

    sample_path = os.path.join(OUTPUT_DIR, "contoh_hasil_pencarian.txt")
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sample_lines))

    # 6. Simpan ringkasan JSON untuk analisis terstruktur
    summary = {
        "dataset": "20 Newsgroups (6 categories)",
        "random_seed": RANDOM_SEED,
        "categories": split.categories,
        "corpus_size": len(split.corpus_docs),
        "val_query_size": len(split.val_queries),
        "test_query_size": len(split.test_queries),
        "avg_corpus_doc_words": round(
            float(np.mean([len(d.split()) for d in split.corpus_docs])), 2
        ),
        "corpus_counts_per_category": cat_counts,
        "validation_results": val_rows,
        "test_results": test_rows,
        "best_overall_id": best_overall_id,
        "best_overall_config": str(best_overall_row["Konfigurasi"]),
    }
    summary_path = os.path.join(OUTPUT_DIR, "results_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSelesai! Semua hasil tersimpan di folder outputs/:")
    for fn in [
        val_csv_path,
        test_csv_path,
        g1,
        g2,
        g3,
        sample_path,
        summary_path,
    ]:
        print(f"  - {fn}")


if __name__ == "__main__":
    main()
