"""
Modul evaluasi relevansi hasil pencarian Sistem Temu Kembali Informasi (STKI).

Metrik yang diimplementasikan dari rumus standar Information Retrieval:
- Precision@K (P@5, P@10)
- MAP@K (Mean Average Precision at K)
- MRR (Mean Reciprocal Rank)
- nDCG@K (Normalized Discounted Cumulative Gain at K)
- Rata-rata waktu pencarian per kueri (ms)
"""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np

from src.models import BaseRetrievalModel


def precision_at_k(relevances: np.ndarray, k: int) -> float:
    """Proporsi dokumen relevan di dalam top-K hasil pencarian."""
    top_k = relevances[:k]
    if len(top_k) == 0:
        return 0.0
    return float(np.sum(top_k) / k)


def average_precision_at_k(relevances: np.ndarray, k: int) -> float:
    """Average Precision (AP@K): rata-rata precision di setiap posisi dokumen relevan."""
    top_k = relevances[:k]
    n_rel = int(np.sum(top_k))
    if n_rel == 0:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for rank, rel in enumerate(top_k, start=1):
        if rel:
            hits += 1
            prec_sum += hits / rank
    return prec_sum / n_rel


def reciprocal_rank(relevances: np.ndarray) -> float:
    """Reciprocal Rank: 1 / peringkat dokumen relevan pertama (0 jika tidak ada)."""
    rel_positions = np.flatnonzero(relevances)
    if len(rel_positions) == 0:
        return 0.0
    return float(1.0 / (rel_positions[0] + 1))


def ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    """Normalized Discounted Cumulative Gain (nDCG@K) untuk relevansi biner."""
    top_k = relevances[:k].astype(np.float64)
    if top_k.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, top_k.size + 2, dtype=np.float64))
    dcg = float(np.sum(top_k / discounts))

    # Ideal DCG: semua posisi relevan ditempatkan di peringkat paling atas
    ideal = np.sort(top_k)[::-1]
    idcg = float(np.sum(ideal / discounts))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def evaluate_retrieval_model(
    model: BaseRetrievalModel,
    tokenized_queries: List[List[str]],
    query_labels: np.ndarray,
    corpus_labels: np.ndarray,
    top_k: int = 10,
) -> Dict[str, float]:
    """
    Mengevaluasi model pada sekumpulan kueri dengan ground truth relevansi topik.
    Dokumen dianggap relevan (1) jika kategori topiknya sama dengan kategori kueri.
    """
    p5_list: List[float] = []
    p10_list: List[float] = []
    ap10_list: List[float] = []
    rr_list: List[float] = []
    ndcg10_list: List[float] = []

    t_start = time.perf_counter()
    for q_tokens, q_label in zip(tokenized_queries, query_labels):
        results = model.search_tokens(q_tokens, top_k=top_k)
        retrieved_ids = [doc_id for doc_id, _ in results]
        relevances = (corpus_labels[retrieved_ids] == q_label).astype(np.int32)

        p5_list.append(precision_at_k(relevances, 5))
        p10_list.append(precision_at_k(relevances, 10))
        ap10_list.append(average_precision_at_k(relevances, 10))
        rr_list.append(reciprocal_rank(relevances))
        ndcg10_list.append(ndcg_at_k(relevances, 10))

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    avg_query_ms = elapsed_ms / max(len(tokenized_queries), 1)

    return {
        "P@5": float(np.mean(p5_list)),
        "P@10": float(np.mean(p10_list)),
        "MAP@10": float(np.mean(ap10_list)),
        "MRR": float(np.mean(rr_list)),
        "nDCG@10": float(np.mean(ndcg10_list)),
        "AvgQueryMs": float(avg_query_ms),
    }
