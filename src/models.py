"""
Implementasi nyata algoritma Sistem Temu Kembali Informasi (STKI):
1. Inverted Index (struktur indeks terbalik term -> daftar (doc_id, tf))
2. Term Frequency (TF) + Cosine Similarity (Baseline)
3. TF-IDF + Cosine Similarity (dengan opsi sublinear_tf, min_df, n-gram)
4. Okapi BM25 (dengan hyperparameter k1 dan b yang dapat divariasikan)

Seluruh bobot dan skor kemiripan dihitung langsung dari rumus STKI menggunakan
NumPy dan SciPy sparse matrix agar cepat dan transparan.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse

from src.preprocessing import TextPreprocessor


class BaseRetrievalModel:
    """Kelas dasar untuk model temu kembali berbasis Inverted Index."""

    def __init__(self, preprocessor: TextPreprocessor, min_df: int = 1) -> None:
        self.preprocessor = preprocessor
        self.min_df = min_df
        self.vocab: Dict[str, int] = {}
        self.inverted_index: Dict[str, List[Tuple[int, int]]] = {}
        self.df: np.ndarray = np.array([], dtype=np.float64)
        self.doc_lengths: np.ndarray = np.array([], dtype=np.float64)
        self.n_docs: int = 0
        self.avgdl: float = 0.0

    def _build_index_from_tokens(self, tokenized_docs: List[List[str]]) -> sparse.csr_matrix:
        """Membangun Inverted Index dan matriks frekuensi term-dokumen (CSR)."""
        self.n_docs = len(tokenized_docs)
        doc_freq_counter: Counter[str] = Counter()
        term_counts_per_doc: List[Counter[str]] = []
        lengths = np.zeros(self.n_docs, dtype=np.float64)

        for i, tokens in enumerate(tokenized_docs):
            lengths[i] = len(tokens)
            counts = Counter(tokens)
            term_counts_per_doc.append(counts)
            for term in counts:
                doc_freq_counter[term] += 1

        self.doc_lengths = lengths
        self.avgdl = float(np.mean(lengths)) if self.n_docs > 0 else 0.0

        # Filter kosakata berdasarkan min_df
        kept_terms = sorted(t for t, df_val in doc_freq_counter.items() if df_val >= self.min_df)
        self.vocab = {term: idx for idx, term in enumerate(kept_terms)}
        self.df = np.array([doc_freq_counter[t] for t in kept_terms], dtype=np.float64)

        # Membangun Inverted Index + matriks sparse TF (n_docs x n_vocab)
        inv_index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []

        for doc_id, counts in enumerate(term_counts_per_doc):
            for term, tf in counts.items():
                col_idx = self.vocab.get(term)
                if col_idx is not None:
                    inv_index[term].append((doc_id, tf))
                    rows.append(doc_id)
                    cols.append(col_idx)
                    vals.append(float(tf))

        self.inverted_index = dict(inv_index)
        tf_matrix = sparse.csr_matrix(
            (vals, (rows, cols)),
            shape=(self.n_docs, len(self.vocab)),
            dtype=np.float64,
        )
        return tf_matrix

    def fit(self, documents: List[str]) -> "BaseRetrievalModel":
        tokenized = [self.preprocessor.process(doc) for doc in documents]
        return self.fit_tokenized(tokenized)

    def fit_tokenized(self, tokenized_docs: List[List[str]]) -> "BaseRetrievalModel":
        raise NotImplementedError

    def score_query_tokens(self, query_tokens: List[str]) -> np.ndarray:
        raise NotImplementedError

    def search_tokens(self, query_tokens: List[str], top_k: int = 10) -> List[Tuple[int, float]]:
        scores = self.score_query_tokens(query_tokens)
        if scores.size == 0:
            return []
        k = min(top_k, scores.size)
        # Ambil top-k secara efisien dengan argpartition lalu urutkan menurun
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(int(idx), float(scores[idx])) for idx in top_idx]

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        tokens = self.preprocessor.process(query)
        return self.search_tokens(tokens, top_k=top_k)


class TFRetrieval(BaseRetrievalModel):
    """
    Model Baseline: Pembobotan Raw Term Frequency (TF) + Cosine Similarity.
    W(t, d) = tf(t, d)
    sim(q, d) = (q . d) / (||q|| * ||d||)
    """

    def __init__(self, preprocessor: TextPreprocessor, min_df: int = 1) -> None:
        super().__init__(preprocessor=preprocessor, min_df=min_df)
        self.doc_matrix_norm: sparse.csr_matrix | None = None

    def fit_tokenized(self, tokenized_docs: List[List[str]]) -> "TFRetrieval":
        tf_matrix = self._build_index_from_tokens(tokenized_docs)
        # Normalisasi L2 setiap vektor dokumen agar perkalian dot = Cosine Similarity
        norms = np.sqrt(tf_matrix.multiply(tf_matrix).sum(axis=1)).A1
        norms[norms == 0] = 1.0
        inv_norms = sparse.diags(1.0 / norms)
        self.doc_matrix_norm = (inv_norms @ tf_matrix).tocsr()
        return self

    def score_query_tokens(self, query_tokens: List[str]) -> np.ndarray:
        assert self.doc_matrix_norm is not None
        counts = Counter(query_tokens)
        cols: List[int] = []
        vals: List[float] = []
        for term, tf in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                cols.append(idx)
                vals.append(float(tf))
        if not cols:
            return np.zeros(self.n_docs, dtype=np.float64)

        q_vals = np.array(vals, dtype=np.float64)
        q_norm = float(np.linalg.norm(q_vals))
        if q_norm == 0.0:
            return np.zeros(self.n_docs, dtype=np.float64)
        q_vals /= q_norm

        q_vec = sparse.csr_matrix(
            (q_vals, (np.zeros(len(cols), dtype=np.int32), cols)),
            shape=(1, len(self.vocab)),
            dtype=np.float64,
        )
        scores = (self.doc_matrix_norm @ q_vec.T).toarray().ravel()
        return scores


class TFIDFRetrieval(BaseRetrievalModel):
    """
    Model TF-IDF + Cosine Similarity.
    - Smooth IDF: idf(t) = ln((N + 1) / (df(t) + 1)) + 1
    - Opsi sublinear_tf: tf'(t, d) = 1 + ln(tf(t, d)) jika tf > 0
    - Skor akhir: Cosine Similarity antara vektor kueri dan vektor dokumen
    """

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        sublinear_tf: bool = False,
        min_df: int = 1,
    ) -> None:
        super().__init__(preprocessor=preprocessor, min_df=min_df)
        self.sublinear_tf = sublinear_tf
        self.idf: np.ndarray = np.array([], dtype=np.float64)
        self.doc_matrix_norm: sparse.csr_matrix | None = None

    def fit_tokenized(self, tokenized_docs: List[List[str]]) -> "TFIDFRetrieval":
        tf_matrix = self._build_index_from_tokens(tokenized_docs).tocsr()

        if self.sublinear_tf:
            tf_matrix = tf_matrix.copy()
            tf_matrix.data = 1.0 + np.log(tf_matrix.data)

        # Smooth IDF
        self.idf = np.log((self.n_docs + 1.0) / (self.df + 1.0)) + 1.0
        tfidf_matrix = tf_matrix @ sparse.diags(self.idf)

        # Normalisasi L2 untuk Cosine Similarity
        norms = np.sqrt(tfidf_matrix.multiply(tfidf_matrix).sum(axis=1)).A1
        norms[norms == 0] = 1.0
        self.doc_matrix_norm = (sparse.diags(1.0 / norms) @ tfidf_matrix).tocsr()
        return self

    def score_query_tokens(self, query_tokens: List[str]) -> np.ndarray:
        assert self.doc_matrix_norm is not None
        counts = Counter(query_tokens)
        cols: List[int] = []
        vals: List[float] = []
        for term, tf in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                tf_weight = (1.0 + np.log(tf)) if self.sublinear_tf else float(tf)
                cols.append(idx)
                vals.append(tf_weight * self.idf[idx])

        if not cols:
            return np.zeros(self.n_docs, dtype=np.float64)

        q_vals = np.array(vals, dtype=np.float64)
        q_norm = float(np.linalg.norm(q_vals))
        if q_norm == 0.0:
            return np.zeros(self.n_docs, dtype=np.float64)
        q_vals /= q_norm

        q_vec = sparse.csr_matrix(
            (q_vals, (np.zeros(len(cols), dtype=np.int32), cols)),
            shape=(1, len(self.vocab)),
            dtype=np.float64,
        )
        scores = (self.doc_matrix_norm @ q_vec.T).toarray().ravel()
        return scores


class BM25Retrieval(BaseRetrievalModel):
    """
    Model Okapi BM25 (Robertson & Zaragoza, 2009).

    Rumus:
        IDF(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
        score(D, Q) = sum_{t in Q} IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |D| / avgdl))

    Hyperparameter:
        k1 >= 0 : mengontrol saturasi frekuensi term (biasanya 1.2 - 2.0)
        b in [0, 1] : mengontrol penalti normalisasi panjang dokumen (biasanya 0.75)
    """

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        k1: float = 1.5,
        b: float = 0.75,
        min_df: int = 1,
    ) -> None:
        super().__init__(preprocessor=preprocessor, min_df=min_df)
        self.k1 = k1
        self.b = b
        self.idf: np.ndarray = np.array([], dtype=np.float64)
        self.bm25_matrix: sparse.csc_matrix | None = None

    def fit_tokenized(self, tokenized_docs: List[List[str]]) -> "BM25Retrieval":
        tf_matrix = self._build_index_from_tokens(tokenized_docs).tocoo()

        # IDF standar BM25+ / Lucene (selalu non-negatif)
        self.idf = np.log((self.n_docs - self.df + 0.5) / (self.df + 0.5) + 1.0)

        # Hitung bobot BM25 per elemen non-nol (doc_id, term_id)
        doc_ids = tf_matrix.row
        term_ids = tf_matrix.col
        tf_vals = tf_matrix.data

        dl_norm = 1.0 - self.b + self.b * (self.doc_lengths[doc_ids] / max(self.avgdl, 1e-9))
        denom = tf_vals + self.k1 * dl_norm
        weights = self.idf[term_ids] * (tf_vals * (self.k1 + 1.0)) / denom

        # Simpan sebagai CSC agar lookup kolom per term kueri sangat cepat
        self.bm25_matrix = sparse.csc_matrix(
            (weights, (doc_ids, term_ids)),
            shape=(self.n_docs, len(self.vocab)),
            dtype=np.float64,
        )
        return self

    def score_query_tokens(self, query_tokens: List[str]) -> np.ndarray:
        assert self.bm25_matrix is not None
        scores = np.zeros(self.n_docs, dtype=np.float64)
        indptr = self.bm25_matrix.indptr
        indices = self.bm25_matrix.indices
        data = self.bm25_matrix.data
        counts = Counter(query_tokens)
        for term, qtf in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                start, end = indptr[idx], indptr[idx + 1]
                if start < end:
                    scores[indices[start:end]] += data[start:end] * qtf
        return scores
