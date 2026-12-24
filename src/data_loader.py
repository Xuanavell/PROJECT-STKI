"""
Modul pemuatan dan pembagian dataset 20 Newsgroups secara konsisten.

- Menggunakan arsip resmi 20 Newsgroups (20news-bydate.tar.gz) yang sama dengan
  scikit-learn (`fetch_20newsgroups`).
- Membersihkan header, footer, dan kutipan balasan pada isi dokumen korpus
  agar evaluasi pencarian benar-benar menguji pencocokan isi teks.
- Memisahkan data secara stratified dengan `random_state=42` menjadi:
  1. Korpus Dokumen (80%)  -> diindeks oleh mesin pencari
  2. Validation Queries (10%) -> untuk tuning hyperparameter
  3. Test Queries (10%) -> untuk evaluasi akhir secara adil
"""

from __future__ import annotations

import os
import re
import tarfile
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

ARCHIVE_URL = "https://ndownloader.figshare.com/files/5975967"
ARCHIVE_FILENAME = "20news-bydate.tar.gz"

# 6 kategori topik yang jelas dan kontras dari 20 Newsgroups
SELECTED_CATEGORIES = [
    "comp.graphics",
    "rec.autos",
    "rec.sport.baseball",
    "sci.med",
    "sci.space",
    "talk.politics.guns",
]

_QUOTE_RE = re.compile(r"(writes in|writes:|wrote:|says:|said:|^In article|^Quoted from|^\||^>)")
_SUBJECT_PREFIX_RE = re.compile(r"^(re|fwd|fw)\s*:\s*", re.IGNORECASE)


@dataclass
class DatasetSplit:
    categories: List[str]
    corpus_docs: List[str]
    corpus_subjects: List[str]
    corpus_labels: np.ndarray
    val_queries: List[str]
    val_labels: np.ndarray
    test_queries: List[str]
    test_labels: np.ndarray


def _extract_subject(raw_text: str) -> str:
    """Mengambil baris Subject dari header asli sebelum header dibuang."""
    header, _, _ = raw_text.partition("\n\n")
    for line in header.splitlines():
        if line.lower().startswith("subject:"):
            subj = line.split(":", 1)[1].strip()
            while _SUBJECT_PREFIX_RE.match(subj):
                subj = _SUBJECT_PREFIX_RE.sub("", subj).strip()
            return subj
    return ""


def _strip_newsgroup_header(text: str) -> str:
    """Membuang header email/newsgroup (bagian sebelum baris kosong pertama)."""
    _before, _blankline, after = text.partition("\n\n")
    return after


def _strip_newsgroup_quoting(text: str) -> str:
    """Membuang baris kutipan balasan ('>', '|', 'writes:', dll.)."""
    good_lines = [line for line in text.splitlines() if not _QUOTE_RE.search(line)]
    return "\n".join(good_lines)


def _strip_newsgroup_footer(text: str) -> str:
    """Membuang blok tanda tangan (signature/footer) di akhir pesan."""
    lines = text.strip().splitlines()
    for line_num in range(len(lines) - 1, -1, -1):
        line = lines[line_num]
        if line.strip().strip("-") == "":
            break
    else:
        return text

    if line_num > 0:
        # Hapus footer jika berada di 15 baris terakhir
        if len(lines) - line_num <= 15:
            return "\n".join(lines[:line_num])
    return text


def _clean_body(raw_text: str) -> str:
    body = _strip_newsgroup_header(raw_text)
    body = _strip_newsgroup_quoting(body)
    body = _strip_newsgroup_footer(body)
    return body.strip()


def _build_query_from_doc(subject: str, body: str, max_body_words: int = 12) -> str:
    """
    Membentuk kueri pencarian realistis dari dokumen validasi/uji:
    menggabungkan judul Subject + 12 kata pertama dari isi dokumen.
    Dokumen kueri ini TIDAK masuk ke korpus indeks sehingga tidak ada kebocoran data.
    """
    body_words = re.findall(r"[A-Za-z]{2,}", body)[:max_body_words]
    parts = []
    if subject:
        parts.append(subject)
    if body_words:
        parts.append(" ".join(body_words))
    return " ".join(parts).strip()


def ensure_dataset_downloaded(data_dir: str) -> str:
    """Mengunduh arsip 20 Newsgroups jika belum tersedia di folder data/."""
    os.makedirs(data_dir, exist_ok=True)
    archive_path = os.path.join(data_dir, ARCHIVE_FILENAME)
    if not os.path.exists(archive_path):
        print(f"Mengunduh dataset 20 Newsgroups dari {ARCHIVE_URL} ...")
        req = urllib.request.Request(
            ARCHIVE_URL,
            headers={"User-Agent": "Mozilla/5.0 (STKI-Project-Downloader)"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, open(archive_path, "wb") as out_f:
            out_f.write(resp.read())
        print(f"Dataset tersimpan di: {archive_path}")
    return archive_path


def load_20newsgroups_split(
    data_dir: str = "data",
    categories: List[str] | None = None,
    random_state: int = 42,
    min_words: int = 20,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> DatasetSplit:
    """
    Memuat 6 kategori 20 Newsgroups dan membagi secara stratified (80/10/10)
    dengan seed tetap agar eksperimen adil dan reproducible.
    """
    selected = categories or SELECTED_CATEGORIES
    cat_to_idx: Dict[str, int] = {c: i for i, c in enumerate(selected)}
    archive_path = ensure_dataset_downloaded(data_dir)

    docs_by_cat: Dict[int, List[Tuple[str, str, str]]] = {i: [] for i in range(len(selected))}

    # Baca arsip tar.gz secara berurutan (single-pass) agar sangat cepat,
    # lalu urutkan berdasarkan nama file di memori agar deterministik.
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if len(parts) < 3:
                continue
            cat_name = parts[1]
            if cat_name not in cat_to_idx:
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            raw_text = f.read().decode("latin-1", errors="ignore")
            subject = _extract_subject(raw_text)
            body = _clean_body(raw_text)

            # Filter dokumen yang terlalu pendek setelah pembersihan header/footer/quote
            word_count = len(re.findall(r"[A-Za-z]{2,}", body))
            if word_count < min_words:
                continue
            docs_by_cat[cat_to_idx[cat_name]].append((member.name, subject, body))

    for cat_idx in docs_by_cat:
        docs_by_cat[cat_idx].sort(key=lambda item: item[0])

    rng = np.random.default_rng(random_state)

    corpus_docs: List[str] = []
    corpus_subjects: List[str] = []
    corpus_labels: List[int] = []
    val_queries: List[str] = []
    val_labels: List[int] = []
    test_queries: List[str] = []
    test_labels: List[int] = []

    for cat_idx in range(len(selected)):
        items = docs_by_cat[cat_idx]
        perm = rng.permutation(len(items))
        n_total = len(items)
        n_val = max(1, int(round(n_total * val_ratio)))
        n_test = max(1, int(round(n_total * test_ratio)))

        val_indices = perm[:n_val]
        test_indices = perm[n_val : n_val + n_test]
        corpus_indices = perm[n_val + n_test :]

        for idx in corpus_indices:
            _name, subj, body = items[idx]
            corpus_docs.append(body)
            corpus_subjects.append(subj)
            corpus_labels.append(cat_idx)

        for idx in val_indices:
            _name, subj, body = items[idx]
            val_queries.append(_build_query_from_doc(subj, body))
            val_labels.append(cat_idx)

        for idx in test_indices:
            _name, subj, body = items[idx]
            test_queries.append(_build_query_from_doc(subj, body))
            test_labels.append(cat_idx)

    return DatasetSplit(
        categories=selected,
        corpus_docs=corpus_docs,
        corpus_subjects=corpus_subjects,
        corpus_labels=np.array(corpus_labels, dtype=np.int32),
        val_queries=val_queries,
        val_labels=np.array(val_labels, dtype=np.int32),
        test_queries=test_queries,
        test_labels=np.array(test_labels, dtype=np.int32),
    )


# 6 kueri kata kunci manual (1 per kategori) untuk demo contoh hasil Top-5
MANUAL_SAMPLE_QUERIES: List[Tuple[str, str]] = [
    ("comp.graphics", "3d polygon rendering ray tracing image format"),
    ("rec.autos", "car engine oil transmission brake mileage"),
    ("rec.sport.baseball", "baseball pitcher batting average home run league"),
    ("sci.med", "medical doctor patient cancer disease treatment"),
    ("sci.space", "nasa space shuttle orbit launch satellite"),
    ("talk.politics.guns", "gun control firearm weapon law amendment"),
]
