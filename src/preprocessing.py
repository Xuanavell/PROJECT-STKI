"""
Modul preprocessing teks untuk Sistem Temu Kembali Informasi (STKI).

Mencakup:
1. Case folding (konversi ke huruf kecil)
2. Pembersihan teks (hapus URL, email, tanda baca, angka)
3. Tokenisasi
4. Stopword removal (daftar stopword standar bahasa Inggris)
5. Stemming menggunakan algoritma Porter Stemmer (Porter, 1980)
6. Pembentukan n-gram (unigram / bigram)
"""

import re
from typing import List, Tuple

# Daftar stopword standar bahasa Inggris (konsisten dengan NLTK / scikit-learn)
ENGLISH_STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an",
    "and", "any", "are", "aren", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can", "couldn",
    "couldn't", "d", "did", "didn", "didn't", "do", "does", "doesn", "doesn't",
    "doing", "don", "don't", "down", "during", "each", "few", "for", "from",
    "further", "had", "hadn", "hadn't", "has", "hasn", "hasn't", "have", "haven",
    "haven't", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "isn", "isn't", "it", "it's",
    "its", "itself", "just", "ll", "m", "ma", "me", "mightn", "mightn't", "more",
    "most", "mustn", "mustn't", "my", "myself", "needn", "needn't", "no", "nor",
    "not", "now", "o", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan", "shan't",
    "she", "she's", "should", "should've", "shouldn", "shouldn't", "so", "some",
    "such", "t", "than", "that", "that'll", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "ve", "very", "was", "wasn", "wasn't",
    "we", "were", "weren", "weren't", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "won", "won't", "wouldn", "wouldn't",
    "y", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself",
    "yourselves", "would", "could", "also", "one", "two", "get", "like", "know",
    "think", "make", "go", "see", "well", "much", "even", "may", "might", "must",
    "us", "say", "said", "use", "used", "using", "many", "really", "way", "still",
})

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+")
_TOKEN_RE = re.compile(r"[a-z]{2,}")


class PorterStemmer:
    """
    Implementasi algoritma Porter Stemmer (M. F. Porter, 1980) dalam Python murni.
    Mengubah kata bahasa Inggris ke bentuk dasarnya (stem) melalui 5 tahap aturan.
    """

    def __init__(self) -> None:
        self._cache: dict[str, str] = {}

    @staticmethod
    def _is_consonant(word: str, i: int) -> bool:
        ch = word[i]
        if ch in "aeiou":
            return False
        if ch == "y":
            return i == 0 or not PorterStemmer._is_consonant(word, i - 1)
        return True

    def _measure(self, word: str) -> int:
        """Menghitung measure (m): jumlah pola VC (vokal diikuti konsonan)."""
        n = len(word)
        i = 0
        # Lewati konsonan awal
        while i < n and self._is_consonant(word, i):
            i += 1
        m = 0
        while i < n:
            while i < n and not self._is_consonant(word, i):
                i += 1
            if i >= n:
                break
            while i < n and self._is_consonant(word, i):
                i += 1
            m += 1
        return m

    def _contains_vowel(self, word: str) -> bool:
        return any(not self._is_consonant(word, i) for i in range(len(word)))

    def _ends_double_consonant(self, word: str) -> bool:
        return len(word) >= 2 and word[-1] == word[-2] and self._is_consonant(word, len(word) - 1)

    def _ends_cvc(self, word: str) -> bool:
        if len(word) < 3:
            return False
        if (
            self._is_consonant(word, len(word) - 1)
            and not self._is_consonant(word, len(word) - 2)
            and self._is_consonant(word, len(word) - 3)
        ):
            return word[-1] not in "wxy"
        return False

    def _step1a(self, word: str) -> str:
        if word.endswith("sses"):
            return word[:-2]
        if word.endswith("ies"):
            return word[:-2]
        if word.endswith("ss"):
            return word
        if word.endswith("s"):
            return word[:-1]
        return word

    def _step1b(self, word: str) -> str:
        flag = False
        if word.endswith("eed"):
            stem = word[:-3]
            if self._measure(stem) > 0:
                return stem + "ee"
            return word
        elif word.endswith("ed"):
            stem = word[:-2]
            if self._contains_vowel(stem):
                word = stem
                flag = True
        elif word.endswith("ing"):
            stem = word[:-3]
            if self._contains_vowel(stem):
                word = stem
                flag = True

        if flag:
            if word.endswith(("at", "bl", "iz")):
                word += "e"
            elif self._ends_double_consonant(word) and word[-1] not in "lsz":
                word = word[:-1]
            elif self._measure(word) == 1 and self._ends_cvc(word):
                word += "e"
        return word

    def _step1c(self, word: str) -> str:
        if word.endswith("y") and self._contains_vowel(word[:-1]):
            return word[:-1] + "i"
        return word

    def _step2(self, word: str) -> str:
        suffixes = (
            ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
            ("anci", "ance"), ("izer", "ize"), ("abli", "able"),
            ("alli", "al"), ("entli", "ent"), ("eli", "e"),
            ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
            ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
            ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
            ("iviti", "ive"), ("biliti", "ble"),
        )
        for suf, rep in suffixes:
            if word.endswith(suf):
                stem = word[: -len(suf)]
                if self._measure(stem) > 0:
                    return stem + rep
                return word
        return word

    def _step3(self, word: str) -> str:
        suffixes = (
            ("icate", "ic"), ("ative", ""), ("alize", "al"),
            ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", ""),
        )
        for suf, rep in suffixes:
            if word.endswith(suf):
                stem = word[: -len(suf)]
                if self._measure(stem) > 0:
                    return stem + rep
                return word
        return word

    def _step4(self, word: str) -> str:
        suffixes = (
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
            "ement", "ment", "ent", "ou", "ism", "ate", "iti", "ous",
            "ive", "ize",
        )
        for suf in suffixes:
            if word.endswith(suf):
                stem = word[: -len(suf)]
                if self._measure(stem) > 1:
                    return stem
                return word
        if word.endswith("ion"):
            stem = word[:-3]
            if stem and stem[-1] in "st" and self._measure(stem) > 1:
                return stem
        return word

    def _step5a(self, word: str) -> str:
        if word.endswith("e"):
            stem = word[:-1]
            m = self._measure(stem)
            if m > 1 or (m == 1 and not self._ends_cvc(stem)):
                return stem
        return word

    def _step5b(self, word: str) -> str:
        if self._measure(word) > 1 and self._ends_double_consonant(word) and word.endswith("l"):
            return word[:-1]
        return word

    def stem(self, word: str) -> str:
        if len(word) <= 2:
            return word
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        w = self._step1a(word)
        w = self._step1b(w)
        w = self._step1c(w)
        w = self._step2(w)
        w = self._step3(w)
        w = self._step4(w)
        w = self._step5a(w)
        w = self._step5b(w)
        self._cache[word] = w
        return w


class TextPreprocessor:
    """Pipeline preprocessing teks dengan konfigurasi yang dapat divariasikan."""

    def __init__(
        self,
        use_stopwords: bool = True,
        use_stemming: bool = True,
        ngram_range: Tuple[int, int] = (1, 1),
    ) -> None:
        self.use_stopwords = use_stopwords
        self.use_stemming = use_stemming
        self.ngram_range = ngram_range
        self.stemmer = PorterStemmer()

    def process(self, text: str) -> List[str]:
        """Menjalankan seluruh tahap preprocessing dan mengembalikan daftar term."""
        # 1. Case folding & pembersihan URL/email
        cleaned = text.lower()
        cleaned = _URL_RE.sub(" ", cleaned)
        cleaned = _EMAIL_RE.sub(" ", cleaned)

        # 2. Tokenisasi (hanya kata alfabet minimal 2 huruf)
        tokens = _TOKEN_RE.findall(cleaned)

        # 3. Stopword removal (opsional)
        if self.use_stopwords:
            tokens = [tok for tok in tokens if tok not in ENGLISH_STOPWORDS]

        # 4. Stemming Porter (opsional)
        if self.use_stemming:
            tokens = [self.stemmer.stem(tok) for tok in tokens]

        # 5. Pembentukan n-gram sesuai ngram_range
        min_n, max_n = self.ngram_range
        if min_n == 1 and max_n == 1:
            return tokens

        terms: List[str] = []
        if min_n == 1:
            terms.extend(tokens)
        for n in range(max(2, min_n), max_n + 1):
            if len(tokens) >= n:
                terms.extend("_".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
        return terms
