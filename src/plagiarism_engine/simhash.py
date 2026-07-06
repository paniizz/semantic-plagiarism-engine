import hashlib
import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional


class SimHasher:
    """
    TF-IDF Weighted SimHash implementation from scratch.
    """

    def __init__(self, n_bits: int = 64):
        self.n_bits = n_bits

    def _hash_token(self, token: str) -> int:
        digest_size = self.n_bits // 8
        digest = hashlib.blake2b(
            str(token).encode("utf-8"),
            digest_size=digest_size
        ).digest()
        return int.from_bytes(digest, byteorder="big", signed=False)

    @staticmethod
    def build_idf(documents_tokens: List[List[str]]) -> Dict[str, float]:
        n_docs = len(documents_tokens)
        df = defaultdict(int)

        for tokens in documents_tokens:
            for token in set(tokens):
                df[token] += 1

        idf = {}
        for token, count in df.items():
            idf[token] = math.log((1 + n_docs) / (1 + count)) + 1

        return idf

    def fingerprint(
        self,
        tokens: Iterable[str],
        idf: Optional[Dict[str, float]] = None
    ) -> int:
        tokens = list(tokens)

        if len(tokens) == 0:
            return 0

        tf = Counter(tokens)
        vector = [0.0] * self.n_bits

        for token, count in tf.items():
            tf_weight = 1.0 + math.log(count)

            if idf is None:
                weight = tf_weight
            else:
                weight = tf_weight * idf.get(token, 1.0)

            token_hash = self._hash_token(token)

            for bit_idx in range(self.n_bits):
                bit_mask = 1 << bit_idx

                if token_hash & bit_mask:
                    vector[bit_idx] += weight
                else:
                    vector[bit_idx] -= weight

        fingerprint = 0
        for bit_idx, value in enumerate(vector):
            if value >= 0:
                fingerprint |= (1 << bit_idx)

        return fingerprint

    @staticmethod
    def hamming_distance(fp_a: int, fp_b: int) -> int:
        return bin(fp_a ^ fp_b).count("1")

    def similarity_from_hamming(self, fp_a: int, fp_b: int) -> float:
        distance = self.hamming_distance(fp_a, fp_b)
        return 1.0 - (distance / self.n_bits)
