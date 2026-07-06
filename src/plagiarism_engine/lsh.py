import hashlib
from collections import defaultdict
from typing import Dict, List, Set, Tuple


class LSHIndex:
    """
    Locality Sensitive Hashing for MinHash signatures.

    It splits each signature into bands.
    Documents sharing at least one identical band become candidate pairs.
    """

    def __init__(self, num_perm: int = 128, bands: int = 32):
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands.")

        self.num_perm = num_perm
        self.bands = bands
        self.rows_per_band = num_perm // bands
        self.buckets: Dict[Tuple[int, str], List[str]] = defaultdict(list)
        self.signatures: Dict[str, List[int]] = {}

    @staticmethod
    def _hash_band(band_values: List[int]) -> str:
        raw = ",".join(map(str, band_values)).encode("utf-8")
        return hashlib.blake2b(raw, digest_size=8).hexdigest()

    def add(self, doc_id: str, signature: List[int]) -> None:
        if len(signature) != self.num_perm:
            raise ValueError("Signature length does not match num_perm.")

        self.signatures[doc_id] = signature

        for band_idx in range(self.bands):
            start = band_idx * self.rows_per_band
            end = start + self.rows_per_band
            band = signature[start:end]
            band_hash = self._hash_band(band)
            bucket_key = (band_idx, band_hash)
            self.buckets[bucket_key].append(doc_id)

    def query(self, signature: List[int]) -> Set[str]:
        if len(signature) != self.num_perm:
            raise ValueError("Signature length does not match num_perm.")

        candidates = set()

        for band_idx in range(self.bands):
            start = band_idx * self.rows_per_band
            end = start + self.rows_per_band
            band = signature[start:end]
            band_hash = self._hash_band(band)
            bucket_key = (band_idx, band_hash)

            for doc_id in self.buckets.get(bucket_key, []):
                candidates.add(doc_id)

        return candidates

    def candidate_pairs(self) -> Set[Tuple[str, str]]:
        pairs = set()

        for docs in self.buckets.values():
            if len(docs) < 2:
                continue

            docs = sorted(set(docs))

            for i in range(len(docs)):
                for j in range(i + 1, len(docs)):
                    pairs.add((docs[i], docs[j]))

        return pairs
