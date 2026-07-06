import hashlib
import random
from typing import Iterable, List, Set


class MinHasher:
    """
    MinHash implementation from scratch.

    It estimates Jaccard similarity between two sets.
    """

    def __init__(self, num_perm: int = 128, seed: int = 42):
        self.num_perm = num_perm
        self.seed = seed

        # Large prime greater than 2^32
        self.prime = 4294967311
        self.max_hash = (1 << 32) - 1

        rng = random.Random(seed)

        self.hash_a = [rng.randint(1, self.prime - 1) for _ in range(num_perm)]
        self.hash_b = [rng.randint(0, self.prime - 1) for _ in range(num_perm)]

    @staticmethod
    def _stable_hash(value: str) -> int:
        """
        Stable 32-bit hash using blake2b.
        Python's built-in hash() is randomized between runs, so we do not use it.
        """
        value = str(value).encode("utf-8")
        digest = hashlib.blake2b(value, digest_size=4).digest()
        return int.from_bytes(digest, byteorder="big", signed=False)

    def signature(self, items: Iterable[str]) -> List[int]:
        items = list(items)

        if len(items) == 0:
            return [self.max_hash] * self.num_perm

        signature = [self.max_hash] * self.num_perm

        for item in items:
            x = self._stable_hash(item)

            for i in range(self.num_perm):
                h = (self.hash_a[i] * x + self.hash_b[i]) % self.prime
                h = h & self.max_hash

                if h < signature[i]:
                    signature[i] = h

        return signature

    @staticmethod
    def estimate_jaccard_from_signatures(sig_a: List[int], sig_b: List[int]) -> float:
        if len(sig_a) != len(sig_b):
            raise ValueError("Signatures must have the same length.")

        if len(sig_a) == 0:
            return 0.0

        equal_count = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
        return equal_count / len(sig_a)
