import re
import string
from typing import List, Set

# ادغام کلمات توقف انگلیسی و فارسی
ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "while", "is", "am", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "from", "by", "with", "about", "as",
    "at", "into", "through", "during", "before", "after", "above", "below",
    "up", "down", "out", "off", "over", "under", "again", "further",
    "this", "that", "these", "those", "it", "its", "i", "you", "he", "she",
    "we", "they", "them", "his", "her", "their", "our", "your", "my",
    "me", "him", "do", "does", "did", "doing", "have", "has", "had",
    "having", "not", "no", "so", "than", "too", "very", "can", "will",
    "just", "should", "now"
}

PERSIAN_STOPWORDS = {
    "و", "در", "به", "از", "که", "این", "را", "با", "است", "های", "اینکه",
    "برای", "آن", "شود", "شده", "خود", "ها", "درباره", "یک", "هم", "کند",
    "کرد", "بود", "نیز", "تا", "می‌شود", "می‌کند", "شد", "اما", "دهد",
    "همان", "دست", "همین", "طرح", "روی", "دهند", "کنند", "بر", "غیر",
    "باید", "دیگر", "کل", "بسیار", "سایر", "چنین", "همچنان", "هیچ"
}

ALL_STOPWORDS = ENGLISH_STOPWORDS.union(PERSIAN_STOPWORDS)

# علائم نگارشی فارسی و عربی علاوه بر انگلیسی
PUNCTUATION_TO_REMOVE = string.punctuation + "،؛؟«»"


def normalize_text(text: str) -> str:
    """
    Basic and advanced text normalization supporting English & Persian:
    - lowercase
    - remove URLs
    - unify Persian/Arabic characters (Ye, Kaf)
    - remove punctuation (English & Persian)
    - collapse whitespace
    """
    if text is None:
        return ""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Unify Arabic/Persian letters
    # تبدیل ی عربی و کشیده به ی استاندارد فارسی
    text = text.replace("ي", "ی").replace("ى", "ی")
    # تبدیل ک عربی به ک استاندارد فارسی
    text = text.replace("ك", "ک")
    
    # نیم‌فاصله‌ها را با فاصله معمولی جایگزین می‌کنیم تا توکن‌ها درست جدا شوند
    text = text.replace("\u200c", " ")

    # Replace punctuation with spaces
    translator = str.maketrans(PUNCTUATION_TO_REMOVE, " " * len(PUNCTUATION_TO_REMOVE))
    text = text.translate(translator)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    text = normalize_text(text)
    tokens = text.split()

    if remove_stopwords:
        tokens = [t for t in tokens if t not in ALL_STOPWORDS]

    return tokens


def word_shingles(text: str, k: int = 3, remove_stopwords: bool = True) -> Set[str]:
    """
    Convert text into word-level k-shingles.
    Handles short, empty, or anomalous texts safely.
    """
    tokens = tokenize(text, remove_stopwords=remove_stopwords)

    if len(tokens) == 0:
        return set()

    if len(tokens) < k:
        return {" ".join(tokens)}

    return {" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a and not set_b:
        return 1.0

    if not set_a or not set_b:
        return 0.0

    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))

    if union == 0:
        return 0.0

    return intersection / union
