import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


class Preprocessor:
    # Keep negation and emergency-context words that sklearn drops by default
    WORDS_TO_KEEP = {
        "fire", "call", "no", "not", "nothing", "nobody", "none", "cannot",
        "without", "down", "out", "found", "cry", "empty", "under", "over",
    }

    def __init__(self):
        self.stopwords = set(ENGLISH_STOP_WORDS) - self.WORDS_TO_KEEP

    def clean(self, text):
        text = str(text).lower()
        text = re.sub(r"http\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        words = [w for w in text.split() if w not in self.stopwords]
        return " ".join(words)
