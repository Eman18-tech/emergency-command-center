import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


class Preprocessor:
    """Turns messy text into clean, lowercase words."""

    WORDS_TO_KEEP = {
        "fire", "call", "no", "not", "nothing", "nobody", "none", "cannot",
        "without", "down", "out", "found", "cry", "empty", "under", "over",
    }

    def __init__(self):
        self.stopwords = set(ENGLISH_STOP_WORDS) - self.WORDS_TO_KEEP

    def clean(self, text):
        """Return the cleaned version of one report (a single string)."""
        text = str(text).lower()                    #lowercase everything
        text = re.sub(r"http\S+", " ", text)        #remove web links
        text = re.sub(r"@\w+", " ", text)           #remove @mentions
        text = re.sub(r"[^a-z\s]", " ", text)       #keep only letters and spaces
        words = text.split()                        #split into words (tokens)
        words = [w for w in words if w not in self.stopwords]   #drop stopwords
        return " ".join(words)                      #glue the words back together
