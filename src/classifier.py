import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB

from src.preprocessing import Preprocessor


def _sqrt_class_weights(labels):
    labels = list(labels)
    classes, counts = np.unique(labels, return_counts=True)
    n, k = len(labels), len(classes)
    return {c: float(np.sqrt(n / (k * cnt))) for c, cnt in zip(classes, counts)}


class TextClassifier:
    LR_WEIGHT = 3.0
    NB_WEIGHT = 1.0

    def __init__(self, name="classifier"):
        self.name = name
        self.preprocessor = Preprocessor()       # cleans the text
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
            min_df=3, max_features=20000)
        self.model = None
        self.nb_model = None

    def _transform(self, texts, fit=False):
        cleaned = [self.preprocessor.clean(t) for t in texts]
        if fit:
            xw = self.word_vectorizer.fit_transform(cleaned)
            xc = self.char_vectorizer.fit_transform(cleaned)
        else:
            xw = self.word_vectorizer.transform(cleaned)
            xc = self.char_vectorizer.transform(cleaned)
        return hstack([xw, xc]).tocsr()

    def _predict_proba(self, features):
        lr_probs = self.model.predict_proba(features)
        nb_probs = self.nb_model.predict_proba(features)
        total = self.LR_WEIGHT + self.NB_WEIGHT
        return (self.LR_WEIGHT * lr_probs + self.NB_WEIGHT * nb_probs) / total

    def train(self, texts, labels):
        """Learn from many reports and their correct labels."""
        labels = list(labels)
        features = self._transform(texts, fit=True)
        weights = _sqrt_class_weights(labels)
        self.model = LogisticRegression(
            max_iter=1000, class_weight=weights, C=2.0)
        self.nb_model = ComplementNB(alpha=0.5)
        self.model.fit(features, labels)
        self.nb_model.fit(features, labels)

    def predict_many(self, texts):
        """Predict labels for a list of reports (used when testing the model)."""
        features = self._transform(texts, fit=False)
        probs = self._predict_proba(features)
        return self.model.classes_[probs.argmax(axis=1)]

    def predict(self, text):
        """Predict ONE report. Returns a dictionary with the label and confidence."""
        features = self._transform([text], fit=False)
        probabilities = self._predict_proba(features)[0]        # one number per class
        best = int(probabilities.argmax())                      # position of the largest
        return {
            "label": str(self.model.classes_[best]),
            "confidence": float(probabilities[best]),
            "known_words": int(self.word_vectorizer.transform(
                [self.preprocessor.clean(text)]).nnz),
            "probabilities": {str(c): float(p)
                              for c, p in zip(self.model.classes_, probabilities)},
        }

    def explain(self, text, label, top_n=3):
        """Return up to top_n word features of the report supporting the label."""
        cleaned = self.preprocessor.clean(text)
        word_features = self.word_vectorizer.transform([cleaned])
        word_positions = word_features.nonzero()[1]       # columns of the words present
        if len(word_positions) == 0:
            return []                                     # the model knows none of the words

        n_words = word_features.shape[1]
        class_index = list(self.model.classes_).index(label)
        if len(self.model.classes_) == 2:
            weights = self.model.coef_[0, :n_words] if class_index == 1 else -self.model.coef_[0, :n_words]
        else:
            weights = self.model.coef_[class_index, :n_words]
        names = self.word_vectorizer.get_feature_names_out()

        scored = []
        for position in word_positions:
            score = word_features[0, position] * weights[position]
            if score > 0:                                 # only words that support the label
                scored.append((score, names[position]))
        scored.sort(reverse=True)                         # strongest evidence first
        return [word for _, word in scored[:top_n]]
