"""Basic unit tests for preprocessing, urgency rubric, priority queue, and classifier."""

import unittest

from src.classifier import TextClassifier
from src.data_loader import assign_urgency, matched_urgency_words
from src.preprocessing import Preprocessor
from src.priority import rank_incidents


class TestEmergencyCommandCenter(unittest.TestCase):
    def test_preprocessor_keeps_emergency_words(self):
        cleaned = Preprocessor().clean("FIRE! No water near http://example.com @help")
        self.assertIn("fire", cleaned.split())
        self.assertIn("no", cleaned.split())
        self.assertNotIn("http", cleaned)
        self.assertNotIn("help", cleaned)

    def test_assign_urgency_handles_punctuation(self):
        self.assertEqual(assign_urgency("People trapped!", "infrastructure"), "Critical")
        self.assertEqual(assign_urgency("Need repairs urgent?", "infrastructure"), "High")
        self.assertEqual(assign_urgency("Power outage on 5th st", "infrastructure"), "Low")
        self.assertEqual(assign_urgency("Building roof damaged", "shelter_and_buildings"), "Medium")
        self.assertEqual(matched_urgency_words("URGENT! someone trapped"), (["trapped"], ["urgent"]))

    def test_priority_queue_ordering_and_tiebreak(self):
        items = [
            {"id": "low", "urgency": "Low", "urgency_confidence": 0.99},
            {"id": "crit_low_conf", "urgency": "Critical", "urgency_confidence": 0.60},
            {"id": "crit_high_conf", "urgency": "Critical", "urgency_confidence": 0.90},
            {"id": "high", "urgency": "High", "urgency_confidence": 0.80},
        ]
        ordered = [item["id"] for item in rank_incidents(items)]
        self.assertEqual(ordered, ["crit_high_conf", "crit_low_conf", "high", "low"])

    def test_classifier_train_predict_explain(self):
        texts = [
            "big fire burning the house", "house on fire smoke", "wildfire near road",
            "need clean water now", "no food or water", "send drinking water",
        ]
        labels = ["fire", "fire", "fire", "food_and_water", "food_and_water", "food_and_water"]
        clf = TextClassifier("test")
        clf.train(texts, labels)

        pred = clf.predict("fire burning building")
        self.assertEqual(pred["label"], "fire")
        self.assertGreater(pred["confidence"], 0.5)
        self.assertGreater(pred["known_words"], 0)
        self.assertEqual(list(clf.predict_many(["fire burning", "clean water"])), ["fire", "food_and_water"])
        self.assertTrue(len(clf.explain("fire burning building", "fire")) > 0)
        self.assertTrue(len(clf.explain("clean water now", "food_and_water")) > 0)

        unknown = clf.predict("zzzzzz qqqqqq")
        self.assertEqual(unknown["known_words"], 0)


if __name__ == "__main__":
    unittest.main()
