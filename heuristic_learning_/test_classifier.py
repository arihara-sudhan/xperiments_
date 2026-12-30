"""Regression tests using the training set only."""

from pathlib import Path
import unittest

from heuristic_classifier import GLORY_LILY, SUNFLOWER, classify, image_features


TRAIN_ROOT = Path(__file__).parent / "dataset" / "train"


class ClassifierRegressionTests(unittest.TestCase):
    def test_all_training_examples_are_classified_correctly(self) -> None:
        for expected in (GLORY_LILY, SUNFLOWER):
            for path in sorted((TRAIN_ROOT / expected).glob("*.png")):
                self.assertEqual(classify(path), expected, path)

    def test_feature_margin_is_wider_than_the_decision_threshold(self) -> None:
        glory = [image_features(path)["gold_fraction"] for path in sorted((TRAIN_ROOT / GLORY_LILY).glob("*.png"))]
        sunflowers = [image_features(path)["gold_fraction"] for path in sorted((TRAIN_ROOT / SUNFLOWER).glob("*.png"))]
        self.assertLess(max(glory), 0.30)
        self.assertGreater(min(sunflowers), 0.30)


if __name__ == "__main__":
    unittest.main()
