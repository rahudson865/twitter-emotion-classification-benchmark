import unittest
import numpy as np
from benchmark import EMOTIONS, parse_label, validate_rows, train_baselines


class BenchmarkTests(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(parse_label("Joy"), 1)
        self.assertEqual(parse_label("5"), 5)
        with self.assertRaises(ValueError):
            parse_label("unknown")

    def test_invalid_text(self):
        with self.assertRaises(ValueError):
            validate_rows([{"text": " ", "label": 1}])

    def test_baselines(self):
        texts = [f"{emotion} emotion example {i}" for emotion in EMOTIONS for i in range(3)]
        labels = np.repeat(np.arange(6), 3)
        runs = list(train_baselines(texts, labels, ["joy emotion", "fear emotion"]))
        self.assertEqual(len(runs), 2)
        for _, pred, _ in runs:
            self.assertEqual(pred.shape, (2,))
            self.assertTrue(set(pred).issubset(set(range(6))))


if __name__ == "__main__":
    unittest.main()
