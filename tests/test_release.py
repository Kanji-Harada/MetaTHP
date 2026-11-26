"""Small dependency-free checks for the publication wrapper and evaluation rule."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from contextlib import nullcontext

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'esm2'))
from evaluate import metrics
from check_release import check
from esm2_const import encode_sequences, div_construct


class ReleaseTests(unittest.TestCase):
    def test_dataset_and_reference(self):
        self.assertEqual(check()['status'], 'PASS')

    def test_strict_threshold(self):
        result = metrics([0, 1], [0.50, 0.51])
        self.assertEqual((result['TN'], result['TP'], result['FP'], result['FN']), (1, 1, 0, 0))

    def test_auc_ties(self):
        self.assertEqual(metrics([0, 1], [0.50, 0.50])['AUROC'], 0.5)

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            metrics([0, 1], [0.1, float('nan')])

    def test_esm2_special_tokens_and_padding(self):
        short, longest = encode_sequences(['AC', 'A' * 31], 31)
        self.assertEqual(short[:4], [0, 5, 23, 2])
        self.assertEqual(short[4:], [1] * 29)
        self.assertEqual(len(longest), 33)
        self.assertEqual(longest[-1], 2)
        with self.assertRaises(ValueError):
            encode_sequences(['A' * 32], 31)

    def test_esm2_batch_remainder_and_layer(self):
        class Values(list):
            def detach(self): return self
            def cpu(self): return self

        class Model:
            def __init__(self): self.batch_sizes = []
            def eval(self): return self
            def __call__(self, tokens, repr_layers, return_contacts):
                self.batch_sizes.append(len(tokens))
                self_test.assertEqual(repr_layers, [5])
                self_test.assertFalse(return_contacts)
                return {'representations': {5: Values(tokens)}}

        self_test = self
        fake_torch = SimpleNamespace(tensor=lambda values, **kwargs: values,
                                     long='long', no_grad=nullcontext)
        model = Model()
        with patch.dict(sys.modules, {'torch': fake_torch}):
            values = div_construct(['AC', 'DE', 'FG'], model, 31, 2)
        self.assertEqual(model.batch_sizes, [2, 1])
        self.assertEqual(list(values), ['AC', 'DE', 'FG'])
        self.assertTrue(all(len(value) == 33 for value in values.values()))


if __name__ == '__main__':
    unittest.main()
