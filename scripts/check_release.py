#!/usr/bin/env python3
"""Validate datasets, source integrity and reference predictions without training."""
import ast
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

from evaluate import metrics, read_csv

ROOT = Path(__file__).resolve().parents[1]


def records(path):
    rows = read_csv(path)
    result = [(row['seq'].strip(), int(row['label'])) for row in rows]
    assert all(4 <= len(s) <= 31 and set(s) <= set('ACDEFGHIKLMNPQRSTVWY') and y in (0, 1) for s, y in result), path
    return result


def check(root=ROOT):
    train = records(root / 'data/main/train.csv')
    test = records(root / 'data/main/test.csv')
    assert len(train) == 976 and Counter(y for _, y in train) == {0: 488, 1: 488}
    assert len(test) == 326 and Counter(y for _, y in test) == {0: 163, 1: 163}
    assert len({s for s, _ in train + test}) == 1302
    assert records(root / 'data/dataset/independent_test/THP/main_independent_test.csv') == test
    seen = []
    folds = []
    for fold in range(1, 6):
        folder = root / 'data/dataset/cross_val' / str(fold)
        a = records(folder / f'cv_train_{fold}.csv')
        b = records(folder / f'cv_val_{fold}.csv')
        assert not set(a) & set(b)
        assert Counter(a + b) == Counter(train)
        seen.extend(b)
        folds.append(dict(fold=fold, train=len(a), validation=len(b)))
    assert Counter(seen) == Counter(train)
    py_files = list(root.rglob('*.py'))
    for path in py_files:
        ast.parse(path.read_text(), filename=path.relative_to(root).as_posix())
    if (root / 'release_manifest.csv').exists():
        for row in read_csv(root / 'release_manifest.csv'):
            path = root / row['file']
            assert path.is_file() and path.stat().st_size == int(row['bytes']), path
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'], path
    # Plain-text historic coefficients provide a safe, inspectable reference, not executable pickles.
    weights = next(r for r in read_csv(root / 'reference_results/final_lr_weights.csv') if r[''] == 'oof_weight')
    inputs = read_csv(root / 'reference_results/test_base_probabilities.csv')
    saved = read_csv(root / 'reference_results/test_predictions.csv')
    features = [name for name in weights if name not in ('', 'intercept')]
    assert len(features) == 10 and len(inputs) == len(saved) == 326
    probabilities = []
    for x, reference, (sequence, label) in zip(inputs, saved, test):
        assert x['sequence'] == reference['sequence'] == sequence
        assert int(x['label']) == int(reference['label']) == label
        z = float(weights['intercept']) + sum(float(weights[k]) * float(x[k]) for k in features)
        probability = 1 / (1 + math.exp(-z))
        assert abs(probability - float(reference['probability'])) < 1e-12
        probabilities.append(probability)
    result = metrics([y for _, y in test], probabilities)
    assert (result['TP'], result['TN'], result['FP'], result['FN']) == (147, 141, 22, 16)
    historical = read_csv(root / 'reference_results/stacking_selection_historical.csv')
    candidates = [r for r in historical if r[''].endswith('_valid') and not r[''].startswith('max')]
    assert len(candidates) == 26 and max(candidates, key=lambda r: float(r['Acc']))[''] == '10_valid'
    return dict(status='PASS', training_sequences=len(train), test_sequences=len(test), folds=folds,
                python_sources_parsed=len(py_files), reference_test=result,
                training_executed=False, esm2_source_available=(root / 'esm2/esm2_const.py').is_file(),
                note='Static/data checks and reference prediction evaluation; ML/DL training dependencies not exercised')


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
