#!/usr/bin/env python3
"""Evaluate a selected MetaTHP model at a fixed threshold; never choose k on Test."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def auroc(labels, probabilities):
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError('AUROC requires both classes')
    ordered = sorted(zip(probabilities, labels))
    score = negative_before = start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        positive_ties = sum(y for _, y in ordered[start:end])
        negative_ties = end - start - positive_ties
        score += positive_ties * (negative_before + negative_ties / 2)
        negative_before += negative_ties
        start = end
    return score / (positives * negatives)


def metrics(labels, probabilities, threshold=0.50):
    if not labels or len(labels) != len(probabilities):
        raise ValueError('Labels and probabilities must be nonempty and equally sized')
    if any(y not in (0, 1) for y in labels):
        raise ValueError('Labels must be 0 or 1')
    if not 0 <= threshold <= 1 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError('Probabilities and threshold must be in [0, 1]')
    predictions = [int(p > threshold) for p in probabilities]
    tp = sum(y == p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    ratio = lambda a, b: a / b if b else 0.0
    return dict(threshold=threshold, N=len(labels), TP=tp, TN=tn, FP=fp, FN=fn,
                Accuracy=(tp + tn) / len(labels), Sensitivity=ratio(tp, tp + fn),
                Specificity=ratio(tn, tn + fp), Precision=ratio(tp, tp + fp),
                F1=ratio(2 * tp, 2 * tp + fp + fn),
                MCC=ratio(tp * tn - fp * fn, math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
                AUROC=auroc(labels, probabilities))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.50)
    args = parser.parse_args()
    # This row was selected using Validation Accuracy, before inspecting Test scores.
    selected = [r for r in read_csv(args.result_dir / 'top_measure.csv')
                if r[''].startswith('max_') and r[''].endswith('_valid')]
    if len(selected) != 1:
        raise ValueError('Expected one Validation-selected configuration')
    k = selected[0][''].split('_')[1]
    output = args.result_dir / f'top{k}'
    rows = read_csv(output / 'test_predictions.csv')
    reference = read_csv(args.test)
    if [(r['seq'], int(float(r['label']))) for r in rows] != [(r['seq'], int(r['label'])) for r in reference]:
        raise ValueError('Test sequence/label order differs from the supplied Test partition')
    scores = metrics([int(float(r['label'])) for r in rows],
                     [float(r['probability']) for r in rows], args.threshold)
    scores['Validation_selected_input_count'] = int(k)
    (output / 'test_metrics_fixed_threshold.json').write_text(json.dumps(scores, indent=2) + '\n')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
