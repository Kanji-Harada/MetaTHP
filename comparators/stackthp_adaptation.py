#!/usr/bin/env python3
"""StackTHP public-code adaptation for main. --check-only NEVER fits models.

Sources: https://github.com/Ashikur562/StackTHP (notebook cells 20/89)
AAC/PAAC: https://github.com/Superzchen/iLearnPlus/blob/main/util/FileProcessing.py
PAAC lambda=2 inferred from the public notebook's 22 PAAC columns; weight=0.05.
This is a controlled re-evaluation, not a reproduction of the paper's scores.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read_data(path, txt=False):
    import pandas as pd
    kwargs = dict(header=None, names=['sequence', 'label']) if txt else {}
    f = pd.read_csv(path, skipinitialspace=True, **kwargs).rename(columns={'seq': 'sequence'})
    f = f[['sequence', 'label']].copy()
    f.sequence = f.sequence.str.strip().str.upper()
    if not f.label.isin([0, 1]).all() or not f.sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all():
        raise ValueError(f'Invalid sequence/label in {path}')
    f.label = f.label.astype(int)
    if f.sequence.duplicated().any():
        raise ValueError(f'Duplicate sequence in {path}')
    return f


def encode(sequences, properties, lag=2, weight=0.05):
    """Match iLearnPlus: AAC fractions; PAAC uses counts and property-mean theta."""
    import numpy as np
    lines = Path(properties).read_text().splitlines()
    aa = lines[0].split()[1:]
    values = np.array([[float(v) for v in line.split()[1:]] for line in lines[1:] if line.strip()])
    values = (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True)
    lookup = {a: i for i, a in enumerate(aa)}
    rows = []
    for seq in sequences:
        if len(seq) <= lag:
            raise ValueError('Sequence length must exceed PAAC lambda')
        count = Counter(seq)
        x = values[:, [lookup[a] for a in seq]]
        theta = np.array([np.mean((x[:, :-n] - x[:, n:]) ** 2) for n in range(1, lag + 1)])
        denominator = 1 + weight * theta.sum()
        rows.append([count[a] / len(seq) for a in 'ACDEFGHIKLMNPQRSTVWY'] +
                    [count[a] / denominator for a in aa] + list(weight * theta / denominator))
    result = np.array(rows)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite features')
    return result


def make_model(seed, jobs):
    from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                                  ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    rf = lambda: RandomForestClassifier(max_depth=12, n_estimators=177, random_state=seed, n_jobs=jobs)
    base = [('RF', rf()),
            ('AdaBoost', AdaBoostClassifier(estimator=rf(), n_estimators=550, random_state=seed)),
            ('ETC', ExtraTreesClassifier(max_depth=17, n_estimators=160, random_state=seed, n_jobs=jobs)),
            ('HGB', HistGradientBoostingClassifier(l2_regularization=0.001, max_bins=60,
                        max_depth=12, max_leaf_nodes=19, random_state=seed))]
    return StackingClassifier(estimators=base,
        final_estimator=LogisticRegression(max_iter=1000, random_state=seed),
        passthrough=True, stack_method='predict_proba', n_jobs=1,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))


def metrics(y, probability):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix)
    pred = probability > 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(Accuracy=float(accuracy_score(y, pred)), Sensitivity=float(recall_score(y, pred, zero_division=0)),
                Specificity=float(tn / (tn + fp)), Precision=float(precision_score(y, pred, zero_division=0)),
                F1=float(f1_score(y, pred, zero_division=0)), MCC=float(matthews_corrcoef(y, pred)),
                AUROC=float(roc_auc_score(y, probability)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Validate data/features only; no fit calls')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold-dir', type=Path, default=ROOT / 'data/dataset/cross_val')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    os.environ['OMP_NUM_THREADS'] = str(args.jobs)
    os.environ['MKL_NUM_THREADS'] = str(args.jobs)
    import numpy as np
    import pandas as pd
    import sklearn
    import joblib
    from threadpoolctl import threadpool_limits
    paths = {s: ROOT / f'data/main/{s}.csv' for s in ('train', 'test')}
    train, test = (read_data(paths[s]) for s in ('train', 'test'))
    if len(train) != 976 or len(test) != 326 or set(train.sequence) & set(test.sequence):
        raise ValueError('Expected disjoint main split: 976 train, 326 test')
    source_hashes = {str(p): digest(p) for p in paths.values()}
    lookup = {s: i for i, s in enumerate(train.sequence)}
    splits, seen = [], []
    for fold in range(1, 6):
        parts = []
        for split in ('train', 'val'):
            p = args.fold_dir / str(fold) / f'cv_{split}_{fold}.csv'
            f = read_data(p)
            indices = np.array([lookup[s] for s in f.sequence])
            if not np.array_equal(train.iloc[indices].label.to_numpy(), f.label.to_numpy()):
                raise ValueError(f'Fold labels differ: {p}')
            parts.append(indices)
            source_hashes[str(p)] = digest(p)
        a, b = parts
        if set(a) & set(b) or set(a) | set(b) != set(range(len(train))):
            raise ValueError('Invalid fold partition')
        splits.append((a, b)); seen.extend(b.tolist())
    if sorted(seen) != list(range(len(train))):
        raise ValueError('Validation coverage must be exactly once')
    props = ROOT / 'program/ml/PAAC.txt'
    source_hashes[str(props)] = digest(props)
    x, xt = (encode(f.sequence, props) for f in (train, test))
    print(f'Input OK: train={len(train)}, test={len(test)}, features={x.shape[1]}, shared folds=5, overlap=0', flush=True)
    if args.check_only:
        print('CHECK ONLY: no model training performed.', flush=True)
        return
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S')
    out = (args.out or ROOT / f'data/result_StackTHP_main/{stamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = dict(dataset='main', seed=args.seed, jobs=args.jobs,
                  sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                  source_sha256=source_hashes, runner_sha256=digest(__file__),
                  feature_definition='iLearnPlus AAC + PAAC (counts), lambda=2, w=0.05, 42 dimensions',
                  passthrough=True, outer_folds='shared MetaTHP/MAPLE', inner_folds='5-fold stratified shuffle',
                  threshold=0.5, final_prediction='mean of five outer-fold model probabilities',
                  note='Public-code adaptation: fixed seeds, shared outer folds, shuffled inner folds, LR max_iter=1000. Not paper score reproduction.')
    save_json(out / 'config.json', config)
    (out / 'runner.py').write_text(Path(__file__).read_text())
    train.to_csv(out / 'train.csv', index=False); test.to_csv(out / 'test.csv', index=False)
    np.savez_compressed(out / 'features.npz', train=x, test=xt)
    oof = np.zeros(len(train))
    val_metrics = []
    # Fixed parameters: outer validation/Test labels do not select configurations.
    with threadpool_limits(limits=args.jobs):
        for fold, (a, b) in enumerate(splits, 1):
            folder = out / f'fold_{fold}'; folder.mkdir()
            train.iloc[a].to_csv(folder / 'train.csv', index=False)
            train.iloc[b].to_csv(folder / 'val.csv', index=False)
            print(f'[{fold}/5] fitting StackTHP; train={len(a)}, val={len(b)} ...', flush=True)
            model = make_model(args.seed + fold - 1, args.jobs)
            model.fit(x[a], train.label.to_numpy()[a])
            oof[b] = model.predict_proba(x[b])[:, 1]
            prediction = train.iloc[b].copy(); prediction['probability'] = oof[b]
            prediction.to_csv(folder / 'validation_predictions.csv', index=False)
            row = dict(fold=fold, **metrics(train.label.to_numpy()[b], oof[b]))
            val_metrics.append(row)
            joblib.dump(model, folder / 'model.joblib', compress=3)
            save_json(folder / 'validation_metrics.json', row)
            del model
            print(f'[{fold}/5] saved model and validation predictions', flush=True)
        probabilities = []
        for fold in range(1, 6):
            folder = out / f'fold_{fold}'
            model = joblib.load(folder / 'model.joblib')
            prob = model.predict_proba(xt)[:, 1]; probabilities.append(prob)
            prediction = test.copy(); prediction['probability'] = prob
            prediction.to_csv(folder / 'test_predictions.csv', index=False)
            del model
    prediction = test.copy(); prediction['probability'] = np.mean(probabilities, axis=0)
    prediction['prediction'] = (prediction.probability > 0.5).astype(int)
    prediction.to_csv(out / 'test_ensemble_predictions.csv', index=False)
    summary = metrics(test.label.to_numpy(), prediction.probability.to_numpy())
    save_json(out / 'test_ensemble_metrics.json', summary)
    pd.DataFrame([summary]).to_csv(out / 'test_metrics.csv', index=False)
    validation = train.copy(); validation['probability'] = oof
    validation.to_csv(out / 'oof_predictions.csv', index=False)
    pd.DataFrame(val_metrics).to_csv(out / 'validation_fold_metrics.csv', index=False)
    save_json(out / 'summary.json', dict(test=summary, oof=metrics(train.label.to_numpy(), oof)))
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
