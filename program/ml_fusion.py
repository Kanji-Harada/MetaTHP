#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import pickle
import pandas as pd
import numpy as np
import time
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
import xgboost as xgb
import lightgbm as lgb
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score
from valid_metrices import *
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.simplefilter("ignore", FutureWarning)
from pathlib import Path


measure_column =['Thre','Rec','Spe','Pre','Acc','MCC','F1','AUC','PRAUC'] 


def resolve_encoding_path(base_path, encode_method):
    return Path(base_path) / encode_method


def make_seq_label_keys(data):
    seq = data['seq'].astype(str).str.rstrip('X')
    label = data['label'].astype(float).astype(str)
    base_key = seq + '__label' + label
    return base_key + '__occ' + base_key.groupby(base_key).cumcount().astype(str)


def read_cv_val_reference(kfold):
    ref_file = Path("../data/dataset/cross_val") / str(kfold) / f"cv_val_{kfold}.csv"
    ref_data = pd.read_csv(ref_file)
    ref_data = ref_data[['seq', 'label']].copy()
    ref_data['seq'] = ref_data['seq'].astype(str).str.rstrip('X')
    ref_data['_seq_key'] = make_seq_label_keys(ref_data)
    return ref_data, ref_file


def combine_model(train_data, valid_data, test_data, data_path, out_path, kfold, ml_list_label, combination, meta_class):  
    # ml_list_label: ML-encoding score,...., label
    prediction_result_cv = []
    prediction_result_test = []
    
    train_y, train_X = train_data[:,-1], train_data[:,:-1]
    valid_y, valid_X = valid_data[:,-1], valid_data[:,:-1]
    
    # option # train and valid data combined
    #valid_y = np.concatenate([train_data[:,-1], valid_data[:,-1]]) 
    #valid_X = np.concatenate([train_data[:,:-1], valid_data[:,:-1]])
    
    test_y, test_X = test_data[:,-1], test_data[:,:-1]

    train_result = np.zeros((len(train_y), 2))
    train_result[:, 1] = train_y            
    cv_result = np.zeros((len(valid_y), 2))
    cv_result[:, 1] = valid_y
    test_result = np.zeros((len(test_y), 2))
    test_result[:,1] = test_y   #score:one of two, label
       
    if meta_class == 'RF':
        #model = RandomForestClassifier(max_depth=4, random_state=0, n_estimators=100)
        model = RandomForestClassifier(random_state=42)
        clf = model.fit(train_X, train_y)
        
    elif meta_class == 'NB':
        model = GaussianNB()
        clf = model.fit(train_X, train_y)
        
    elif meta_class == 'KN':
        model = KNeighborsClassifier()
        clf = model.fit(train_X, train_y)
    
    #elif machine_method == 'LR':
        # scaler = StandardScaler()
        # train_X_scaled = scaler.fit_transform(train_X)
        # model = LogisticRegression(random_state=42, solver='newton-cg', max_iter=3000)
        # clf = model.fit(train_X_scaled, train_y) 

    elif meta_class == 'LR':
        #model = LogisticRegression(random_state=42, max_iter=1000)
        # L2正則化（Ridge）を追加して過学習を防ぐ
        # Cが小さいほど正則化が強い（デフォルト1.0 → 0.1に変更）
        model = LogisticRegression(
            random_state=42, 
            max_iter=1000, 
            C=0.1,  # L2正則化強度（過学習抑制）
            penalty='l2',
            solver='lbfgs'
        )
        clf = model.fit(train_X, train_y)                      
        os.makedirs('%s/%s/%s' % (data_path, out_path, kfold), exist_ok=True) # file output directory
        pickle.dump(clf, open('%s/%s/%s' % (data_path, out_path, kfold) + "/lr_model",'wb'))
        
    elif meta_class == 'SVM':    
        model = svm.SVC(probability=True)
        clf = model.fit(train_X, train_y)

    elif meta_class == 'XGB':
        xgb_train = xgb.DMatrix(train_X, train_y ) #feature_names= ml_list_label[:-1]
        xgb_eval  = xgb.DMatrix(valid_X , valid_y)
        params = {
        "learning_rate": 0.01,
        "max_depth": 3
        }
        clf = xgb.train(params, 
        xgb_train, evals=[(xgb_train, "train"), (xgb_eval, "validation")], 
        num_boost_round=100, early_stopping_rounds=20)
     
    elif meta_class == 'LGBM':
        lgb_train = lgb.Dataset(train_X , train_y)
        lgb_eval = lgb.Dataset(valid_X , valid_y, reference=lgb_train)
        params = {         
        'objective': 'binary',# 二値分類問題         
        'metric': 'auc',# AUC の最大化を目指す          
        'verbosity': -1,# Fatal の場合出力
        'random_state': 123,
        }
        clf = lgb.train(params, lgb_train, valid_sets=lgb_eval,
              #verbose_eval=50,  # 50イテレーション毎に学習結果出力
              num_boost_round=1000,  # 最大イテレーション回数指定
              #early_stopping_rounds=100
              callbacks=[lgb.early_stopping(stopping_rounds=100), lgb.log_evaluation(50)]
             ) 
    else:
        print('No learning method')
        exit()

    if meta_class == 'LGBM':
        #train_result[:, 0] = clf.predict(train_X, num_iteration=clf.best_iteration)        
        score = clf.predict(valid_X, num_iteration=clf.best_iteration)
        cv_result[:, 0] = score
    elif meta_class == 'XGB':  
        #train_result[:, 0] = clf.predict(xgb_train)
        score = clf.predict(xgb_eval)
        cv_result[:, 0] = score
    else :
        #train_result[:, 0] = clf.predict_proba(train_X)[:,1]
        score = clf.predict_proba(valid_X)
        cv_result[:, 0] = score[:,1]
            
    #independent test
    if len(test_y) != 0:
        if meta_class == 'LGBM':
            test_result[:, 0] = clf.predict(test_X, num_iteration=clf.best_iteration)
        elif meta_class == 'XGB': 
            test_result[:, 0] = clf.predict(xgb.DMatrix(test_X))
        else:
            test_result[:, 0] = clf.predict_proba(test_X)[:,1]
     
    #CV
    cv_output = pd.DataFrame(cv_result,  columns=['prob', 'label'] )
    #cv_output.to_csv('%s/%s/%s/val_roc.csv' % (data_path, out_path, kfold))  
    df_valid = pd.DataFrame(valid_data, columns = ml_list_label)
    #df_valid.to_csv('%s/%s/%s/val_roc_com.csv' % (data_path, out_path, kfold))
    
    #independent test     
    test_output = pd.DataFrame(test_result,  columns=['prob', 'label'] )
    #test_output.to_csv('%s/%s/%s/test_roc.csv' % (data_path, out_path, kfold)) 
    df_test = pd.DataFrame(test_data, columns = ml_list_label)
    #df_test.to_csv('%s/%s/%s/test_roc_com.csv' % (data_path, out_path, kfold))
    
    valid_probs = cv_output['prob'].to_numpy()
    valid_labels = cv_output['label'].to_numpy()
    test_probs = test_output['prob'].to_numpy()
    test_labels = test_output['label'].to_numpy()
    #print(f'validation: prob label {valid_probs} {valid_labels} ')
    
    # metrics calculation
    th_, rec_, pre_, f1_, spe_, acc_, mcc_, auc_, pred_class, prauc_ = eval_metrics(valid_probs, valid_labels) 
    valid_matrices = th_, rec_, spe_, pre_,  acc_, mcc_, f1_, auc_, prauc_
    th_, rec_, pre_, f1_, spe_, acc_, mcc_, auc_, pred_class, prauc_ = th_eval_metrics(th_, test_probs, test_labels)
    test_matrices = th_, rec_, spe_, pre_,  acc_, mcc_, f1_, auc_, prauc_

    #print_results(valid_matrices, test_matrices) 
    #print(f'valid_matrices {valid_matrices}')  
    
    df  = pd.DataFrame([valid_matrices, test_matrices], index=['valid','test'], columns=measure_column)

    if meta_class == "LR":
        weight = [clf.intercept_[0]] + [ clf.coef_[0,i] for i in range(clf.coef_.shape[1]) ] #list
    elif meta_class == "RF":
        weight = clf.feature_importances_  # ndarray
    elif meta_class == "LGBM":
        weight = clf.feature_importance()  # ndarray
    elif meta_class == "XGB":
        weight = clf.get_fscore()  # ndarray
    else :
        weight = -1
        
    return df, weight


def fit_meta_classifier(
    train_X,
    train_y,
    meta_class,
    data_path=None,
    out_path=None,
    kfold=None,
    valid_X=None,
    valid_y=None,
    lr_penalty='l2',
    lr_c=0.1,
    lr_l1_ratio=0.5
):
    if meta_class == 'RF':
        # model = RandomForestClassifier(max_depth=4, random_state=0, n_estimators=100)
        model = RandomForestClassifier(random_state=42)
        clf = model.fit(train_X, train_y)

    elif meta_class == 'NB':
        model = GaussianNB()
        clf = model.fit(train_X, train_y)

    elif meta_class == 'KN':
        model = KNeighborsClassifier()
        clf = model.fit(train_X, train_y)

    elif meta_class == 'LR':
        # Old fixed behavior kept for immediate rollback:
        # model = LogisticRegression(
        #     random_state=42,
        #     max_iter=1000,
        #     C=0.1,
        #     penalty='l2',
        #     solver='lbfgs'
        # )
        if lr_penalty == 'elasticnet':
            model = LogisticRegression(
                random_state=42,
                max_iter=5000,
                C=lr_c,
                penalty='elasticnet',
                solver='saga',
                l1_ratio=lr_l1_ratio
            )
        elif lr_penalty == 'l1':
            model = LogisticRegression(
                random_state=42,
                max_iter=5000,
                C=lr_c,
                penalty='l1',
                solver='liblinear'
            )
        elif lr_penalty == 'l2':
            model = LogisticRegression(
                random_state=42,
                max_iter=1000,
                C=lr_c,
                penalty='l2',
                solver='lbfgs'
            )
        else:
            raise ValueError(f"Unsupported LR penalty: {lr_penalty}")
        clf = model.fit(train_X, train_y)
        if data_path is not None and out_path is not None and kfold is not None:
            os.makedirs('%s/%s/%s' % (data_path, out_path, kfold), exist_ok=True)
            pickle.dump(clf, open('%s/%s/%s' % (data_path, out_path, kfold) + "/lr_model", 'wb'))

    elif meta_class == 'SVM':
        model = svm.SVC(probability=True)
        clf = model.fit(train_X, train_y)

    elif meta_class == 'XGB':
        xgb_train = xgb.DMatrix(train_X, train_y)
        params = {
            "learning_rate": 0.01,
            "max_depth": 3
        }
        if valid_X is None or valid_y is None:
            clf = xgb.train(params, xgb_train, num_boost_round=100)
        else:
            xgb_eval = xgb.DMatrix(valid_X, valid_y)
            clf = xgb.train(
                params,
                xgb_train,
                evals=[(xgb_train, "train"), (xgb_eval, "validation")],
                num_boost_round=100,
                early_stopping_rounds=20
            )

    elif meta_class == 'LGBM':
        lgb_train = lgb.Dataset(train_X, train_y)
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'verbosity': -1,
            'random_state': 123,
        }
        if valid_X is None or valid_y is None:
            clf = lgb.train(params, lgb_train, num_boost_round=1000)
        else:
            lgb_eval = lgb.Dataset(valid_X, valid_y, reference=lgb_train)
            clf = lgb.train(
                params,
                lgb_train,
                valid_sets=lgb_eval,
                num_boost_round=1000,
                callbacks=[lgb.early_stopping(stopping_rounds=100), lgb.log_evaluation(50)]
            )
    else:
        print('No learning method')
        exit()

    return clf


def predict_meta_classifier(clf, meta_class, X):
    if meta_class == 'LGBM':
        best_iteration = getattr(clf, 'best_iteration', None)
        if best_iteration:
            return clf.predict(X, num_iteration=best_iteration)
        return clf.predict(X)
    if meta_class == 'XGB':
        return clf.predict(xgb.DMatrix(X))
    return clf.predict_proba(X)[:, 1]


def meta_classifier_weight(clf, meta_class):
    if meta_class == "LR":
        return [clf.intercept_[0]] + [clf.coef_[0, i] for i in range(clf.coef_.shape[1])]
    if meta_class == "RF":
        return clf.feature_importances_
    if meta_class == "LGBM":
        return clf.feature_importance()
    if meta_class == "XGB":
        return clf.get_fscore()
    return -1


def evaluate_stacking_predictions(valid_probs, valid_labels, test_probs, test_labels, test_threshold=0.50):
    th_, rec_, pre_, f1_, spe_, acc_, mcc_, auc_, pred_class, prauc_ = eval_metrics(valid_probs, valid_labels)
    valid_matrices = th_, rec_, spe_, pre_, acc_, mcc_, f1_, auc_, prauc_

    th_, rec_, pre_, f1_, spe_, acc_, mcc_, auc_, pred_class, prauc_ = th_eval_metrics(test_threshold, test_probs, test_labels)
    test_matrices = th_, rec_, spe_, pre_, acc_, mcc_, f1_, auc_, prauc_

    return pd.DataFrame([valid_matrices, test_matrices], index=['valid', 'test'], columns=measure_column)


def read_stacked_data(kfold, data_path, combination, datype):
    if datype not in {'val', 'test'}:
        raise ValueError(
            f"Unsupported stacking data type '{datype}'. "
            "Use out-of-fold val_roc.csv for meta-training and test_roc.csv for independent testing."
        )
    if not combination:
        raise ValueError("No base models were provided for stacking")

    feature_columns = []
    labels = None
    sequences = None

    if datype == 'val':
        ref_data, ref_file = read_cv_val_reference(kfold)
        labels = ref_data['label'].to_numpy(dtype=float)
        sequences = ref_data['_seq_key'].to_numpy()
    else:
        ref_file = None

    for comb in combination:
        machine = comb[0]
        fea = comb[1]  # encoding
        resolved_base_path = resolve_encoding_path(Path(data_path) / machine, fea)
        fea_file = resolved_base_path / str(kfold) / f"{datype}_roc.csv"
        fea_data = pd.read_csv(fea_file)

        if not {'prob', 'label'}.issubset(fea_data.columns):
            raise ValueError(f"Missing prob/label columns in {fea_file}")

        if labels is not None and len(fea_data) != len(labels):
            raise ValueError(
                f"Row count mismatch in {fea_file}: got {len(fea_data)} rows, "
                f"expected {len(labels)} rows from {ref_file}. Regenerate this base model output."
            )

        has_seq = 'seq' in fea_data.columns
        # Some old DL outputs do not have seq columns. Keep them usable by row order,
        # while newer seq-aware outputs are aligned by sequence occurrence when possible.
        if has_seq:
            fea_data = fea_data[['seq', 'prob', 'label']].copy()
            # Old behavior kept for reference:
            # Existing MetaTHP data intentionally retains duplicate sequences for baseline comparability.
            # Align stacking inputs by unpadded sequence plus occurrence number instead of requiring unique seq.
            # fea_data['seq'] = fea_data['seq'].astype(str).str.rstrip('X')
            # fea_data['_seq_key'] = fea_data['seq'] + '__occ' + fea_data.groupby('seq').cumcount().astype(str)
            fea_data['seq'] = fea_data['seq'].astype(str).str.rstrip('X')
            fea_data['_seq_key'] = make_seq_label_keys(fea_data)

            if sequences is None:
                sequences = fea_data['_seq_key'].to_numpy()
            else:
                # Old behavior kept for reference:
                # elif not np.array_equal(labels, current_labels):
                #     raise ValueError(f"Label order mismatch in {fea_file}")
                fea_data = fea_data.set_index('_seq_key').reindex(sequences).reset_index()
                if fea_data['prob'].isna().any() or fea_data['label'].isna().any():
                    raise ValueError(
                        f"Missing seq/label occurrences while aligning {fea_file}. "
                        "Regenerate this base model output from the current cv_val files."
                    )

        current_labels = fea_data['label'].to_numpy(dtype=float)
        if labels is None:
            labels = current_labels
        elif not np.array_equal(labels, current_labels):
            if sequences is None:
                raise ValueError(
                    f"Label order mismatch in {fea_file}. "
                    "Regenerate *_roc.csv with seq columns or disable shuffled validation output."
                )
            raise ValueError(
                f"Label mismatch after alignment in {fea_file}. "
                "Regenerate this base model output from the current cross-validation split."
            )

        feature_columns.append(fea_data['prob'].to_numpy())

    return np.column_stack(feature_columns + [labels])


def stacked_feature_names(combination):
    return [machine + '-' + encode for machine, encode in combination]


def read_cv_train_sequence_set(kfold):
    train_file = Path("../data/dataset/cross_val") / str(kfold) / f"cv_train_{kfold}.csv"
    train_data = pd.read_csv(train_file, usecols=['seq'])
    return set(train_data['seq'].astype(str).str.rstrip('X'))


def validate_cv_sequence_disjointness(all_folds):
    overlapping_folds = []
    for fold in all_folds:
        train_sequences = read_cv_train_sequence_set(fold)
        val_data, val_file = read_cv_val_reference(fold)
        val_sequences = set(val_data['seq'].astype(str).str.rstrip('X'))
        overlap_count = len(train_sequences & val_sequences)
        if overlap_count:
            overlapping_folds.append((fold, overlap_count, val_file))

    if overlapping_folds:
        details = ", ".join(
            f"fold {fold}: {overlap_count} overlapping sequences" for fold, overlap_count, _ in overlapping_folds
        )
        raise ValueError(
            "CV split is not sequence-disjoint, so stacking validation will be optimistic "
            f"({details}). Regenerate data/dataset/cross_val with train_division_1.py, "
            "then rerun all base models before ml_fusion.py."
        )


def read_all_cv_train_sequence_set(all_folds):
    train_sequences = set()
    for fold in all_folds:
        train_sequences.update(read_cv_train_sequence_set(fold))
    return train_sequences


def find_independent_test_reference(species):
    candidates = sorted(Path("../data/dataset/independent_test").glob(f"*/{species}_independent_test.csv"))
    if candidates:
        return candidates[0]
    return None


def read_test_reference(test_reference_file):
    test_reference = pd.read_csv(test_reference_file, usecols=['seq', 'label'])
    test_reference['seq'] = test_reference['seq'].astype(str).str.rstrip('X')
    return test_reference


def read_stacked_frame(kfold, data_path, combination, datype, test_reference_file=None):
    data = read_stacked_data(kfold, data_path, combination, datype)
    feature_names = stacked_feature_names(combination)
    frame = pd.DataFrame(data, columns=feature_names + ['label'])

    if datype == 'val':
        ref_data, _ = read_cv_val_reference(kfold)
        frame.insert(0, 'seq', ref_data['seq'].to_numpy())
    elif datype == 'test' and test_reference_file is not None:
        ref_data = read_test_reference(test_reference_file)
        if len(ref_data) != len(frame):
            raise ValueError(
                f"Row count mismatch in test reference {test_reference_file}: "
                f"got {len(ref_data)} rows, expected {len(frame)} rows from test_roc.csv"
            )
        if not np.array_equal(ref_data['label'].to_numpy(dtype=float), frame['label'].to_numpy(dtype=float)):
            raise ValueError(
                f"Label order mismatch between {test_reference_file} and test_roc.csv. "
                "Regenerate base model test outputs from the same independent test file."
            )
        frame.insert(0, 'seq', ref_data['seq'].to_numpy())

    return frame


def leakage_free_stacked_frame(kfold, data_path, combination):
    frame = read_stacked_frame(kfold, data_path, combination, 'val')
    train_sequences = read_cv_train_sequence_set(kfold)
    return frame[~frame['seq'].isin(train_sequences)].copy()


def leakage_free_oof_frame(all_folds, data_path, combination):
    frames = []
    for fold in all_folds:
        # Old behavior kept for reference:
        # frames.append(fold_frame)
        # Remove validation rows whose sequence was present in the base-model training
        # fold. These rows are not honest OOF examples for sequence-level evaluation.
        frames.append(leakage_free_stacked_frame(fold, data_path, combination))
    frame = pd.concat(frames, axis=0, ignore_index=True)
    if frame.empty:
        raise ValueError("No leakage-free OOF rows remain for meta-classifier training")
    return frame


def select_top_features_by_auc(frame, feature_names, top_number):
    if top_number is None or top_number >= len(feature_names):
        return list(feature_names)

    y = frame['label'].to_numpy(dtype=float)
    scored_features = []
    for feature in feature_names:
        values = frame[feature].to_numpy(dtype=float)
        try:
            score = roc_auc_score(y, values)
        except ValueError:
            score = 0.5
        # Reverse-oriented probabilities still carry signal for a meta-classifier.
        scored_features.append((max(score, 1.0 - score), feature))

    scored_features.sort(key=lambda item: item[0], reverse=True)
    return [feature for _, feature in scored_features[:top_number]]


def build_oof_data(all_folds, data_path, combination):
    return np.concatenate(
        [read_stacked_data(fold, data_path, combination, 'val') for fold in all_folds],
        axis=0
    )


def build_mean_test_data(all_folds, data_path, combination):
    test_frame = build_mean_test_frame(all_folds, data_path, combination)
    if 'seq' in test_frame.columns:
        test_frame = test_frame.drop(columns='seq')
    return test_frame.to_numpy()


def build_mean_test_frame(all_folds, data_path, combination, test_reference_file=None):
    feature_names = stacked_feature_names(combination)
    test_folds = [
        read_stacked_frame(fold, data_path, combination, 'test', test_reference_file=test_reference_file)
        for fold in all_folds
    ]
    labels = test_folds[0]['label'].to_numpy(dtype=float)
    sequences = test_folds[0]['seq'].to_numpy() if 'seq' in test_folds[0].columns else None

    for fold_data in test_folds[1:]:
        if not np.array_equal(labels, fold_data['label'].to_numpy(dtype=float)):
            raise ValueError("Label order mismatch across test folds")
        if sequences is not None and not np.array_equal(sequences, fold_data['seq'].to_numpy()):
            raise ValueError("Sequence order mismatch across test folds")

    mean_features = np.mean([fold_data[feature_names].to_numpy(dtype=float) for fold_data in test_folds], axis=0)
    test_frame = pd.DataFrame(mean_features, columns=feature_names)
    if sequences is not None:
        test_frame.insert(0, 'seq', sequences)
    test_frame['label'] = labels
    return test_frame


def leakage_free_test_frame(all_folds, test_frame):
    if 'seq' not in test_frame.columns:
        return test_frame

    train_sequences = read_all_cv_train_sequence_set(all_folds)
    before = len(test_frame)
    test_frame = test_frame[~test_frame['seq'].isin(train_sequences)].copy()
    removed = before - len(test_frame)
    if removed:
        print(f"exclude {removed} independent test rows whose sequence appears in CV training data")
    if test_frame.empty:
        raise ValueError("No leakage-free independent test rows remain")
    return test_frame


def train_test(
    all_folds,
    data_path,
    out_path,
    combination,
    ml_list_label,
    meta_class,
    top_number=None,
    test_reference_file=None,
    lr_penalty='l2',
    lr_c=0.1,
    lr_l1_ratio=0.5,
    test_threshold=0.50
):
    # Old behavior kept for reference: it trained the meta-classifier on all OOF
    # predictions and evaluated validation on the same rows, which inflated valid scores.
    # train_data = build_oof_data(all_folds, data_path, combination)
    # valid_data = train_data
    # test_data = build_mean_test_data(all_folds, data_path, combination)
    # df, weight = combine_model(train_data, valid_data, test_data, data_path, out_path, 'all', ml_list_label, combination, meta_class)

    output_dir = Path(data_path) / out_path
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_prediction_rows = []
    valid_probs_by_fold = []
    valid_labels_by_fold = []
    feature_names = stacked_feature_names(combination)
    for valid_fold in all_folds:
        train_folds = [fold for fold in all_folds if fold != valid_fold]
        # Old behavior kept for reference: meta-train rows could include the same
        # sequence as the meta-valid fold, and meta-valid rows could be sequences that
        # the base model had already seen in its own training fold.
        # train_data = np.concatenate(
        #     [read_stacked_data(fold, data_path, combination, 'val') for fold in train_folds],
        #     axis=0
        # )
        # valid_data = read_stacked_data(valid_fold, data_path, combination, 'val')
        # train_y, train_X = train_data[:, -1], train_data[:, :-1]
        # valid_y, valid_X = valid_data[:, -1], valid_data[:, :-1]

        train_frame = pd.concat(
            [leakage_free_stacked_frame(fold, data_path, combination) for fold in train_folds],
            axis=0,
            ignore_index=True
        )
        valid_frame = leakage_free_stacked_frame(valid_fold, data_path, combination)

        valid_sequences = set(valid_frame['seq'])
        train_frame = train_frame[~train_frame['seq'].isin(valid_sequences)].copy()
        if valid_frame.empty:
            raise ValueError(f"No leakage-free validation rows remain for fold {valid_fold}")
        if train_frame.empty:
            raise ValueError(f"No leakage-free meta-training rows remain for fold {valid_fold}")

        # Old behavior kept for reference: top_combination was selected outside this
        # fold using all OOF labels, so the held-out meta-valid fold influenced feature
        # selection. Select features from meta-train rows only.
        selected_feature_names = select_top_features_by_auc(train_frame, feature_names, top_number)
        if not selected_feature_names:
            raise ValueError(f"No meta-features selected for fold {valid_fold}")

        train_y = train_frame['label'].to_numpy(dtype=float)
        train_X = train_frame[selected_feature_names].to_numpy(dtype=float)
        valid_y = valid_frame['label'].to_numpy(dtype=float)
        valid_X = valid_frame[selected_feature_names].to_numpy(dtype=float)
        clf = fit_meta_classifier(
            train_X,
            train_y,
            meta_class,
            valid_X=valid_X,
            valid_y=valid_y,
            lr_penalty=lr_penalty,
            lr_c=lr_c,
            lr_l1_ratio=lr_l1_ratio,
            data_path=data_path,
            out_path=out_path,
            kfold=f'meta_fold_{valid_fold}'
        )
        fold_probs = predict_meta_classifier(clf, meta_class, valid_X)
        fold_dir = output_dir / f'meta_fold_{valid_fold}'
        fold_dir.mkdir(exist_ok=True)
        (fold_dir / 'selected_features.json').write_text(json.dumps(selected_feature_names, indent=2) + '\n')
        valid_prediction_rows.extend(dict(fold=valid_fold, seq=s, label=int(y), probability=float(p))
                                     for s, y, p in zip(valid_frame['seq'], valid_y, fold_probs))
        valid_probs_by_fold.append(fold_probs)
        valid_labels_by_fold.append(valid_y)

    valid_probs = np.concatenate(valid_probs_by_fold)
    valid_labels = np.concatenate(valid_labels_by_fold)

    # Old behavior kept for reference:
    # train_data = build_oof_data(all_folds, data_path, combination)
    train_frame = leakage_free_oof_frame(all_folds, data_path, combination)
    selected_feature_names = select_top_features_by_auc(train_frame, feature_names, top_number)
    if not selected_feature_names:
        raise ValueError("No meta-features selected for final meta-classifier")
    train_y = train_frame['label'].to_numpy(dtype=float)
    train_X = train_frame[selected_feature_names].to_numpy(dtype=float)
    test_frame = build_mean_test_frame(all_folds, data_path, combination, test_reference_file=test_reference_file)
    test_frame = leakage_free_test_frame(all_folds, test_frame)
    test_y = test_frame['label'].to_numpy(dtype=float)
    test_X = test_frame[selected_feature_names].to_numpy(dtype=float)

    final_clf = fit_meta_classifier(
        train_X,
        train_y,
        meta_class,
        data_path=data_path,
        out_path=out_path,
        kfold='all',
        lr_penalty=lr_penalty,
        lr_c=lr_c,
        lr_l1_ratio=lr_l1_ratio
    )
    test_probs = predict_meta_classifier(final_clf, meta_class, test_X)

    pd.DataFrame(valid_prediction_rows).to_csv(output_dir / 'meta_cv_predictions.csv', index=False)
    pd.DataFrame(dict(seq=test_frame['seq'], label=test_y, probability=test_probs)).to_csv(output_dir / 'test_predictions.csv', index=False)
    (output_dir / 'selected_features.json').write_text(json.dumps(selected_feature_names, indent=2) + '\n')
    df = evaluate_stacking_predictions(valid_probs, valid_labels, test_probs, test_y, test_threshold)
    weight = meta_classifier_weight(final_clf, meta_class)

    return df, weight, selected_feature_names

#SAAUC（AUCランキングに基づく単一特徴モデルの順次追加）
def ranking(measure_path, machine_method_1, encode_method_1, machine_method_2, encode_method_2, acc_threshold=0.85):
    model_measure_column = ['Machine','Encode','Threshold', 'Sensitivity', 'Specificity', 'Precision','Accuracy', 'MCC', 'F1', 'AUC', 'AUPRC']
    infile_name = ["val_measures.csv", "test_measures.csv" ]
    
    val_measure  = []
    # 第一グループの候補
    for machine_method in machine_method_1:
        for i, encode_method in enumerate(encode_method_1):
            infile_path = resolve_encoding_path(Path(measure_path) / machine_method, encode_method)
            infile1 = infile_path / infile_name[0]  # 検証用指標（val_measures.csv）
            # 最終行（平均値など）の指標をリストに追加
            val_measure.append([machine_method, encode_method] +
                               (pd.read_csv(infile1, index_col=0).iloc[-1].values.tolist()))
    # 第二グループの候補
    for machine_method in machine_method_2:
        for i, encode_method in enumerate(encode_method_2):
            infile_path = resolve_encoding_path(Path(measure_path) / machine_method, encode_method)
            infile1 = infile_path / infile_name[0]
            val_measure.append([machine_method, encode_method] +
                               (pd.read_csv(infile1, index_col=0).iloc[-1].values.tolist()))
    
    # Screen by the mean five-fold Validation Accuracy, as described in the manuscript.
    df_val_measure  = pd.DataFrame(data=val_measure, columns=model_measure_column)
    # Old behavior kept for immediate rollback:
    df_val_measure = df_val_measure[df_val_measure['Accuracy'] > acc_threshold]
    # if acc_threshold is not None:
    #     df_val_measure = df_val_measure[df_val_measure['Accuracy'] > acc_threshold]
    
    # AUC の値で降順にソート（高い順＝良いモデル順）
    df_val_measure_sort = df_val_measure.sort_values('AUC', ascending=False)
    
    # ランキング済みの組み合わせリストを作成
    val_measure = df_val_measure_sort.values.tolist()
    combination = []
    for line in val_measure:
        combination.append([line[0], line[1]])
        
    return combination


def is_stackable_combination(measure_path, machine, encode, kfold):
    for fold in range(1, kfold + 1):
        resolved_base_path = resolve_encoding_path(Path(measure_path) / machine, encode)
        fea_file = resolved_base_path / str(fold) / "val_roc.csv"
        ref_file = Path("../data/dataset/cross_val") / str(fold) / f"cv_val_{fold}.csv"

        if not fea_file.exists():
            return False, f"missing {fea_file}"

        fea_rows = len(pd.read_csv(fea_file, usecols=['label']))
        ref_rows = len(pd.read_csv(ref_file, usecols=['label']))
        if fea_rows != ref_rows:
            return False, f"{fea_file}: got {fea_rows} rows, expected {ref_rows} rows"

    return True, ""


def filter_stackable_ranked_combinations(combination, measure_path, kfold):
    filtered = []
    for machine, encode in combination:
        stackable, reason = is_stackable_combination(measure_path, machine, encode, kfold)
        if stackable:
            filtered.append([machine, encode])
        else:
            print(f"exclude incompatible base model from stacking: {machine}-{encode} ({reason})")
    return filtered


def _labels_match_cv_fold(fea_file, expected_file):
    fea_data = pd.read_csv(fea_file)
    expected = pd.read_csv(expected_file)

    if not {'prob', 'label'}.issubset(fea_data.columns):
        return False, "missing prob/label columns"

    expected_labels = expected['label'].to_numpy()
    if 'seq' not in fea_data.columns:
        if np.array_equal(fea_data['label'].to_numpy(), expected_labels):
            return True, ""
        return False, "label order mismatch and no seq column for realignment"

    expected = expected[['seq', 'label']].copy()
    expected['_seq_key'] = make_seq_label_keys(expected)

    fea_data = fea_data[['seq', 'label']].copy()
    fea_data['_seq_key'] = make_seq_label_keys(fea_data)
    aligned = fea_data.set_index('_seq_key').reindex(expected['_seq_key']).reset_index()

    if aligned['label'].isna().any():
        return False, "missing sequence occurrences after realignment"
    if not np.array_equal(aligned['label'].to_numpy(), expected_labels):
        return False, "label mismatch after sequence realignment"
    return True, ""


def filter_stackable_combinations(combination, data_path, kfold):
    filtered = []
    cv_path = Path("../data/dataset/cross_val")

    for machine, fea in combination:
        valid = True
        invalid_reason = ""
        for fold in range(1, kfold + 1):
            resolved_base_path = resolve_encoding_path(Path(data_path) / machine, fea)
            fea_file = resolved_base_path / str(fold) / "val_roc.csv"
            expected_file = cv_path / str(fold) / f"cv_val_{fold}.csv"

            if not fea_file.exists():
                valid = False
                invalid_reason = f"missing {fea_file}"
                break

            labels_match, reason = _labels_match_cv_fold(fea_file, expected_file)
            if not labels_match:
                valid = False
                invalid_reason = f"{fea_file}: {reason}"
                break

        if valid:
            filtered.append([machine, fea])
        else:
            print(f"skip non-stackable model: {machine}-{fea} ({invalid_reason})")

    return filtered


def plot_feature_importance(df_weight, meta_class, data_path, out_path):
    """
    特徴量の重要度を棒グラフでプロットし、保存および表示する関数。
    Parameters:
    - df_weight (pd.DataFrame): 特徴量の重要度を含むDataFrame。
    - meta_class (str): メタモデルの種類（例: 'LR', 'RF'）。
    - data_path (str): データの保存先ディレクトリパス。
    - out_path (str): 出力先ディレクトリパス。
    """
    # 'mean_weight' 列を抽出し、絶対値でソート
    weight_series = df_weight["mean_weight"].abs().sort_values(ascending=True)
    plt.figure(figsize=(16, 12))
    weight_series.plot(kind='barh')
    plt.title(f'{meta_class} Feature Importances')
    plt.xlabel('Importance')
    plt.ylabel('Features')
    plt.tight_layout()
    # プロットを保存
    save_path = os.path.join(data_path, out_path, f"{meta_class}_feature_importance.png")
    plt.savefig(save_path)
    print(f"Feature importance plot saved to {save_path}") 

if __name__ == '__main__':   

    parser = argparse.ArgumentParser()
    parser.add_argument('--machine_method_1', type=str, help='term')
    parser.add_argument('--encode_method_1', type=str, help='term')
    parser.add_argument('--machine_method_2', type=str, help='term')
    parser.add_argument('--encode_method_2', type=str, help='term')
    parser.add_argument('--total_num', type=int, help='term')
    parser.add_argument('--species', type=str, help='term')
    parser.add_argument('--meta', type=str, help='term')
    parser.add_argument('--prefix', type=str, help='term')
    parser.add_argument('--base_acc_threshold', type=float, default=0.85)
    parser.add_argument('--feature_selection', choices=['all', 'auc_top'], default='all')
    parser.add_argument('--lr_penalty', choices=['l1', 'l2', 'elasticnet'], default='l2')
    parser.add_argument('--lr_c', type=float, default=0.1)
    parser.add_argument('--lr_l1_ratio', type=float, default=0.5)
    parser.add_argument('--test_threshold', type=float, default=0.50)
    args = parser.parse_args()
    
    machine_method_1 = args.machine_method_1.strip().split()
    encode_method_1  = args.encode_method_1.strip().split()
    machine_method_2 = args.machine_method_2.strip().split()
    encode_method_2  = args.encode_method_2.strip().split() 
    meta_class = args.meta
    base_acc_threshold = args.base_acc_threshold
    feature_selection = args.feature_selection
    lr_penalty = args.lr_penalty
    lr_c = args.lr_c
    lr_l1_ratio = args.lr_l1_ratio
    
    species = args.species
    total_number  =  args.total_num
    prefix  =  args.prefix
    kfold=5
    data_path = "../data/result_%s" %species 
    all_folds = list(range(1, kfold+1))
    validate_cv_sequence_disjointness(all_folds)
    test_reference_file = find_independent_test_reference(species)
    if test_reference_file is not None:
        print(f"independent test reference: {test_reference_file}")
    df_all = pd.DataFrame(columns=measure_column) 
    
    # ML-encoding ranking list based on AUC
    # Ranking is conducted in AUC, we get all the combinations in the descending order of AUC.
    combination_rank = ranking(
        data_path,
        machine_method_1,
        encode_method_1,
        machine_method_2,
        encode_method_2,
        acc_threshold=base_acc_threshold
    ) #based on AUC
    
    # comb = []
    # total_number=len(combination_rank)
    # for i in range(total_number):  # delete LGBM-ESM2
    #     if combination_rank[i][0] == "LGBM" and combination_rank[i][1] == "ESM2" : #21
    #         pass
    #     #elif combination_rank[i][0] == "LGBM" and combination_rank[i][1] == "W2V_4_128_100_40_1 : #22
    #     #    pass                       
    #     elif combination_rank[i][0] == "LR" and combination_rank[i][1] == "ESM2" : #23
    #         pass  
    #     else:
    #         comb.append(combination_rank[i]) 
    # combination = comb
    
    # In evaluation-only runs, stale base-model outputs from older CV splits may still
    # exist under result_* directories. They cannot be safely stacked, so require
    # val_roc.csv to match each cv_val fold by sequence/label occurrence.
    combination = filter_stackable_combinations(combination_rank, data_path, kfold)

    requested_total_number = total_number if total_number is not None and total_number > 0 else len(combination)
    total_number = min(requested_total_number, len(combination))
    if total_number == 0:
        raise ValueError("No stackable base models remain. Regenerate base-model val_roc.csv files from the current CV split.")
    combination = combination[:total_number]
    # print(len(combination))
    #print(combination)
    
    # DataFrame initial ml_list definition         
    ml_list = [combination[i][0]+'-'+combination[i][1] for i in range(0, total_number)] 
    
    # New default: fit one regularized meta-classifier using every stackable feature.
    if feature_selection == 'all':
        top_numbers = [total_number]
    else:
        # Old AUC-top behavior retained for immediate rollback.
        # for top_number in range(total_number, 0, -1):
        top_numbers = range(total_number, 0, -1)

    for top_number in top_numbers:
        print(f'top_number: {top_number}')
        ml_list_label = ml_list + ['label']
        
        print(f'1 {ml_list}')
        # Old behavior kept for reference:
        # top_combination = []
        # for i in range(0, top_number):
        #     top_combination.append(ml_list[i].split('-'))
        top_combination = combination
      
        out_path ='%s_%s/top%s'%(prefix, meta_class, top_number)
        
        #print(top_combination)
        df_valid = pd.DataFrame(columns=measure_column) 
        df_test = pd.DataFrame(columns=measure_column)
            
        selected_top_number = None if feature_selection == 'all' else top_number
        df, weight, selected_features = train_test(
            all_folds,
            data_path,
            out_path,
            top_combination,
            ml_list_label,
            meta_class,
            top_number=selected_top_number,
            test_reference_file=test_reference_file,
            lr_penalty=lr_penalty,
            lr_c=lr_c,
            lr_l1_ratio=lr_l1_ratio,
            test_threshold=args.test_threshold
        )  # calculation weight or importance
        df_valid.loc["oof_valid"] = df.loc['valid']
        df_test.loc["mean_test"] = df.loc['test']  

        if meta_class == "LR":
            df_weight = pd.DataFrame(columns= ["intercept"] + selected_features)
        else :
            df_weight = pd.DataFrame(columns= selected_features)
        df_weight.loc["oof_weight"] = weight  #LR, RF
    
        # prediction performance of top X
        df_cat = pd.DataFrame(columns=measure_column)
        df_cat.loc["mean_valid"] = df_valid.mean() 
        df_cat.loc["sd_valid"] = df_valid.std(ddof=0)
        df_cat.loc["mean_test"] = df_test.mean()
        df_cat.loc["sd_test"] = df_test.std(ddof=0)
        df_cat.to_csv('%s/%s/average_measure.csv' %(data_path, out_path)) 
        
        # weight or importance contribution of each ML-encoding
        if meta_class == 'LR' :
            df_weight.loc["mean_weight"] = df_weight.abs().mean()  # Absolute coefficient
            df_weight.loc["sd_weight"] = df_weight.std(ddof=0)
            df_weight.to_csv('%s/%s/lr_weight.csv' %(data_path, out_path)) 
            coefficients = df_weight.loc["oof_weight"].drop(labels="intercept")
            selection = pd.DataFrame({
                "coefficient": coefficients,
                "abs_coefficient": coefficients.abs(),
                "selected": coefficients.abs() > 1e-8,
            }).sort_values("abs_coefficient", ascending=False)
            selection.to_csv('%s/%s/lr_feature_selection.csv' % (data_path, out_path))
            print(f"LR active features: {int(selection['selected'].sum())}/{len(selection)}")
            df_weight = df_weight.drop(columns="intercept").T
            df_weight.sort_values(ascending=False, by="mean_weight", inplace=True)  # Sort according to the importance.
            print(df_weight)
            plot_feature_importance(df_weight, meta_class, data_path, out_path)
        
        elif meta_class =='RF':
            df_weight.loc["mean_weight"] = df_weight.abs().mean()  # Absolute importance
            df_weight.loc["sd_weight"] = df_weight.std(ddof=0)
            df_weight.to_csv('%s/%s/rf_weight.csv' %(data_path, out_path))
            df_weight = df_weight.T      
            df_weight.sort_values(ascending=False, by="mean_weight", inplace=True)
            
        elif meta_class =='LGBM':
            df_weight.loc["mean_weight"] = df_weight.abs().mean()  # Absolute importance
            df_weight.loc["sd_weight"] = df_weight.std(ddof=0)
            df_weight.to_csv('%s/%s/lgbm_weight.csv' %(data_path, out_path))
            df_weight = df_weight.T      
            df_weight.sort_values(ascending=False, by="mean_weight", inplace=True)
            
        elif meta_class =='XGB':
            df_weight.loc["mean_weight"] = df_weight.abs().mean()  # Absolute importance
            df_weight.loc["sd_weight"] = df_weight.std(ddof=0)
            df_weight.to_csv('%s/%s/xgb_weight.csv' %(data_path, out_path))
            df_weight = df_weight.T      
            df_weight.sort_values(ascending=False, by="mean_weight", inplace=True)

        else :
            print("No meta classifier")
            exit()

        # Old behavior kept for reference:
        # Remove the method with the lowest weight or importance
        # del_feature = df_weight.index.tolist()[-1]
        # print(f"del_feature: {del_feature}")
        # ml_list.remove(del_feature)
        # print(f'2 {ml_list}')
        df_all.loc[str(top_number) + '_test'] = df_test.mean()  
        df_all.loc[str(top_number) + '_valid'] = df_valid.mean()
        
    df_all = df_all.iloc[::-1] #  reverse        
           
    # Select the best evaluated configuration by validation Accuracy.
    # Old positional behavior kept for immediate rollback:
    # maxAcc=-np.inf
    # maxStack=0
    # for i in range(int(df_all.shape[0]/2)):
    #     if df_all.iloc[2*i,4] > maxAcc:
    #         maxAcc=df_all.iloc[2*i,4]
    #         maxStack=i+1
    # df_all.loc['max_%s_valid'%maxStack] = df_all.iloc[2*maxStack-2, :]
    # df_all.loc['max_%s_test'%maxStack] = df_all.iloc[2*maxStack-1, :]
    valid_rows = df_all[df_all.index.astype(str).str.endswith('_valid')]
    best_valid_index = valid_rows['Acc'].idxmax()
    best_top = best_valid_index.rsplit('_', 1)[0]
    df_all.loc[f'max_{best_top}_valid'] = df_all.loc[f'{best_top}_valid']
    df_all.loc[f'max_{best_top}_test'] = df_all.loc[f'{best_top}_test']

    df_all.to_csv('%s/%s_%s/top_measure.csv' %(data_path, prefix, meta_class))   
    # print(df_all)                 
    # print(df_all.iloc[:,7])
