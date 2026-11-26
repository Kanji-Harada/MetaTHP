#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import argparse
import os


def import_txt(filename):
    data = pd.read_csv(filename, header=None, names=['seq', 'label'], skipinitialspace=True)
    if str(data.iloc[0]['seq']) == 'seq':
        data = data.iloc[1:].reset_index(drop=True)
    data['label'] = data['label'].astype(int)
    return data

def output_csv_pandas(filename, data):
    data.to_csv(filename, index = None)


def split_training_data(training_data, kfold):
    groups = training_data['seq'].astype(str).str.rstrip('X')
    splitter = StratifiedGroupKFold(n_splits=kfold, shuffle=True, random_state=42)
    return splitter.split(training_data, training_data['label'], groups=groups)


def output_cross_validation_files(training_data, out_path, kfold):
    count = 0
    for train_index, val_index in split_training_data(training_data, kfold):
        count += 1
        fold_dir = os.path.join(out_path, "cross_val", str(count))
        os.makedirs(fold_dir, exist_ok=True)
        output_csv_pandas(
            os.path.join(fold_dir, f"cv_train_{count}.csv"),
            training_data.loc[train_index, :].reset_index(drop=True)
        )
        output_csv_pandas(
            os.path.join(fold_dir, f"cv_val_{count}.csv"),
            training_data.loc[val_index, :].reset_index(drop=True)
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i1', '--infile1', help='file')
    parser.add_argument('-dp', '--datapath', help='path')
    parser.add_argument('-fold', '--kfold', help='value')

    args = parser.parse_args()
    train_file = args.infile1
    out_path = args.datapath
    kfold = int(args.kfold)

    training_data = import_txt(train_file)
    print(training_data)
    output_cross_validation_files(training_data, out_path, kfold)
