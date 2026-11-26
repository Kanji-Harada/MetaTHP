#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import argparse
import io
import pandas as pd
import numpy as np
import torch
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
import xgboost as xgb
import lightgbm as lgb
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from gensim.models import word2vec
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import r2_score,  mean_squared_error, mean_absolute_error
from encodingAA_23 import AAC, DPC, TPC, PAAC, EAAC, CKSAAP, CKSAAGP, GAAC, GDPC, GTPC, CTDC, CTDT, CTDD, CTriad, AAINDEX, BLOSUM62, ZSCALE
from sklearn.preprocessing import StandardScaler
from pickle import UnpicklingError
from pathlib import Path
import warnings
warnings.simplefilter("ignore", FutureWarning)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_pickle_with_torch_map_location(path):
    original_load_from_bytes = torch.storage._load_from_bytes
    try:
        torch.storage._load_from_bytes = lambda data: torch.load(io.BytesIO(data), map_location=device)
        with open(path, "rb") as f:
            return pickle.load(f)
    finally:
        torch.storage._load_from_bytes = original_load_from_bytes



def resolve_w2v_output_name(model_path, kmer, size, epochs, window, sg):
    stem = Path(model_path).stem.strip()
    if stem:
        return stem
    return f"W2V_{kmer}_{size}_{epochs}_{window}_{sg}"

def emb_seq_w2v(seq_mat, w2v_model, num, size):
    num_sample = len(seq_mat)
    seq_emb = []  
    for j in range(num_sample):
      seq=seq_mat[j]
      seq_w2v= []
      for i in range(len(seq) - num + 1):
        try:
            x = w2v_model.wv[seq[i:i+num]]
        except:
            x = np.zeros(size)
        seq_w2v.append(x)
      seq_w2v = np.array(seq_w2v, dtype=float)
      seq_emb.append(seq_w2v)
    seq_emb = np.array(seq_emb, dtype=float)
    seq_emb = seq_emb.reshape(num_sample,len(seq) - num + 1, -1) 
    seq_emb = seq_emb.reshape(num_sample,1,-1).squeeze()
    
    return seq_emb


def aa_dict_construction():
   AA = 'ARNDCQEGHILKMFPSTWYV'
   keys=[]
   vectors=[]
   for i, key in enumerate(AA) :
      base=np.zeros(21)
      keys.append(key)
      base[i]=1
      vectors.append(base)
   aa_dict = dict(zip(keys, vectors))
   aa_dict["X"] = np.zeros(21)
   return aa_dict
   
def emb_seq_OH(seq_mat, aa_dict, num):
   num_sample = len(seq_mat) 
   for j in range(num_sample):
      seq = seq_mat[j]
      if j == 0:
         seq_emb = np.array([np.array([aa_dict[seq[i + k]] for k in range(num)]).reshape([21 * num]) for i in range(len(seq) - num + 1)])
      else : 
         seq_enc = np.array([np.array([aa_dict[seq[i + k]] for k in range(num)]).reshape([21 * num]) for i in range(len(seq) - num + 1)])
         seq_emb = np.append(seq_emb, seq_enc, axis=0)
   seq_emb = seq_emb.reshape(num_sample, len(seq) - num + 1, -1)
   seq_emb = seq_emb.reshape(num_sample, 1, -1).squeeze() 
   return seq_emb

def emb_seq_ESM2(seq_mat, seq2esm2_dict):
    esm2_mat =[]
    for seq in seq_mat:
        # GPU上のテンソルをCPUに移動してからnumpyに変換
        esm2_mat.append(seq2esm2_dict[seq.replace('X','')].squeeze(0).cpu().numpy().copy().reshape(1,-1).squeeze())
    seq_emb = np.array(esm2_mat)
    return seq_emb

#dataset reading
def pad_input_csv(filename, seqwin, index_col = None):
    df1 = pd.read_csv(filename, delimiter=',',index_col = index_col)
    seq = df1.loc[:,'seq'].tolist()
    #data triming and padding
    for i in range(len(seq)):
       if len(seq[i]) > seqwin:
         seq[i]=seq[i][0:seqwin]
       seq[i] = seq[i].ljust(seqwin, 'X')
    for i in range(len(seq)):
       df1.loc[i,'seq'] = seq[i]   
    return df1
      
def pickle_save(path, data):
    with open(path, "wb") as f:
        pickle.dump(data, f)

def pickle_read(path):
    with open(path, "rb") as f:
        res = pickle.load(f)      
    return res
    
def pickle_dump(obj, path):
    with open(path, mode='wb') as f:
        pickle.dump(obj,f)

def pickle_load(path):
    with open(path, mode='rb') as f:
        data = pickle.load(f)
        return data    


#############################################################################################
if __name__=="__main__":
    start = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--intrain', help='Path')
    parser.add_argument('--intest', help='Path')
    parser.add_argument('--outpath', help='Path')
    parser.add_argument('--losstype', help='Path', default = "balanced", choices=["balanced", "imbalanced"])
    parser.add_argument('--w2vmodel', help='Path')
    parser.add_argument('--machine', help='Path')
    parser.add_argument('--encode', help='Path')
    parser.add_argument('--kfold', type=int, help='Path')
    parser.add_argument('--seqwin', type=int, help='Path')
    parser.add_argument('--kmer', type=int, default=1, help='Path')
    parser.add_argument('--size', type=int, help='Path')
    parser.add_argument('--epochs', type=int, help='Path')
    parser.add_argument('--sg', type=int, help='Path')
    parser.add_argument('--window', type=int, help='Path')
    parser.add_argument('--esm2', help='Path')

    path = parser.parse_args().intrain
    test_file = parser.parse_args().intest
    out_path_0 = parser.parse_args().outpath
    loss_type = parser.parse_args().losstype
    w2v_model = parser.parse_args().w2vmodel
    machine_method = parser.parse_args().machine
    encode_method = parser.parse_args().encode
    seq2esm2_dict_file = parser.parse_args().esm2
    
    kfold = parser.parse_args().kfold
    seqwin = parser.parse_args().seqwin
    kmer = parser.parse_args().kmer
    size = parser.parse_args().size
    epochs=parser.parse_args().epochs
    sg = parser.parse_args().sg
    window = parser.parse_args().window

    if encode_method == 'W2V':
        w2v_output_name = resolve_w2v_output_name(w2v_model, kmer, size, epochs, window, sg)
        w2v_model = word2vec.Word2Vec.load(w2v_model)
        os.makedirs(out_path_0 + '/' + machine_method + '/' + w2v_output_name, exist_ok=True)
        out_path =  out_path_0 + '/' + machine_method + '/' + w2v_output_name
    elif encode_method == 'OH':
        os.makedirs(out_path_0 + '/' + machine_method + '/' + encode_method, exist_ok=True)
        out_path =  out_path_0 + '/' + machine_method + '/' + encode_method
    elif encode_method == 'ESM2':
        torch.cuda.empty_cache()
        w2v_model = []
        # ESM2辞書はpickle.dumpで保存されているのでpickle.loadで読み込む
        seq2esm2_dict = load_pickle_with_torch_map_location(seq2esm2_dict_file)
    
        os.makedirs(out_path_0 + '/' + machine_method + '/' + encode_method, exist_ok=True)
        out_path =  out_path_0 + '/' + machine_method + '/' + encode_method

    else:
        os.makedirs(out_path_0 + '/' + machine_method + '/' + encode_method, exist_ok=True)
        out_path =  out_path_0 + '/' + machine_method + '/' + encode_method
            
    for i in range(1, kfold+1):
        os.makedirs(out_path + "/" + str(i) + "/data_model", exist_ok=True)
        modelname= "machine_model.sav"

        train_dataset = pad_input_csv(path + "/" + str(i) + "/cv_train_" + str(i) + ".csv", seqwin, index_col = None)
        val_dataset = pad_input_csv(path + "/" + str(i) + "/cv_val_" + str(i) + ".csv", seqwin, index_col = None)
        test_dataset = pad_input_csv(test_file, seqwin, index_col = None)

        train_seq = train_dataset['seq'].tolist()
        val_seq = val_dataset['seq'].tolist()
        test_seq = test_dataset['seq'].tolist()

        if encode_method == 'W2V':
            train_X = emb_seq_w2v(train_seq, w2v_model, kmer, size)
            valid_X = emb_seq_w2v(val_seq, w2v_model, kmer, size)       
            test_X = emb_seq_w2v(test_seq, w2v_model, kmer, size)
         
        elif encode_method == 'OH':
            aa_dict = aa_dict_construction()
            train_X = emb_seq_OH(train_seq, aa_dict, kmer)
            valid_X = emb_seq_OH(val_seq, aa_dict, kmer)
            test_X = emb_seq_OH(test_seq, aa_dict, kmer)
            
        elif encode_method == 'ESM2':
            train_X = emb_seq_ESM2(train_seq, seq2esm2_dict)
            valid_X = emb_seq_ESM2(val_seq, seq2esm2_dict)
            test_X = emb_seq_ESM2(test_seq, seq2esm2_dict) 

        else:
            myOrder = 'ARNDCQEGHILKMFPSTWYV' 
            kw = {'order': myOrder, 'type': 'Protein'}
            train_seq=train_dataset.values.tolist()
            val_seq  =val_dataset.values.tolist()
            test_seq =test_dataset.values.tolist()
         
            if encode_method == 'AAC':
                train_X = np.array(AAC(train_seq, **kw), dtype=float)
                valid_X = np.array(AAC(val_seq, **kw), dtype=float)
                test_X = np.array(AAC(test_seq, **kw), dtype=float)

            elif encode_method == 'TPC':
                train_X = np.array(TPC(train_seq, **kw), dtype=float)
                valid_X = np.array(TPC(val_seq, **kw), dtype=float)
                test_X = np.array(TPC(test_seq, **kw), dtype=float)

            elif encode_method == 'DPC':
                train_X = np.array(DPC(train_seq, **kw), dtype=float)
                valid_X = np.array(DPC(val_seq, **kw), dtype=float)
                test_X = np.array(DPC(test_seq, **kw), dtype=float)

            elif encode_method == 'EAAC':
                train_X = np.array(EAAC(train_seq,  **kw), dtype=float)
                valid_X = np.array(EAAC(val_seq, **kw), dtype=float)
                test_X = np.array(EAAC(test_seq, **kw), dtype=float)
                
            elif encode_method == 'CTriad':
                train_X = np.array(CTriad(train_seq, **kw), dtype=float)
                valid_X = np.array(CTriad(val_seq, **kw), dtype=float)
                test_X = np.array(CTriad(test_seq, **kw), dtype=float)

            elif encode_method == 'GAAC':
                train_X = np.array(GAAC(train_seq, **kw), dtype=float)
                valid_X = np.array(GAAC(val_seq, **kw), dtype=float)
                test_X = np.array(GAAC(test_seq, **kw), dtype=float)

            elif encode_method == 'GDPC':
                train_X = np.array(GDPC(train_seq, **kw), dtype=float)
                valid_X = np.array(GDPC(val_seq, **kw), dtype=float)
                test_X = np.array(GDPC(test_seq, **kw), dtype=float)

            elif encode_method == 'GTPC':
                train_X = np.array(GTPC(train_seq, **kw), dtype=float)
                valid_X = np.array(GTPC(val_seq, **kw), dtype=float)
                test_X = np.array(GTPC(test_seq, **kw), dtype=float)

            elif encode_method == 'CTDC':
                train_X = np.array(CTDC(train_seq, **kw), dtype=float)
                valid_X = np.array(CTDC(val_seq, **kw), dtype=float)
                test_X = np.array(CTDC(test_seq, **kw), dtype=float)
                
            elif encode_method == 'CTDD':
                train_X = np.array(CTDD(train_seq, **kw), dtype=float)
                valid_X = np.array(CTDD(val_seq, **kw), dtype=float)
                test_X = np.array(CTDD(test_seq, **kw), dtype=float)
                print(f"Train_X contains NaN: {np.isnan(train_X).any()}")
                print(f"Train_X contains Inf: {np.isinf(train_X).any()}")

            elif encode_method == 'CTDT':
                train_X = np.array(CTDT(train_seq, **kw), dtype=float)
                valid_X = np.array(CTDT(val_seq, **kw), dtype=float)
                test_X = np.array(CTDT(test_seq, **kw), dtype=float)
                
            elif encode_method == 'PAAC':
                train_X = np.array(PAAC(train_seq, **kw), dtype=float)
                valid_X = np.array(PAAC(val_seq, **kw), dtype=float)
                test_X = np.array(PAAC(test_seq, **kw), dtype=float)      

            elif encode_method == 'CKSAAP':
                train_X = np.array(CKSAAP(train_seq, **kw), dtype=float)
                valid_X = np.array(CKSAAP(val_seq, **kw), dtype=float)
                test_X = np.array(CKSAAP(test_seq, **kw), dtype=float)

            elif encode_method == 'CKSAAGP':
                train_X = np.array(CKSAAGP(train_seq, **kw), dtype=float)
                valid_X = np.array(CKSAAGP(val_seq, **kw), dtype=float)
                test_X = np.array(CKSAAGP(test_seq, **kw), dtype=float)
                
            elif encode_method == 'AAINDEX':
                train_X = np.array(AAINDEX(train_seq, **kw), dtype=float)
                valid_X = np.array(AAINDEX(val_seq, **kw), dtype=float)
                test_X = np.array(AAINDEX(test_seq, **kw), dtype=float)

            elif encode_method == 'BLOSUM62':
                train_X = np.array(BLOSUM62(train_seq, **kw), dtype=float)
                valid_X = np.array(BLOSUM62(val_seq, **kw), dtype=float)
                test_X = np.array(BLOSUM62(test_seq, **kw), dtype=float)

            elif encode_method == 'ZSCALE':
                train_X = np.array(ZSCALE(train_seq, **kw), dtype=float)
                valid_X = np.array(ZSCALE(val_seq, **kw), dtype=float)
                test_X = np.array(ZSCALE(test_seq, **kw), dtype=float)  

            else :
                pass
                print('no encode method')
                exit()
         
        train_y = train_dataset['label'].to_numpy()    
        valid_y = val_dataset['label'].to_numpy() 
        test_y = test_dataset['label'].to_numpy()

        train_result = np.zeros((len(train_y), 2))
        train_result[:, 1] = train_y            
        cv_result = np.zeros((len(valid_y), 2))
        cv_result[:, 1] = valid_y
        test_result = np.zeros((len(test_y), 2))
        test_result[:,1] = test_y   #score:one of two, label
     
        if machine_method == 'RF':
            #model = RandomForestClassifier(random_state=42)
            # 過学習抑制: max_features, min_samples_leafを調整
            model = RandomForestClassifier(
                random_state=42,
                max_features='sqrt',  # 各分割で使用する特徴数を制限
                min_samples_leaf=2,   # 葉ノードの最小サンプル数
                max_depth=None        # デフォルト（深さ制限なし）
            )
            clf = model.fit(train_X, train_y)
            
        elif machine_method == 'NB':
            model = GaussianNB()
            clf = model.fit(train_X, train_y)
            
        elif machine_method == 'KN':
            model = KNeighborsClassifier()
            clf = model.fit(train_X, train_y)

        elif machine_method == 'LR':
            # AAINDEX/BLOSUM62 are high-dimensional after seqwin=54.
            # Scale features and allow more lbfgs iterations to avoid convergence warnings.
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    random_state=42,
                    max_iter=5000,
                    C=0.1,  # 正則化強度
                    penalty='l2'
                )
            )
            clf = model.fit(train_X, train_y) 
            # scaler = StandardScaler()
            # train_X_scaled = scaler.fit_transform(train_X)
            # valid_X_scaled = scaler.transform(valid_X)
            # test_X_scaled  = scaler.transform(test_X)
            # if encode_method == 'CTDD':
            #     train_X_scaled = scaler.fit_transform(train_X)
            #     valid_X_scaled = scaler.transform(valid_X)
            #     test_X_scaled = scaler.transform(test_X)
            #     model = LogisticRegression(random_state=42, solver='lbfgs', max_iter=10000, class_weight='balanced')
            #     clf = model.fit(train_X_scaled, train_y) 
            # else :
            #     train_X_scaled = scaler.fit_transform(train_X)
            #     model = LogisticRegression(random_state=42, solver='newton-cg', max_iter=10000)
            #     clf = model.fit(train_X_scaled, train_y)                    
            
        elif machine_method == 'SVM':    
            model = svm.SVC(probability=True)
            clf = model.fit(train_X, train_y)

        elif machine_method == 'XGB':
            xgb_train = xgb.DMatrix(train_X, train_y)
            xgb_eval  = xgb.DMatrix(valid_X , valid_y)
            params = {
            "learning_rate": 0.01,
            "max_depth": 3
            }
            clf = xgb.train(params, 
            xgb_train, evals=[(xgb_train, "train"), (xgb_eval, "validation")], 
            num_boost_round=100, early_stopping_rounds=20)
         
        elif machine_method == 'LGBM':   
            lgb_train = lgb.Dataset(train_X , train_y)
            lgb_eval = lgb.Dataset(valid_X , valid_y, reference=lgb_train)
            params = {         
            'objective': 'binary',        
            'metric': 'auc',          
            'verbosity': -1,         
            'random_state': 123,
            }
            clf = lgb.train(params, lgb_train, valid_sets=lgb_eval,
                  num_boost_round=1000,
                  callbacks=[lgb.early_stopping(stopping_rounds=100), lgb.log_evaluation(50)]
                 ) 
        else:
            print('No learning method')
            exit()
                  
        pickle.dump(clf, open(out_path + "/" + str(i) + "/data_model/machine_model",'wb'))
        
        if machine_method == 'LGBM':
            score = clf.predict(train_X, num_iteration=clf.best_iteration)
            train_result[:, 0] = score        
            score = clf.predict(valid_X, num_iteration=clf.best_iteration)
            cv_result[:, 0] = score
        elif machine_method == 'XGB':  
            score = clf.predict(xgb_train)
            train_result[:, 0] = score
            score = clf.predict(xgb_eval)
            cv_result[:, 0] = score
        else:   
            score = clf.predict_proba(train_X)
            train_result[:, 0] = score[:,1]
            score = clf.predict_proba(valid_X)
            cv_result[:, 0] = score[:,1]
        
        if len(test_y) != 0:
            if machine_method == 'LGBM':
                test_result[:, 0] = clf.predict(test_X, num_iteration=clf.best_iteration)
            elif machine_method == 'XGB': 
                test_result[:, 0] = clf.predict(xgb.DMatrix(test_X))
            else:
                test_result[:, 0] = clf.predict_proba(test_X)[:,1]
                
        train_output = pd.DataFrame(train_result,  columns=['prob', 'label'] )
        train_output.to_csv(out_path  + "/" + str(i) + "/train_roc.csv")  #prob, label
        cv_output = pd.DataFrame(cv_result,  columns=['prob', 'label'] )
        # Old output kept for reference: cv_output.to_csv(out_path  + "/" + str(i) + "/val_roc.csv")
        cv_output.insert(0, 'seq', val_dataset['seq'].astype(str).str.rstrip('X').values)
        cv_output.to_csv(out_path  + "/" + str(i) + "/val_roc.csv")  #prob, label

        #independent test
        test_output = pd.DataFrame(test_result,  columns=['prob', 'label'] )
        # Old output kept for reference: test_output.to_csv(out_path  + "/" + str(i) + "/test_roc.csv")
        test_output.insert(0, 'seq', test_dataset['seq'].astype(str).str.rstrip('X').values)
        test_output.to_csv(out_path  + "/" + str(i) + "/test_roc.csv")  #prob, labely
        
# print('elapsed time', time.time() - start)

            # if machine_method == 'LR':
            #     score = clf.predict_proba(train_X_scaled)[:,1]
            #     cv_score = clf.predict_proba(valid_X_scaled)[:,1]
            #     test_score = clf.predict_proba(test_X_scaled)[:,1]
            # else:
            #     score = clf.predict_proba(train_X)[:,1]
            #     cv_score = clf.predict_proba(valid_X)[:,1]
            #     test_score = clf.predict_proba(test_X)[:,1]

        # 閾値を用いたクラス予測
        # threshold = 0.5  # 例として0.5を使用
        # train_pred = (score >= threshold).astype(int)
        # valid_pred = (cv_score >= threshold).astype(int)
        # test_pred = (test_score >= threshold).astype(int)

        # # メトリクスの計算
        # from sklearn.metrics import (
        #     accuracy_score, precision_score, recall_score,
        #     f1_score, roc_auc_score, average_precision_score,
        #     matthews_corrcoef, confusion_matrix
        # )

        # # 訓練データのメトリクス
        # train_accuracy = accuracy_score(train_y, train_pred)
        # train_precision = precision_score(train_y, train_pred)
        # train_recall = recall_score(train_y, train_pred)
        # train_f1 = f1_score(train_y, train_pred)
        # train_mcc = matthews_corrcoef(train_y, train_pred)
        # train_auc = roc_auc_score(train_y, score)
        # train_auprc = average_precision_score(train_y, score)

        # # 検証データのメトリクス
        # valid_accuracy = accuracy_score(valid_y, valid_pred)
        # valid_precision = precision_score(valid_y, valid_pred)
        # valid_recall = recall_score(valid_y, valid_pred)
        # valid_f1 = f1_score(valid_y, valid_pred)
        # valid_mcc = matthews_corrcoef(valid_y, valid_pred)
        # valid_auc = roc_auc_score(valid_y, cv_score)
        # valid_auprc = average_precision_score(valid_y, cv_score)

        # # テストデータのメトリクス
        # test_accuracy = accuracy_score(test_y, test_pred)
        # test_precision = precision_score(test_y, test_pred)
        # test_recall = recall_score(test_y, test_pred)
        # test_f1 = f1_score(test_y, test_pred)
        # test_mcc = matthews_corrcoef(test_y, test_pred)
        # test_auc = roc_auc_score(test_y, test_score)
        # test_auprc = average_precision_score(test_y, test_score)

        # 結果の表示
        # print("Train Metrics:")
        # print(f"Accuracy: {train_accuracy}, Precision: {train_precision}, Recall: {train_recall}, F1: {train_f1}, MCC: {train_mcc}, AUC: {train_auc}, AUPRC: {train_auprc}")

        # print("Validation Metrics:")
        # print(f"Accuracy: {valid_accuracy}, Precision: {valid_precision}, Recall: {valid_recall}, F1: {valid_f1}, MCC: {valid_mcc}, AUC: {valid_auc}, AUPRC: {valid_auprc}")

        # print("Test Metrics:")
        # print(f"Accuracy: {test_accuracy}, Precision: {test_precision}, Recall: {test_recall}, F1: {test_f1}, MCC: {test_mcc}, AUC: {test_auc}, AUPRC: {test_auprc}")

    #     train_result[:, 0] = score
    #     cv_result[:, 0] = cv_score
    #     if len(test_y) != 0:
    #         test_result[:, 0] = test_score
          
    #     if len(test_y) != 0:
    #         if machine_method == 'LGBM':
    #             test_result[:, 0] = clf.predict(test_X, num_iteration=clf.best_iteration)
    #         elif machine_method == 'XGB': 
    #             test_result[:, 0] = clf.predict(xgb.DMatrix(test_X))
    #         else:
    #             test_result[:, 0] = clf.predict_proba(test_X)[:,1]
         
    #     train_output = pd.DataFrame(train_result,  columns=['prob', 'label'] )
    #     train_output.to_csv(out_path  + "/" + str(i) + "/train_roc.csv")  
    #     cv_output = pd.DataFrame(cv_result,  columns=['prob', 'label'] )
    #     cv_output.to_csv(out_path  + "/" + str(i) + "/val_roc.csv")

    #     test_output = pd.DataFrame(test_result,  columns=['prob', 'label'] )
    #     test_output.to_csv(out_path  + "/" + str(i) + "/test_roc.csv")
   
    # print('elapsed time', time.time() - start)
