#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
#from pytorch_model_summary import summary
import numpy as np
import copy
import torch
import torch.nn.utils.rnn as rnn

class BLSTM(nn.Module):
    def __init__(self, features, lstm_hidden_size):
        super(BLSTM, self).__init__()
        self.lstm_hidden_size = lstm_hidden_size
        
        self.lstm = nn.LSTM(features, self.lstm_hidden_size, batch_first=True, bidirectional=True)
        
        self.dense_1 = nn.Linear(self.lstm_hidden_size*2, 1)
        self.sigmoid_func = nn.Sigmoid()

    def forward(self, emb_mat):
        hidden_state, _ = self.lstm(emb_mat)
        
        out_final = hidden_state[:, -1][:, :self.lstm_hidden_size]
        out_first = hidden_state[:, 0][:, self.lstm_hidden_size:]
        bilstm_out = torch.cat([out_final, out_first], dim = 1)
        
        return self.sigmoid_func(self.dense_1(bilstm_out))
        


#output = torch.cat([output_1,output_2],dim=1)


#out1=output_h.detach().numpy().copy()
#out2=hidden_state_h.detach().numpy().copy()
#out2=temp.detach().numpy().copy()
#out3=output.detach().numpy().copy()
#output_lengths.detach().numpy().copy()
#hidd=hidden[0].to('cpu').detach().numpy().copy()
#hidde=hidden[1].to('cpu').detach().numpy().copy()

#out=output[0].to('cpu').detach().numpy().copy()































