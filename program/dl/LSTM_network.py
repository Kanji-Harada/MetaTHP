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

class Lstm(nn.Module):
    def __init__(self, features, lstm_hidden_size):
        super(Lstm, self).__init__()
        self.lstm_hidden_size = lstm_hidden_size
        
        self.lstm = nn.LSTM(features, self.lstm_hidden_size, batch_first=True)
        
        self.dense_1 = nn.Linear(self.lstm_hidden_size, 1)
        self.sigmoid_func = nn.Sigmoid()

    def forward(self, emb_mat):
        hidden_state, _ = self.lstm(emb_mat)
        
        return self.sigmoid_func(self.dense_1(hidden_state[:, -1]))
    


#output = torch.cat([output_1,output_2],dim=1)


#out1=output_h.detach().numpy().copy()
#out2=hidden_state_h.detach().numpy().copy()
#out2=temp.detach().numpy().copy()
#out3=output.detach().numpy().copy()
#output_lengths.detach().numpy().copy()
#hidd=hidden[0].to('cpu').detach().numpy().copy()
#hidde=hidden[1].to('cpu').detach().numpy().copy()

#out=output[0].to('cpu').detach().numpy().copy()































