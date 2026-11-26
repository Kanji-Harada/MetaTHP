#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dropout):
        super(_ConvBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class PepNetAdaptation(nn.Module):
    """
    Lightweight peptide sequence classifier.

    Multi-kernel convolutions extract short peptide motifs, a BiLSTM contextualizes
    motif order, and attention pooling learns which positions are most informative.
    """
    def __init__(
        self,
        features,
        time_size=None,
        conv_channels=64,
        lstm_hidden_size=64,
        kernel_sizes=(3, 5, 7),
        dropout=0.35,
    ):
        super(PepNetAdaptation, self).__init__()
        self.conv_blocks = nn.ModuleList(
            [
                _ConvBlock(features, conv_channels, kernel_size, dropout)
                for kernel_size in kernel_sizes
            ]
        )
        conv_feature_size = conv_channels * len(kernel_sizes)

        self.bilstm = nn.LSTM(
            conv_feature_size,
            lstm_hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        context_size = lstm_hidden_size * 2

        self.attention = nn.Sequential(
            nn.Linear(context_size, lstm_hidden_size),
            nn.Tanh(),
            nn.Linear(lstm_hidden_size, 1),
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(context_size + conv_feature_size),
            nn.Dropout(dropout),
            nn.Linear(context_size + conv_feature_size, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, emb_mat):
        conv_input = torch.transpose(emb_mat, -1, -2)
        conv_outputs = [conv(conv_input) for conv in self.conv_blocks]
        conv_cat = torch.cat(conv_outputs, dim=1)

        conv_seq = torch.transpose(conv_cat, -1, -2)
        lstm_out, _ = self.bilstm(conv_seq)

        attn_logits = self.attention(lstm_out).squeeze(-1)
        non_zero_mask = emb_mat.detach().abs().sum(dim=-1).gt(0)
        if non_zero_mask.any().item() and not non_zero_mask.all().item():
            attn_logits = attn_logits.masked_fill(~non_zero_mask, -1e9)
        attn_weights = F.softmax(attn_logits, dim=1).unsqueeze(-1)
        context = torch.sum(lstm_out * attn_weights, dim=1)

        max_pool = F.adaptive_max_pool1d(conv_cat, 1).squeeze(-1)
        output = torch.cat([context, max_pool], dim=1)
        return self.classifier(output)
