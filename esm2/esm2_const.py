#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ESM2 dictionary construction for MetaTHP main.

Adapted from Kurata Laboratory's PredIL13 esm2/esm2_const.py (MIT).
Source revision and hashes are recorded in docs/source_provenance.json.
"""
import argparse
import csv
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AA2INDEX_ESM2 = {'A': 5, 'R': 10, 'N': 17, 'D': 13, 'C': 23, 'E': 9,
                'Q': 16, 'G': 6, 'H': 21, 'I': 12, 'L': 4, 'K': 15,
                'M': 20, 'F': 18, 'P': 14, 'S': 8, 'T': 11, 'W': 22,
                'Y': 19, 'V': 7, 'X': 1, 'B': 25, 'O': 28, 'U': 26,
                'Z': 27, '-': 1}


def trim_input_csv(filename, seqwin):
    """Read main CSVs and truncate sequences to the configured input window."""
    with Path(filename).open(newline='', encoding='utf-8-sig') as stream:
        return [row['seq'].strip()[:seqwin] for row in csv.DictReader(stream)]


def encode_sequences(sequences, seqwin):
    """PredIL13 token layout: BOS, residues, EOS, then padding."""
    tokens = []
    for sequence in sequences:
        if len(sequence) > seqwin:
            raise ValueError('Sequence exceeds the input window')
        tokens.append([0] + [AA2INDEX_ESM2[a] for a in sequence] + [2]
                      + [1] * (seqwin - len(sequence)))
    return tokens


def seq2esm2_dict_construct(whole_seq, esm2_model, seqwin, layer=5, device='cpu'):
    import torch
    esm2_model.eval()
    tokens = torch.tensor(encode_sequences(whole_seq, seqwin), dtype=torch.long, device=device)
    with torch.no_grad():
        results = esm2_model(tokens, repr_layers=[layer], return_contacts=False)
    representations = results['representations'][layer].detach().cpu()
    return {sequence: value for sequence, value in zip(whole_seq, representations)}


def div_construct(whole_seq, esm2_model, seqwin, n_pop, layer=5, device='cpu'):
    result = {}
    for start in range(0, len(whole_seq), n_pop):
        group = whole_seq[start:start + n_pop]
        result.update(seq2esm2_dict_construct(group, esm2_model, seqwin, layer, device))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--in_train', '--train', dest='train', type=Path,
                        default=ROOT / 'data/main/train.csv')
    parser.add_argument('--in_test', '--test', dest='test', type=Path,
                        default=ROOT / 'data/main/test.csv')
    parser.add_argument('--outfile', '--out', dest='out', type=Path,
                        default=ROOT / 'esm2/main_esm2_dict_8M.pkl')
    parser.add_argument('--seqwin', type=int, default=31)
    parser.add_argument('--n_pop', '--batch-size', dest='batch_size', type=int, default=32)
    parser.add_argument('--layer', type=int, default=5)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.layer not in range(7) or args.batch_size < 1 or args.seqwin < 1:
        parser.error('Layer must be 0..6; batch size and sequence window must be positive')
    import esm
    model, _ = esm.pretrained.esm2_t6_8M_UR50D()
    model = model.to(args.device).eval()
    sequences = trim_input_csv(args.train, args.seqwin) + trim_input_csv(args.test, args.seqwin)
    cache = div_construct(sequences, model, args.seqwin, args.batch_size, args.layer, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('wb') as stream:
        pickle.dump(cache, stream)
    metadata = dict(dataset='main', model='esm2_t6_8M_UR50D', layer=args.layer,
                    shape=[args.seqwin + 2, 320], sequences=len(cache))
    args.out.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
