#!/usr/bin/env bash
# Historical Main Word2Vec recipe, including the manuscript's disclosed limitations.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON=${PYTHON:-python}
for kmer in 1 2; do
    "$PYTHON" "$ROOT/program/w2v_model/create_datasets.py" \
        -w "$ROOT/program/w2v_model" \
        -i1 "$ROOT/data/main/train.csv" -i2 "$ROOT/data/main/test.csv" \
        -sw 31 -k "$kmer" -s 150 -e 50 -sg 1 -window 20
done
