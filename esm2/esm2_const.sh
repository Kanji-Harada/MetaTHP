#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python}
"$PYTHON" "$ROOT/esm2/esm2_const.py" \
    --in_train "$ROOT/data/main/train.csv" \
    --in_test "$ROOT/data/main/test.csv" \
    --outfile "${METATHP_ESM2_CACHE:-$ROOT/esm2/main_esm2_dict_8M.pkl}" \
    --seqwin 31 --n_pop 32 --layer 5
