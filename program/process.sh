#!/usr/bin/env bash
# MetaTHP Main dataset experiment. Run from any working directory.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python}
phase=${1:-help}
dry_run=${2:-}
if [[ -n "$dry_run" && "$dry_run" != --dry-run ]]; then
    echo "Second argument must be --dry-run" >&2
    exit 2
fi
species=main
kfold=5
seqwin=31
machine_method_1="LGBM XGB RF SVM KN LR"
encode_method_1="AAC DPC PAAC CKSAAP GAAC GDPC GTPC OH EAAC BLOSUM62 ZSCALE AAINDEX ESM2"
w2v_encode="W2V_1_main W2V_2_main"
machine_method_2="ATTENTION CNN BLSTM PepNetAdaptation"
encode_method_2="OH NN ESM2"
result_path="$ROOT/data/result_main"
train_path="$ROOT/data/dataset/cross_val"
test_csv="$ROOT/data/main/test.csv"
esm2_dict="${METATHP_ESM2_CACHE:-$ROOT/esm2/main_esm2_dict_8M.pkl}"
w2v_path="$ROOT/program/w2v_model"
common=(--intrain "$train_path" --intest "$test_csv" --outpath "$result_path" --kfold "$kfold" --seqwin "$seqwin")
group=(--machine_method_1 "$machine_method_1" --encode_method_1 "$encode_method_1 $w2v_encode" --machine_method_2 "$machine_method_2" --encode_method_2 "$encode_method_2 $w2v_encode" --species "$species")

run() {
    if [[ "$dry_run" == --dry-run ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

require_embeddings() {
    [[ "$dry_run" == --dry-run ]] && return
    for file in "$esm2_dict" "$w2v_path/W2V_1_main.pt" "$w2v_path/W2V_2_main.pt"; do
        if [[ ! -f "$file" ]]; then
            echo "Missing embedding: $file. See README.md." >&2
            exit 1
        fi
    done
}

train_ml() {
    require_embeddings
    cd "$ROOT/program/ml"
    for machine in $machine_method_1; do
        for encoding in $encode_method_1; do
            run "$PYTHON" ml_train_test.py "${common[@]}" --machine "$machine" --encode "$encoding" --kmer 1 --w2vmodel None --size -1 --epochs -1 --window -1 --sg -1 --esm2 "$esm2_dict"
        done
        for kmer in 1 2; do
            run "$PYTHON" ml_train_test.py "${common[@]}" --machine "$machine" --encode W2V --kmer "$kmer" --w2vmodel "$w2v_path/W2V_${kmer}_main.pt" --size 150 --epochs 50 --window 20 --sg 1 --esm2 None
        done
    done
}

train_dl() {
    require_embeddings
    cd "$ROOT/program/dl"
    for machine in $machine_method_2; do
        for encoding in $encode_method_2; do
            case "$encoding" in
                OH) size=25 ;;
                NN) size=64 ;;
                ESM2) if [[ "$machine" == ATTENTION ]]; then size=128; else size=320; fi ;;
            esac
            run "$PYTHON" dl_train_test.py "${common[@]}" --losstype balanced --deeplearn "$machine" --encode "$encoding" --kmer 1 --w2vmodel None --size "$size" --epochs -1 --window -1 --sg -1 --esm2 "$esm2_dict"
        done
        for kmer in 1 2; do
            run "$PYTHON" dl_train_test.py "${common[@]}" --losstype balanced --deeplearn "$machine" --encode W2V --kmer "$kmer" --w2vmodel "$w2v_path/W2V_${kmer}_main.pt" --size 150 --epochs 50 --window 20 --sg 1 --esm2 None
        done
    done
}

analyse() {
    cd "$ROOT/program"
    run "$PYTHON" analysis.py "${group[@]}"
}

stack() {
    cd "$ROOT/program"
    run "$PYTHON" ml_fusion.py "${group[@]}" --total_num 110 --meta LR --prefix seq_combine --base_acc_threshold 0.85 --feature_selection auc_top --lr_penalty l2 --lr_c 0.1 --test_threshold 0.50
}

case "$phase" in
    check) run "$PYTHON" "$ROOT/scripts/check_release.py" ;;
    prepare-esm2) run "$PYTHON" "$ROOT/esm2/esm2_const.py" --outfile "$esm2_dict" ;;
    prepare-w2v) run bash "$ROOT/program/w2v_model/create_datasets.sh" ;;
    train-ml) train_ml ;;
    train-dl) train_dl ;;
    analyse) analyse ;;
    stack) stack ;;
    evaluate) run "$PYTHON" "$ROOT/scripts/evaluate.py" --result-dir "$result_path/seq_combine_LR" --test "$test_csv" --threshold 0.50 ;;
    all)
        run "$PYTHON" "$ROOT/scripts/check_release.py"
        train_ml
        train_dl
        analyse
        stack
        run "$PYTHON" "$ROOT/scripts/evaluate.py" --result-dir "$result_path/seq_combine_LR" --test "$test_csv" --threshold 0.50
        ;;
    help|--help|-h)
        echo "Usage: bash program/process.sh {check|prepare-esm2|prepare-w2v|train-ml|train-dl|analyse|stack|evaluate|all} [--dry-run]"
        echo "Existing W2V models and CV splits are supplied. Read README before preparing embeddings."
        ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac
