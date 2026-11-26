# MetaTHP

Probability-level stacking for tumor-homing peptide prediction using the main dataset.

## Environment

Bash and Python 3.10. A GPU is recommended for deep-learning training.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Dataset

- `data/main/train.csv`: 976 peptides (488 THP, 488 non-THP).
- `data/main/test.csv`: 326 peptides (163 THP, 163 non-THP).
- Columns: `seq,label`; THP = 1, non-THP = 0.
- `data/dataset/cross_val/`: the five training/validation folds.

## Execution

Run from the repository root. The five-fold partitions and main Word2Vec models are included. Construct the ESM2 dictionary, then train and evaluate the models:

```bash
bash program/process.sh prepare-esm2
bash program/process.sh all
```

ESM2 uses `esm2_t6_8M_UR50D`, layer 5, with 33 tokens per peptide (31 residues plus special tokens). Pretrained weights are downloaded on first use. Outputs are written to `data/result_main/`.

Stages can also be run separately:

```bash
bash program/process.sh train-ml
bash program/process.sh train-dl
bash program/process.sh analyse
bash program/process.sh stack
bash program/process.sh evaluate
```

To construct the Word2Vec models again, run `bash program/process.sh prepare-w2v`.
For input checks use `bash program/process.sh check`; to inspect commands without training use `bash program/process.sh all --dry-run`.
Set `PYTHON` to select the interpreter and `METATHP_ESM2_CACHE` to select another ESM2 dictionary path.

## Implementation

- `program/process.sh`: 90 ML and 20 DL configurations and the experiment workflow.
- `program/ml/`: ML classifiers and sequence encodings.
- `program/dl/`: CNN, BLSTM, ATTENTION and PepNet adaptation.
- `esm2/esm2_const.py`, `esm2/esm2_const.sh`: ESM2 dictionary construction.
- `program/analysis.py`: base-model evaluation.
- `program/ml_fusion.py`: candidate screening, input selection and meta-classifier training.
- `program/valid_metrices.py`: evaluation metrics and validation-threshold selection.
- `scripts/evaluate.py`: final Test evaluation.

Candidates require mean Validation Accuracy > 0.85. Input rankings use AUROC, and the input count is chosen by pooled meta-CV Validation Accuracy. The final meta-classifier is L2 logistic regression (C = 0.1). Test classification uses probability > 0.50. OH denotes one-hot encoding.

## License

See `LICENSE.txt`.
